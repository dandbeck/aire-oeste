"""Render the light, Google-Maps-like base map for the 3D view from the OpenStreetMap extract.

Outputs (committed, static; re-run only when the OSM extract changes):
  data/reference/basemap.jpg     map texture covering exactly the terrain grid extent (north up)
  data/reference/buildings.bin   building footprints for 3D extrusion (local metres, 0.5 m quantised)
  data/reference/maplabels.json  neighbourhood names and landmarks with local x/y

The sea is computed from the OSM coastline (land is on the left of a coastline way), not from the terrain
model, whose coarse cells put low-lying neighbourhoods at sea level.
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np

from .plume3d import KX, KY, LAT0, LON0

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "data" / "reference"

C = {  # palette close to Google Maps' light style
    "land": "#f2efe9", "sea": "#aadaff", "water": "#aadaff", "coast": "#8cc2ec",
    "residential": "#ece8e1", "commercial": "#f2e6e3", "industrial": "#e6e2ec", "plant": "#e9dfe6",
    "cemetery": "#d8e6d0", "construction": "#e8e3d6", "farmland": "#eef0dc",
    "grass": "#d9ebcf", "forest": "#c8e0bc", "park": "#c4e5bb", "pitch": "#b5dcab", "beach": "#f6e6b0",
    "building": "#e0dbd2", "building_edge": "#d0cac0",
    "road_casing": "#d4d0c8", "road": "#ffffff", "major_casing": "#e7b94a", "major": "#fde293",
    "rail": "#a9a9a9", "pier": "#e8e5df",
}
ROAD_W = {"motorway": 22, "trunk": 18, "primary": 14, "secondary": 12, "tertiary": 10, "motorway_link": 10,
          "trunk_link": 9, "primary_link": 9, "secondary_link": 8, "tertiary_link": 8, "residential": 7,
          "unclassified": 7, "living_street": 6, "pedestrian": 5}
ROAD_ORDER = ["pedestrian", "living_street", "residential", "unclassified", "tertiary_link", "tertiary",
              "secondary_link", "secondary", "primary_link", "primary", "trunk_link", "trunk", "motorway_link",
              "motorway"]
LANDUSE = {"residential": "residential", "commercial": "commercial", "retail": "commercial",
           "industrial": "industrial", "port": "industrial", "railway": "industrial", "cemetery": "cemetery",
           "construction": "construction", "brownfield": "construction", "farmland": "farmland",
           "grass": "grass", "meadow": "grass", "forest": "forest"}
NATURAL = {"wood": "forest", "scrub": "grass", "grassland": "grass", "beach": "beach", "sand": "beach",
           "water": "water"}
LEISURE = {"park": "park", "garden": "park", "golf_course": "grass", "pitch": "pitch", "stadium": "pitch",
           "sports_centre": "pitch", "playground": "park", "marina": "water"}
PLANTS = ("Acería de Veriña - ArcelorMittal", "Central Térmica de Aboño", "EBHISA")


def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _xy(lat, lon):
    return (lon - LON0) * KX, (lat - LAT0) * KY


def render(width=4096):
    import cairocffi as cairo
    from scipy.ndimage import zoom
    from scipy.spatial import cKDTree

    dem = json.loads((REF / "dem_gijon_oeste.json").read_text())
    lon0, lon1, lat0, lat1 = dem["lons"][0], dem["lons"][-1], dem["lats"][0], dem["lats"][-1]
    x0, y0 = _xy(lat0, lon0)
    x1, y1 = _xy(lat1, lon1)
    mpp = (x1 - x0) / width
    height = int(round((y1 - y0) / mpp))
    feats = json.load(gzip.open(REF / "osm_gijon.json.gz", "rt"))["features"]

    def px(lat, lon):
        x, y = _xy(lat, lon)
        return (x - x0) / mpp, (y1 - y) / mpp

    # ---- sea mask from the coastline (signed side of the nearest coastline segment)
    pts, dirs = [], []
    for f in feats:
        if f.get("natural") == "coastline" and f["t"] == "w":
            g = [px(a, b) for a, b in f["g"]]
            for (ax, ay), (bx, by) in zip(g[:-1], g[1:]):
                n = max(1, int(math.hypot(bx - ax, by - ay) / 2))
                for k in range(n):
                    t = (k + 0.5) / n
                    pts.append((ax + (bx - ax) * t, ay + (by - ay) * t))
                    dirs.append((bx - ax, by - ay))
    pts, dirs = np.array(pts), np.array(dirs)
    tree = cKDTree(pts)
    f4 = 4
    gx, gy = np.meshgrid(np.arange(0, width, f4) + f4 / 2, np.arange(0, height, f4) + f4 / 2)
    q = np.column_stack([gx.ravel(), gy.ravel()])
    dist, ii = tree.query(q)
    rel = q - pts[ii]
    # image y points down, so "left of travel" in map terms is cross > 0 here
    cross = dirs[ii, 0] * rel[:, 1] - dirs[ii, 1] * rel[:, 0]
    sd = np.where(cross > 0, -dist, dist).reshape(gx.shape)     # >0 land, <0 sea
    sd = zoom(sd, f4, order=1)[:height, :width]
    sea = sd < 0

    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, width, height)
    ctx = cairo.Context(surf)
    ctx.set_source_rgb(*_hex(C["land"]))
    ctx.paint()
    # sea as an image layer
    rgb = np.zeros((height, width, 4), np.uint8)
    land_c, sea_c = (np.array(_hex(C["land"])) * 255).astype(np.uint8), (np.array(_hex(C["sea"])) * 255).astype(np.uint8)
    rgb[...] = [land_c[2], land_c[1], land_c[0], 255]
    rgb[sea] = [sea_c[2], sea_c[1], sea_c[0], 255]
    sea_buf = bytearray(rgb.tobytes())
    sea_surf = cairo.ImageSurface.create_for_data(sea_buf, cairo.FORMAT_ARGB32, width, height, width * 4)
    ctx.set_source_surface(sea_surf, 0, 0)
    ctx.paint()

    def path(g):
        x, y = px(*g[0])
        ctx.move_to(x, y)
        for a, b in g[1:]:
            ctx.line_to(*px(a, b))

    def fill(rings, color, edge=None, lw=1.0):
        for g in rings:
            if len(g) < 3:
                continue
            path(g)
            ctx.close_path()
        ctx.set_source_rgb(*_hex(color))
        if edge:
            ctx.fill_preserve()
            ctx.set_source_rgb(*_hex(edge))
            ctx.set_line_width(lw)
            ctx.stroke()
        else:
            ctx.fill()

    def rings(f):
        return f["g"] if f["t"] == "r" else [f["g"]]

    def closed(f):
        return f["t"] == "r" or (f["t"] == "w" and len(f["g"]) > 3 and f["g"][0] == f["g"][-1])

    # areas, in painting order
    layers = [[] for _ in range(4)]
    for f in feats:
        if not closed(f):
            continue
        cls = None
        if f.get("landuse") in LANDUSE:
            cls = LANDUSE[f["landuse"]]
            if f.get("name") in PLANTS:
                cls = "plant"
            lay = 0 if cls in ("farmland", "grass", "forest", "residential") else 1
        elif f.get("natural") in NATURAL:
            cls, lay = NATURAL[f["natural"]], 2
        elif f.get("leisure") in LEISURE:
            cls, lay = LEISURE[f["leisure"]], 3
        if cls:
            layers[lay].append((cls, rings(f)))
    for lay in layers:
        for cls, rr in lay:
            fill(rr, C[cls])
    # rivers and streams
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for f in feats:
        if f.get("waterway") and f["t"] == "w":
            path(f["g"])
            ctx.set_source_rgb(*_hex(C["water"]))
            ctx.set_line_width((8 if f["waterway"] == "river" else 4) / mpp)
            ctx.stroke()
    # buildings
    for f in feats:
        if f.get("building") and f["t"] == "w" and closed(f):
            fill([f["g"]], C["building"], C["building_edge"], 0.6)
    # piers and breakwaters
    for f in feats:
        if f.get("man_made") in ("pier", "breakwater", "groyne") and f["t"] == "w":
            if closed(f):
                fill([f["g"]], C["pier"], C["road_casing"], 0.8)
            else:
                path(f["g"])
                ctx.set_source_rgb(*_hex(C["pier"]))
                ctx.set_line_width(12 / mpp)
                ctx.stroke()
    # rail
    for f in feats:
        if f.get("railway") in ("rail", "light_rail") and f["t"] == "w" and f.get("tunnel") != "yes":
            path(f["g"])
            ctx.set_source_rgb(*_hex(C["rail"]))
            ctx.set_line_width(4 / mpp)
            ctx.stroke()
            path(f["g"])
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_line_width(2 / mpp)
            ctx.set_dash([10 / mpp, 10 / mpp])
            ctx.stroke()
            ctx.set_dash([])
    # roads: all casings, then all fills, minor to major
    roads = sorted([f for f in feats if f.get("highway") in ROAD_W and f["t"] == "w" and f.get("tunnel") != "yes"],
                   key=lambda f: ROAD_ORDER.index(f["highway"]))
    for stage in ("casing", "fill"):
        for f in roads:
            h = f["highway"]
            major = h.startswith(("motorway", "trunk"))
            w = ROAD_W[h] / mpp
            path(f["g"])
            if stage == "casing":
                ctx.set_source_rgb(*_hex(C["major_casing"] if major else C["road_casing"]))
                ctx.set_line_width(w + 2.2)
            else:
                ctx.set_source_rgb(*_hex(C["major"] if major else C["road"]))
                ctx.set_line_width(w)
            ctx.stroke()
    # crisp coastline on top
    for f in feats:
        if f.get("natural") == "coastline" and f["t"] == "w":
            path(f["g"])
            ctx.set_source_rgb(*_hex(C["coast"]))
            ctx.set_line_width(1.6)
            ctx.stroke()
    # outlines of the three plants, so they stand out
    for f in feats:
        if f.get("name") in PLANTS and closed(f):
            for g in rings(f):
                path(g)
                ctx.close_path()
            ctx.set_source_rgb(*_hex("#b9858f"))
            ctx.set_line_width(2.5)
            ctx.set_dash([8, 5])
            ctx.stroke()
            ctx.set_dash([])

    # export JPEG
    from PIL import Image
    buf = np.frombuffer(surf.get_data(), np.uint8).reshape(height, width, 4)
    img = Image.fromarray(buf[:, :, [2, 1, 0]].copy())
    img.save(REF / "basemap.jpg", quality=86, optimize=False)
    meta = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": width, "h": height}
    return meta, sea, feats


def buildings(feats, min_area=25.0):
    out_h, out_n, out_xy = [], [], []
    for f in feats:
        if not (f.get("building") and f["t"] == "w") or len(f["g"]) < 4 or f["g"][0] != f["g"][-1]:
            continue
        ring = [_xy(a, b) for a, b in f["g"][:-1]]
        clean = [ring[0]]
        for p in ring[1:]:
            if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 1.0:
                clean.append(p)
        if len(clean) < 3:
            continue
        xs, ys = np.array(clean).T
        area = 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
        if area < min_area:
            continue
        h = None
        try:
            if f.get("height"):
                h = float(str(f["height"]).replace("m", "").replace(",", ".").strip())
            elif f.get("building:levels"):
                h = float(str(f["building:levels"]).split(";")[0]) * 3.1 + 1.5
        except ValueError:
            h = None
        if h is None:
            b = f.get("building")
            h = {"house": 6.5, "detached": 6.5, "semidetached_house": 6.5, "bungalow": 4, "farm": 6,
                 "garage": 3, "garages": 3, "shed": 3, "hut": 3, "roof": 4, "industrial": 12, "warehouse": 11,
                 "hangar": 14, "church": 15, "school": 10, "apartments": 21}.get(b, 9 if area < 150 else 14)
        out_h.append(int(min(max(h, 2.5), 140) * 10))
        out_n.append(len(clean))
        out_xy.extend([(int(round(x * 2)), int(round(y * 2))) for x, y in clean])
    with open(REF / "buildings.bin", "wb") as fh:
        fh.write(struct.pack("<I", len(out_h)))
        fh.write(np.array(out_h, "<u2").tobytes())
        fh.write(np.array(out_n, "<u2").tobytes())
        fh.write(np.array(out_xy, "<i2").tobytes())
    return len(out_h), len(out_xy)


def labels(feats):
    def cen(g):
        a = np.array(g)
        return float(a[:, 0].mean()), float(a[:, 1].mean())
    places, marks, seen = [], [], set()
    for f in feats:
        if f.get("place") in ("suburb", "neighbourhood", "quarter") and f.get("name") and f["t"] == "n":
            nm = f["name"].split(" / ")[0]
            if nm in seen or nm.startswith("Polígono") or nm.endswith("Periurbano"):
                continue
            seen.add(nm)
            x, y = _xy(*f["g"])
            places.append({"name": nm, "x": round(x), "y": round(y), "big": f["place"] == "suburb"})
    want = {"beach": "playa", "stadium": "estadio", "marina": "puerto", "station": "tren", "museum": "museo",
            "viewpoint": "mirador", "plant": "planta"}
    for f in feats:
        nm = f.get("name")
        if not nm:
            continue
        kind = None
        if f.get("natural") == "beach":
            kind = "beach"
        elif f.get("leisure") in ("stadium", "marina"):
            kind = f["leisure"]
        elif f.get("railway") == "station":
            kind = "station"
        elif f.get("tourism") in ("museum", "viewpoint"):
            kind = f["tourism"]
        elif nm in PLANTS:
            kind = "plant"
        if not kind:
            continue
        g = f["g"] if f["t"] == "n" else (f["g"] if f["t"] == "w" else f["g"][0])
        lat, lon = (g if f["t"] == "n" else cen(g))
        x, y = _xy(lat, lon)
        short = nm.split(" / ")[0].replace(" - ArcelorMittal", " (ArcelorMittal)").replace("Estadio El Molinón-Enrique Castro “Quini”", "El Molinón")
        short = short.replace("Museo de las Termas Romanas de Campo Valdés", "Termas Romanas")
        if len(short) > 34:
            short = short[:32] + "…"
        key = (short, round(x, -2), round(y, -2))
        if key in seen:
            continue
        seen.add(key)
        marks.append({"name": short, "kind": kind, "x": round(x), "y": round(y)})
    (REF / "maplabels.json").write_text(json.dumps({"places": places, "landmarks": marks}, ensure_ascii=False))
    return len(places), len(marks)


def build_all():
    meta, sea, feats = render()
    (REF / "basemap_meta.json").write_text(json.dumps(meta))
    nb = buildings(feats)
    nl = labels(feats)
    return meta, nb, nl, float(sea.mean())


if __name__ == "__main__":
    print(build_all())
