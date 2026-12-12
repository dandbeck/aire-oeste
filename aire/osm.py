"""Fetch OpenStreetMap features for the west-Gijón map (runs in GitHub Actions, which has internet).

Writes data/reference/osm_gijon.json.gz: a compact dict of feature lists, coordinates rounded to 1e-5 deg.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import requests

BBOX = (43.495, -5.775, 43.578, -5.620)   # south, west, north, east
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]

QUERY = """
[out:json][timeout:300];
(
  way["natural"="coastline"]({bb});
  way["natural"~"^(water|beach|wood|scrub|grassland|sand)$"]({bb});
  relation["natural"="water"]({bb});
  way["waterway"~"^(river|stream|canal)$"]({bb});
  way["landuse"~"^(industrial|residential|commercial|retail|port|railway|grass|forest|meadow|farmland|cemetery|construction|brownfield)$"]({bb});
  relation["landuse"~"^(industrial|port|residential)$"]({bb});
  way["leisure"~"^(park|garden|pitch|golf_course|stadium|sports_centre|playground|marina)$"]({bb});
  relation["leisure"~"^(park|stadium)$"]({bb});
  way["highway"~"^(motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|tertiary_link|residential|unclassified|living_street|pedestrian)$"]({bb});
  way["railway"~"^(rail|light_rail)$"]({bb});
  way["man_made"~"^(pier|breakwater|groyne|chimney)$"]({bb});
  node["man_made"="chimney"]({bb});
  way["building"]({bb});
  node["place"~"^(suburb|neighbourhood|quarter|village|hamlet)$"]({bb});
  node["name"]["tourism"~"^(attraction|museum|viewpoint|artwork)$"]({bb});
  way["name"]["tourism"~"^(attraction|museum)$"]({bb});
  node["name"]["railway"="station"]({bb});
  way["name"]["amenity"~"^(hospital|university|college)$"]({bb});
  node["name"]["amenity"~"^(hospital|university)$"]({bb});
  way["name"]["leisure"="stadium"]({bb});
  way["name"]["natural"="beach"]({bb});
  way["name"]["landuse"="industrial"]({bb});
  way["name"]["harbour"]({bb});
  node["name"]["harbour"]({bb});
);
out tags geom qt;
"""


def fetch(out: Path):
    bb = ",".join(str(v) for v in BBOX)
    q = QUERY.replace("{bb}", bb)
    last = None
    for attempt in range(3):
        for ep in ENDPOINTS:
            try:
                r = requests.post(ep, data={"data": q}, timeout=360,
                                  headers={"User-Agent": "aire-oeste (open data project; github.com/dandbeck/aire-oeste)"})
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    j = r.json()
                    _save(j, out)
                    return out
                last = f"{ep} {r.status_code} {r.text[:200]}"
            except Exception as e:      # try the next mirror
                last = f"{ep} {e}"
            print("[osm] failed:", last)
        time.sleep(30)
    raise RuntimeError(last)


def _rd(x):
    return round(x, 5)


def _save(j, out: Path):
    feats = []
    for el in j.get("elements", []):
        tags = el.get("tags", {})
        keep = {k: tags[k] for k in ("name", "natural", "waterway", "landuse", "leisure", "highway", "railway",
                                      "man_made", "building", "building:levels", "height", "place", "tourism",
                                      "amenity", "harbour", "layer", "bridge", "tunnel") if k in tags}
        if el["type"] == "node":
            feats.append({"t": "n", "g": [_rd(el["lat"]), _rd(el["lon"])], **keep})
        elif el["type"] == "way" and "geometry" in el:
            feats.append({"t": "w", "g": [[_rd(p["lat"]), _rd(p["lon"])] for p in el["geometry"] if p],
                          **keep})
        elif el["type"] == "relation":
            outers = [[[_rd(p["lat"]), _rd(p["lon"])] for p in m.get("geometry", []) if p]
                      for m in el.get("members", []) if m.get("role") == "outer" and "geometry" in m]
            if outers:
                feats.append({"t": "r", "g": outers, **keep})
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump({"bbox": BBOX, "fetched": time.strftime("%Y-%m-%d"), "features": feats}, f, ensure_ascii=False)
    print(f"[osm] saved {len(feats)} features to {out}")
