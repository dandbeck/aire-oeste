"""Geometry for the 3D plume view: terrain, emitters, hour-by-hour plume shapes and ground footprints.

Past hours use the El Lauredal mast (10 m) plus model wind at 100 m and model mixing height; future hours use
the forecast. Plume shapes come from the same Gaussian formulas as aire/plume.py. Everything is in local metres
(x east, y north) around LAT0/LON0, z up.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plume, puff
from .config import CALM_MS, STATIONS, TZ

LAT0, LON0 = 43.535, -5.70
KX = 111320 * np.cos(np.radians(LAT0))
KY = 111320.0
DIST = np.array([0, 60, 150, 300, 500, 800, 1200, 1800, 2600, 3600, 5000], float)
PLACES = [("Jove", 43.5445, -5.6990), ("La Calzada", 43.5395, -5.6950), ("El Natahoyo", 43.5395, -5.6800),
          ("Centro", 43.5440, -5.6620), ("El Musel", 43.5610, -5.6980), ("Aboño", 43.5560, -5.7420),
          ("Veriña", 43.5403, -5.7172), ("Tremañes", 43.5300, -5.7080), ("Pumarín", 43.5270, -5.6830),
          ("Roces", 43.5150, -5.6950)]


def xy(lat, lon):
    return float((lon - LON0) * KX), float((lat - LAT0) * KY)


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def terrain(dem_path: Path):
    d = json.loads(Path(dem_path).read_text())
    lons, lats = np.array(d["lons"]), np.array(d["lats"])
    e = np.array(d["elev"], float).reshape(len(lats), len(lons))
    xs = (lons - LON0) * KX
    ys = (lats - LAT0) * KY
    return {"nx": len(lons), "ny": len(lats), "x0": float(xs[0]), "dx": float(xs[1] - xs[0]),
            "y0": float(ys[0]), "dy": float(ys[1] - ys[0]),
            "z": _b64(np.clip(e, -5, None).astype(np.float32))}, (xs, ys, e)


def _hours(panel, store: Path, at: pd.Timestamp, past=6, future=24):
    w = pd.read_csv(store / "weather.csv.gz")
    w.index = pd.DatetimeIndex(pd.to_datetime(w.pop("time"))).tz_localize("UTC")
    fc = None
    fp = store / "forecast.json"
    if fp.exists():
        j = json.loads(fp.read_text())
        fc = pd.DataFrame({k: v for k, v in j.items() if k != "time"},
                          index=pd.DatetimeIndex(pd.to_datetime(j["time"])).tz_localize("UTC"))
        w = pd.concat([w[~w.index.isin(fc.index)], fc]).sort_index()
    lau = panel["lauredal"]
    rows = []
    for k in range(-past, future + 1):
        t = at + pd.Timedelta(hours=k)
        if t not in w.index:
            continue
        r = w.loc[t]
        obs = k <= 0 and t in lau.index and not np.isnan(lau.loc[t, "wd"])
        wd10 = float(lau.loc[t, "wd"]) if obs else float(r["wind_direction_10m"])
        ws10 = float(lau.loc[t, "ws"]) if obs else float(r["wind_speed_10m"]) * 0.7
        wd100 = float(r.get("wind_direction_100m", np.nan))
        ws100 = float(r.get("wind_speed_100m", np.nan))
        if np.isnan(wd100):
            wd100, ws100 = wd10, ws10 * 2
        blh = float(r.get("boundary_layer_height", np.nan))
        rows.append({"t": t, "k": k, "obs": bool(obs), "wd10": wd10, "ws10": max(ws10, 0.0), "wd100": wd100,
                     "ws100": ws100, "blh": None if np.isnan(blh) else blh})
    return rows


def _plume_line(e: plume.Emitter, h):
    tall = e.h >= 100
    wd = h["wd100"] if tall else h["wd10"]
    u = max(h["ws100"] if tall else h["ws10"], 1.0)
    loc = h["t"].tz_convert(TZ)
    cls = plume.stability(np.array([h["ws10"]]), np.array([loc.hour]), np.array([loc.month]))
    cls_d = np.repeat(cls, len(DIST))
    x = np.maximum(DIST, 1)
    sy, sz = plume._sigmas(x, cls_d)
    sig_theta = float(np.clip(0.6 / max(h["ws10"], 0.5), 0.12, 0.9))
    sy = np.sqrt(sy ** 2 + e.sigma0 ** 2 + (x * sig_theta * 0.5) ** 2)
    sz = np.sqrt(sz ** 2 + (e.sigma0 / 2) ** 2)
    rise = plume.plume_rise(e.F, u, x, cls_d)
    H = e.h + rise
    blh = h["blh"]
    trapped = bool(blh is not None and H[-1] > blh and e.h > 0)
    if blh is not None and not trapped:
        H = np.minimum(H, blh * 0.95)
        sz = np.minimum(sz, blh / 2)
    to = np.radians((wd + 180) % 360)
    sx, syy = xy(e.lat, e.lon)
    cx = sx + DIST * np.sin(to)
    cy = syy + DIST * np.cos(to)
    gc = 1e6 / (np.pi * sy * sz * u) * np.exp(-0.5 * (H / sz) ** 2) * (0 if trapped else 1)
    return {"pts": np.round(np.column_stack([cx, cy, H, sy, sz]), 1).tolist(),
            "ground": np.round(gc, 4).tolist(), "trapped": trapped, "cls": str(cls[0])}


def _wind(hours, at):
    return puff.Wind([(h["t"] - at).total_seconds() for h in hours], [h["wd10"] for h in hours],
                     [h["ws10"] for h in hours], [h["wd100"] for h in hours], [h["ws100"] for h in hours],
                     [h["blh"] for h in hours])


def _cls(h):
    loc = h["t"].tz_convert(TZ)
    return str(plume.stability(np.array([h["ws10"]]), np.array([loc.hour]), np.array([loc.month]))[0])


def _sig_theta(h):
    """Wind-direction wobble within the hour (rad), larger in light wind; same rule as the hourly model."""
    return float(np.clip(0.6 / max(h["ws10"], 0.5), 0.12, 0.9))


def _puff_plumes(h, W, T):
    """For each emitter at the frame time: the plume at one moment (puff streakline, no within-hour wobble) and
    its hourly-average envelope (same streakline, widened by the within-hour wobble)."""
    out = {}
    cls = _cls(h)
    for e in plume.EMITTERS:
        x0, y0 = xy(e.lat, e.lon)
        now = puff.streak(e, W, T, cls, x0, y0)
        avg = puff.streak(e, W, T, cls, x0, y0, meander=_sig_theta(h))
        out[e.key] = {"pts": np.round(puff.resample(now), 1).tolist(), "env": np.round(puff.resample(avg), 1).tolist(),
                      "trapped": now["trapped"], "cls": cls}
    return out


def _puff_footprint(h, W, T, grid, weights):
    """Ground footprint for the hour: puff streaks at four moments (T-45, -30, -15, 0 min), averaged."""
    xs, ys, e = grid
    X, Y = np.meshgrid(xs, ys)
    tot = np.zeros_like(X)
    cls, mea = W.cls_fn, _sig_theta(h)
    for em in plume.EMITTERS:
        wgt = weights.get(em.key, 0)
        if wgt <= 0:
            continue
        x0, y0 = xy(em.lat, em.lon)
        acc = np.zeros_like(X)
        for back in (2700, 1800, 900, 0):
            st = puff.streak(em, W, T - back, cls, x0, y0, meander=mea)
            acc += puff.ground(st, X, Y, e)
        acc /= 4
        if em.wind_erosion:
            acc *= (h["ws10"] / 5.0) ** 2
        tot += wgt * acc
    tot[e <= 0.5] *= 0.6
    return tot


def _footprint(h, grid, weights):
    xs, ys, e = grid
    X, Y = np.meshgrid(xs, ys)
    tot = np.zeros_like(X)
    loc = h["t"].tz_convert(TZ)
    for em in plume.EMITTERS:
        wgt = weights.get(em.key, 0)
        if wgt <= 0:
            continue
        tall = em.h >= 100
        wd = h["wd100"] if tall else h["wd10"]
        u = max(h["ws100"] if tall else h["ws10"], 1.0)
        sx, sy0 = xy(em.lat, em.lon)
        to = np.radians((wd + 180) % 360)
        dx, dy = X - sx, Y - sy0
        xd = dx * np.sin(to) + dy * np.cos(to)
        yd = -dx * np.cos(to) + dy * np.sin(to)
        xp = np.maximum(xd, 1).ravel()
        cls = np.repeat(plume.stability(np.array([h["ws10"]]), np.array([loc.hour]), np.array([loc.month])), xp.size)
        s_y, s_z = plume._sigmas(xp, cls)
        st = float(np.clip(0.6 / max(h["ws10"], 0.5), 0.12, 0.9))
        s_y = np.sqrt(s_y ** 2 + em.sigma0 ** 2 + (xp * st) ** 2).reshape(X.shape)
        s_z = np.sqrt(s_z ** 2 + (em.sigma0 / 2) ** 2).reshape(X.shape)
        H = em.h + plume.plume_rise(em.F, u, xp, cls).reshape(X.shape) - np.clip(e - 0, 0, None) * 0.5
        H = np.clip(H, 0, None)
        if h["blh"] is not None and em.h + 0 > h["blh"]:
            continue
        c = 1 / (np.pi * s_y * s_z * u) * np.exp(-0.5 * (yd / s_y) ** 2) * np.exp(-0.5 * (H / s_z) ** 2)
        c[xd <= 0] = 0
        if em.wind_erosion:
            c *= (h["ws10"] / 5.0) ** 2
        tot += wgt * c
    tot[e <= 0.5] *= 0.6                 # sea: keep visible but lighter
    return tot


def build(panel, store: Path, at: pd.Timestamp, dem_path: Path, fits: dict | None):
    store = Path(store)
    if not Path(dem_path).exists() or not (store / "weather.csv.gz").exists():
        return None
    ter, grid = terrain(dem_path)
    # display weights: fitted strengths (summed over pollutants, normalised) — small floor so every source shows
    weights = {e.key: 0.02 for e in plume.EMITTERS}
    if fits:
        for p, res in fits.items():
            q = res.get("q_gs", {})
            tot = sum(q.values()) or 1
            for k, v in q.items():
                weights[k] += v / tot
    allh = _hours(panel, store, at, past=9)
    hours = [h for h in allh if h["k"] >= -6]
    if not hours:
        return None
    W = _wind(allh, at)
    W.cls_fn = W.classes([_cls(h) for h in allh])
    fps = [_puff_footprint(h, W, (h["t"] - at).total_seconds(), grid, weights) for h in hours]
    vmax = np.percentile(np.concatenate([f.ravel() for f in fps]), 99.7) or 1
    frames = []
    for h, f in zip(hours, fps):
        q8 = np.clip(255 * np.sqrt(f / vmax), 0, 255).astype(np.uint8)
        frames.append({"time": h["t"].tz_convert(TZ).isoformat(), "k": h["k"], "obs": h["obs"],
                       "wd10": round(h["wd10"]), "ws10": round(h["ws10"], 1), "wd100": round(h["wd100"]),
                       "ws100": round(h["ws100"], 1), "blh": None if h["blh"] is None else round(h["blh"]),
                       "calm": h["ws10"] < CALM_MS,
                       "foot": _b64(q8)})
    # hourly wind series for the browser's puff model (it recomputes the plume for any minute)
    wind = {"t": [round((h["t"] - at).total_seconds()) for h in allh],
            "u10": [round(float(v), 3) for v in W.u10], "v10": [round(float(v), 3) for v in W.v10],
            "u100": [round(float(v), 3) for v in W.u100], "v100": [round(float(v), 3) for v in W.v100],
            "blh": [h["blh"] for h in allh], "ws10": [round(h["ws10"], 2) for h in allh],
            "cls": [_cls(h) for h in allh],
            "puff": {"dt": puff.DT, "step": puff.STEP, "max_age": puff.MAX_AGE, "max_dist": puff.MAX_DIST,
                     "min_drift": puff.MIN_DRIFT}}
    em = [{"key": e.key, "source": e.source, "name": e.name, "x": xy(e.lat, e.lon)[0], "y": xy(e.lat, e.lon)[1],
           "h": e.h, "F": e.F, "s0": e.sigma0, "known": e.known_height, "ground": e.h < 30, "w": round(weights[e.key], 3)} for e in plume.EMITTERS]
    st = [{"key": s.key, "name": s.name, "x": xy(s.lat, s.lon)[0], "y": xy(s.lat, s.lon)[1]} for s in STATIONS
          if s.key in panel]
    places = [{"name": n, "x": xy(a, b)[0], "y": xy(a, b)[1], "big": True} for n, a, b in PLACES]
    landmarks = []
    ml = Path(dem_path).parent / "maplabels.json"
    if ml.exists():
        lab = json.loads(ml.read_text())
        places, landmarks = lab["places"], lab["landmarks"]
    bm = Path(dem_path).parent / "basemap_meta.json"
    basemap = json.loads(bm.read_text()) if bm.exists() else None
    return {"terrain": ter, "emitters": em, "stations": st, "places": places, "landmarks": landmarks,
            "basemap": basemap, "frames": frames, "wind": wind,
            "now_index": next(i for i, f in enumerate(frames) if f["k"] >= 0)}
