"""Next-24-hours outlook for the west side, learned from the station record.

From the history we learn P(any west station elevated | wind sector, wind speed class, night/day) at
El Lauredal. The model forecast wind is mapped onto that table. This is an empirical risk, not a
dispersion forecast, and the page says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CALM_MS, SOURCES, STATION_BY_KEY, TZ
from .geo import angdiff, bearing

SECT = 30
WS_BINS = [0, CALM_MS, 2.5, 99]
MODEL_TO_MAST = 0.7      # El Lauredal's mast reads ~0.7x the model's 10 m wind (2026 comparison)


def _cls(wd, ws, hour_local):
    sec = (((np.asarray(wd) + SECT / 2) // SECT) % (360 // SECT)).astype(int)
    wcl = np.digitize(ws, WS_BINS[1:-1])
    night = ((hour_local >= 20) | (hour_local < 8)).astype(int)
    return sec, wcl, night


def risk_table(panel):
    lau = panel["lauredal"]
    elev = np.zeros(len(lau), bool)
    for k in ("lauredal", "argentina", "santabarbara"):
        if k in panel:
            elev |= panel[k]["elevated"].to_numpy(bool)
    ok = lau["wd"].notna() & lau["ws"].notna()
    hl = lau.index.tz_convert(TZ).hour.to_numpy()
    sec, wcl, night = _cls(lau["wd"].to_numpy(float), lau["ws"].to_numpy(float), hl)
    df = pd.DataFrame({"sec": sec, "wcl": wcl, "night": night, "elev": elev})[ok.to_numpy()]
    g = df.groupby(["sec", "wcl", "night"])["elev"].agg(["mean", "size"]).reset_index()
    base = float(df["elev"].mean())
    # shrink small cells towards the base rate
    g["p"] = (g["mean"] * g["size"] + base * 20) / (g["size"] + 20)
    return {(int(r.sec), int(r.wcl), int(r.night)): float(r.p) for r in g.itertuples()}, base


def outlook(panel, forecast_path: Path, now_utc: pd.Timestamp, hours=24):
    if not Path(forecast_path).exists():
        return None
    fc = json.loads(Path(forecast_path).read_text())
    t = pd.to_datetime(fc["time"]).tz_localize("UTC")
    f = pd.DataFrame({"wd": fc["wind_direction_10m"], "ws": fc["wind_speed_10m"],
                      "blh": fc.get("boundary_layer_height", [None] * len(t))}, index=t)
    f = f[(f.index > now_utc) & (f.index <= now_utc + pd.Timedelta(hours=hours))].dropna(subset=["wd", "ws"])
    if f.empty:
        return None
    table, base = risk_table(panel)
    ws_mast = f["ws"].to_numpy(float) * MODEL_TO_MAST
    hl = f.index.tz_convert(TZ).hour.to_numpy()
    sec, wcl, night = _cls(f["wd"].to_numpy(float), ws_mast, hl)
    lau = STATION_BY_KEY["lauredal"]
    out = []
    for i, ts in enumerate(f.index):
        p = table.get((int(sec[i]), int(wcl[i]), int(night[i])), base)
        upwind = None
        if ws_mast[i] >= CALM_MS:
            best = 0
            for s in SOURCES:
                a = float(np.exp(-0.5 * (angdiff(f["wd"].iloc[i], bearing(lau.lat, lau.lon, s.lat, s.lon)) /
                                         (18 + 25 / max(ws_mast[i], 0.5) + s.half_width_deg)) ** 2))
                if a > 0.5 and a > best:
                    best, upwind = a, s.key
        level = "alta" if p >= 1.55 * base else ("media" if p >= 1.15 * base else "baja")
        out.append({"time": ts.tz_convert(TZ).isoformat(), "wd": round(float(f["wd"].iloc[i])),
                    "ws": round(float(ws_mast[i]), 1), "calm": bool(ws_mast[i] < CALM_MS), "upwind": upwind,
                    "p": round(p, 3), "level": level,
                    "blh": None if pd.isna(f["blh"].iloc[i]) else round(float(f["blh"].iloc[i]))})
    return {"base": round(base, 3), "hours": out}
