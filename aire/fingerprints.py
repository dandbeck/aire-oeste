"""How each pollutant behaves at each station: direction, wind-speed dependence, time of day, calm share.

The behaviour tells source *types* apart even when they sit in the same direction:
  - chimney plume: arrives in daytime, more often with stronger wind (the plume is carried and mixed down)
  - ground-level / fugitive: arrives at night or in near-calm (cold air draining down the valley)
  - traffic: rush hours, NO2-led
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import CALM_MS, SOURCES, STATION_BY_KEY, TZ
from .geo import bearing

SECT = 30


def _lift(hi: pd.Series, mask: pd.Series) -> float:
    base = hi.mean()
    m = mask & hi.notna()
    if m.sum() < 30 or base == 0:
        return float("nan")
    return float(hi[m].mean() / base)


def behaviour(f: pd.DataFrame, p: str, q: float = 0.9) -> dict | None:
    d = f[[p, "wd", "ws"]].dropna()
    if len(d) < 1500:
        return None
    hi = (d[p] >= d[p].quantile(q)).astype(float)
    hl = pd.Series(d.index.tz_convert(TZ).hour, index=d.index)
    sec = ((d["wd"] + SECT / 2) // SECT % (360 // SECT)).astype(int)
    best = None
    for regime, mask in (("viento", d["ws"] >= 1.5), ("flojo", (d["ws"] >= 0.5) & (d["ws"] < 1.5))):
        cpf = hi[mask].groupby(sec[mask]).agg(["mean", "size"])
        cpf = cpf[cpf["size"] >= 80]["mean"]
        if cpf.empty:
            continue
        cand = (int(cpf.idxmax()) * SECT, float(cpf.max() / hi.mean()), regime)
        if best is None or cand[1] > best[1]:
            best = cand
    if best is None:
        return None
    peak, peak_lift, regime = best
    from_peak = ((d["wd"] - peak + 180) % 360 - 180).abs() <= 45
    day = (hl >= 10) & (hl < 18)
    night = (hl >= 21) | (hl < 7)
    calm = d["ws"] < CALM_MS
    out = {
        "pollutant": p, "threshold": round(float(d[p].quantile(q)), 1), "peak_dir": peak, "peak_regime": regime,
        "peak_lift": round(peak_lift, 2),
        "lift_day": _lift(hi, from_peak & day), "lift_night": _lift(hi, from_peak & night),
        "lift_strong": _lift(hi, from_peak & (d["ws"] >= 2)), "lift_light": _lift(hi, from_peak & (d["ws"] < 1.5)),
        "lift_calm": _lift(hi, calm),
        "peak_hour": int(hi.groupby(hl).mean().idxmax()),
    }
    # behaviour class
    ld, ln = out["lift_day"], out["lift_night"]
    ls, ll = out["lift_strong"], out["lift_light"]
    if peak_lift < 1.6 and (out["lift_calm"] or 0) < 1.6:
        kind = "difuso"           # no clear direction
    elif np.nan_to_num(ld) > 1.3 * np.nan_to_num(ln) and np.nan_to_num(ls) >= np.nan_to_num(ll):
        kind = "chimenea"         # daytime, wind-carried
    elif np.nan_to_num(ln) > 1.3 * np.nan_to_num(ld) or np.nan_to_num(ll) > 1.3 * np.nan_to_num(ls):
        kind = "ras_suelo"        # night / light wind
    else:
        kind = "mixto"
    out["kind"] = kind
    st = None
    for k, v in out.items():
        if isinstance(v, float) and math.isnan(v):
            out[k] = None
        elif isinstance(v, float):
            out[k] = round(v, 2)
    return out


def table(panel, stations=("lauredal", "argentina", "santabarbara", "constitucion", "castilla", "montevil"),
          pollutants=("SO2", "BEN", "PM10", "PM25", "NO2")):
    rows = []
    for k in stations:
        if k not in panel:
            continue
        st = STATION_BY_KEY[k]
        for p in pollutants:
            if p not in panel[k] or panel[k][p].notna().sum() < 1500:
                continue
            b = behaviour(panel[k], p)
            if not b:
                continue
            near = min(SOURCES, key=lambda s: abs((bearing(st.lat, st.lon, s.lat, s.lon) - b["peak_dir"] + 180) % 360 - 180))
            off = abs((bearing(st.lat, st.lon, near.lat, near.lon) - b["peak_dir"] + 180) % 360 - 180)
            b.update({"station": k, "nearest": near.key if off <= 30 + near.half_width_deg else None,
                      "nearest_off": round(off)})
            rows.append(b)
    return rows


MECH = {
    "chimenea": ("humo de chimenea: llega de día y con más viento", "chimney smoke: arrives by day and with more wind"),
    "ras_suelo": ("emisión a ras de suelo: llega de noche o con viento flojo", "ground-level emission: arrives at night or in light wind"),
    "mixto": ("comportamiento mixto", "mixed behaviour"),
    "difuso": ("sin dirección clara", "no clear direction"),
}
