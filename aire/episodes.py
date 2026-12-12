"""Group elevated hours in the west of the city into pollution episodes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .attribution import CANDS
from .config import SOURCES, STATIONS, TZ

WEST = [s.key for s in STATIONS if s.west]
EPISODE_POLL = ["PM10", "SO2", "BEN"]     # NO2-only hours are traffic, not industrial episodes


def detect(panel, hour_attr: pd.DataFrame, min_hours: int = 2, max_gap: int = 1) -> pd.DataFrame:
    idx = panel[WEST[0]].index
    flag = np.zeros(len(idx), bool)
    for k in WEST:
        f = panel[k]
        for p in EPISODE_POLL:
            flag |= f[f"elev_{p}"].to_numpy(bool)

    # merge runs separated by <= max_gap clean hours
    runs, start, last = [], None, None
    for i, on in enumerate(flag):
        if on:
            if start is None:
                start = i
            elif i - last > max_gap + 1:
                runs.append((start, last))
                start = i
            last = i
    if start is not None:
        runs.append((start, last))

    ha = hour_attr.set_index("time")
    rows = []
    for a, b in runs:
        if b - a + 1 < min_hours:
            continue
        t0, t1 = idx[a], idx[b]
        span = slice(t0, t1)
        stations, polls, peaks = set(), set(), {}
        for k in WEST:
            f = panel[k].loc[span]
            for p in EPISODE_POLL:
                e = f[f"elev_{p}"]
                if e.any():
                    stations.add(k)
                    polls.add(p)
                    v = f.loc[e, p].max()
                    if p not in peaks or v > peaks[p][0]:
                        peaks[p] = (float(v), k)
        h = ha.loc[span]
        h = h[h["n_elevated"] > 0]
        probs = h[[f"p_{c}" for c in CANDS]].sum()
        probs = probs / probs.sum() if probs.sum() > 0 else probs
        top = probs.idxmax()[2:] if len(probs) else ""
        ptop = float(probs.max()) if len(probs) else 0.0
        srt = probs.sort_values(ascending=False)
        ind = {f"p_{s.key}" for s in SOURCES}
        label = top
        if len(srt) > 1 and srt.index[0] in ind and srt.index[1] in ind and srt.iloc[0] - srt.iloc[1] < 0.1 \
                and srt.iloc[0] + srt.iloc[1] > 0.6:
            label = "oeste"
        calm_share = float(h["calm"].mean()) if len(h) and "calm" in h else 0.0
        dust_share = float(h["dust"].mean()) if len(h) and "dust" in h else 0.0
        hint = None   # in stagnant episodes, the pollutant mix can still hint at a source (no direction)
        if dust_share > 0.5:
            label, top = "polvo", "polvo"
        if top == "estancamiento" and len(srt) > 1 and srt.index[1][2:] in {s.key for s in SOURCES} \
                and srt.iloc[1] >= 0.25:
            hint = srt.index[1][2:]
        conf = "alta" if ptop >= 0.6 and len(stations) >= 2 else ("media" if ptop >= 0.45 else "baja")
        if calm_share > 0.5:
            conf = "baja"
        wdir = panel["lauredal"].loc[span, "wd"]
        wsp = panel["lauredal"].loc[span, "ws"]
        rows.append({
            "start": t0.tz_convert(TZ), "end": t1.tz_convert(TZ), "hours": b - a + 1,
            "stations": sorted(stations), "pollutants": sorted(polls),
            "peaks": {p: {"value": round(v, 1), "station": s} for p, (v, s) in peaks.items()},
            "likely": label, "p_likely": round(ptop, 2), "confidence": conf,
            "calm_share": round(calm_share, 2), "hint": hint,
            "mech": (h["mech"].value_counts().idxmax() if "mech" in h and len(h) else ""),
            "wind_dir": float(np.degrees(np.arctan2(np.sin(np.radians(wdir)).mean(),
                                                    np.cos(np.radians(wdir)).mean())) % 360) if wdir.notna().any() else None,
            "wind_speed": round(float(wsp.mean()), 1) if wsp.notna().any() else None,
        })
    return pd.DataFrame(rows)
