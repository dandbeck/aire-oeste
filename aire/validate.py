"""Validation.

1. `score_against_truth` — simulated data only: how often the named likely source was right.
2. `wind_clustering_test` — the 'one-evening test' for REAL data: do high-pollution hours at the
   west stations cluster by wind direction, and do those directions line up with known sources?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import SECTOR
from .config import SOURCES, STATION_BY_KEY, STAGNANT, TRAFFIC, UNCLEAR
from .geo import bearing


def score_against_truth(station_attr: pd.DataFrame, truth: pd.DataFrame) -> dict:
    m = station_attr.merge(truth, on=["time", "station"])
    e = m[m.elevated].copy()
    e["truth"] = e["true_source"].replace({"traffic": TRAFFIC})
    named = e[~e["top"].isin([UNCLEAR, STAGNANT])]
    windy = named[~named["true_calm"]]
    res = {
        "elevated_station_hours": int(len(e)),
        "share_calm": float((e["top"] == STAGNANT).mean() + e["true_calm"].mean()) / 2,
        "named_share": float(len(named) / max(len(e), 1)),
        "accuracy_named": float((named["top"] == named["truth"]).mean()),
        "accuracy_named_windy": float((windy["top"] == windy["truth"]).mean()),
        "precision_by_source": {k: float((g["top"] == g["truth"]).mean())
                                for k, g in named.groupby("top") if len(g) >= 20},
        "recall_by_source": {k: float((g["top"] == g["truth"]).mean())
                             for k, g in windy.groupby("truth") if len(g) >= 20},
        "confusion": pd.crosstab(named["top"], named["truth"]),
    }
    return res


def wind_clustering_test(panel, roses, stations=("lauredal", "argentina")) -> list[dict]:
    """For each west station & pollutant: does the CPF rose have a clear peak, and is it near a source?
    A peak is 'clear' when the best 30° arc has >= 2x the station's overall high-hour rate."""
    out = []
    for st_key in stations:
        st = STATION_BY_KEY[st_key]
        for p in ["PM10", "SO2", "BEN"]:
            r = roses.get((st_key, p))
            if r is None:
                continue
            c = r["cpf"]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sm = np.array([np.nanmean([c[(i + j) % len(c)] for j in (-1, 0, 1)]) for i in range(len(c))])
            i = int(np.nanargmax(sm))
            peak_dir = i * SECTOR
            ratio = sm[i] / 0.1
            near = []
            for s in SOURCES:
                b = bearing(st.lat, st.lon, s.lat, s.lon)
                dlt = abs((peak_dir - b + 180) % 360 - 180)
                near.append((max(0.0, dlt - s.half_width_deg), s.key, round(b)))
            near.sort()
            out.append({"station": st_key, "pollutant": p, "peak_dir": peak_dir, "peak_ratio": round(float(ratio), 2),
                        "clear_peak": bool(ratio >= 2.0), "nearest_source": near[0][1],
                        "source_bearing": near[0][2], "offset_deg": round(float(near[0][0])),
                        "points_at_source": bool(ratio >= 2.0 and near[0][0] <= 20)})
    return out
