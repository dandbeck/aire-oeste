"""European Air Quality Index bands and the 'good day for the park?' verdict."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BARRIOS, EAQI_BANDS, EAQI_NAMES

RUNNING_24H = {"PM10", "PM25"}


def band(pollutant: str, value: float) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    for i, ub in enumerate(EAQI_BANDS[pollutant]):
        if value <= ub:
            return i
    return len(EAQI_BANDS[pollutant])


def station_index(f: pd.DataFrame, at: pd.Timestamp) -> dict:
    """EAQI for one station at time `at`: worst pollutant wins."""
    out = {"pollutants": {}}
    for p in EAQI_BANDS:
        if p not in f.columns:
            continue
        if p in RUNNING_24H:
            win = f.loc[at - pd.Timedelta(hours=23):at, p]
            v = win.mean() if win.notna().sum() >= 18 else np.nan
        else:
            win = f.loc[at - pd.Timedelta(hours=2):at, p].dropna()
            v = win.iloc[-1] if len(win) else np.nan
        b = band(p, v)
        if b is not None:
            out["pollutants"][p] = {"value": round(float(v), 1), "band": b}
    if out["pollutants"]:
        worst = max(out["pollutants"].items(), key=lambda kv: kv[1]["band"])
        out["band"], out["driver"] = worst[1]["band"], worst[0]
    else:
        out["band"], out["driver"] = None, None
    return out


VERDICT = {
    0: ("Sí, buen día para el parque", "Yes, a good day for the park"),
    1: ("Sí, buen día para el parque", "Yes, a good day for the park"),
    2: ("Vale, pero con precaución si hay asma o niños pequeños",
        "OK, but take care with asthma or small children"),
    3: ("Mejor otro momento u otro parque", "Better another time or another park"),
    4: ("Hoy no: evita el ejercicio al aire libre", "Not today: avoid outdoor exercise"),
    5: ("Hoy no: evita el ejercicio al aire libre", "Not today: avoid outdoor exercise"),
}


def barrio_verdicts(panel, at: pd.Timestamp) -> list[dict]:
    res = []
    for name, stations in BARRIOS:
        idxs = [(k, station_index(panel[k], at)) for k in stations if k in panel]
        idxs = [(k, i) for k, i in idxs if i["band"] is not None]
        if not idxs:
            res.append({"barrio": name, "band": None})
            continue
        k, i = max(idxs, key=lambda x: x[1]["band"])     # be conservative: worst representative station
        res.append({"barrio": name, "station": k, "band": i["band"], "driver": i["driver"],
                    "band_es": EAQI_NAMES[i["band"]][0], "band_en": EAQI_NAMES[i["band"]][1],
                    "verdict_es": VERDICT[i["band"]][0], "verdict_en": VERDICT[i["band"]][1],
                    "pollutants": i["pollutants"]})
    return res
