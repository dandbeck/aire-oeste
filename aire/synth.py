"""Simulated dataset for the sandbox (real data is not reachable from here).

Writes CSVs in the exact Ayuntamiento format plus a truth file saying which source really drove
each station-hour, so the attribution can be scored. A simple 'plume-lite' model:
a station gets a source's pollution when the wind blows from the source towards it, diluted by
wind speed and distance; weak winds meander (wider cone); calm hours build up locally.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import SOURCES, STATIONS
from .geo import angdiff, bearing, distance_km

# Which pollutants each station measures (assumed from the 2019 network table — check on real files)
MEASURES = {
    "constitucion": ["PM10", "PM25", "SO2", "NO2", "CO", "O3", "BEN", "dd", "vv"],
    "argentina": ["PM10", "SO2", "NO2", "CO", "O3", "BEN"],
    "felgueroso": ["PM10", "SO2", "NO2", "CO", "O3"],
    "castilla": ["PM10", "SO2", "NO2", "CO", "O3"],
    "montevil": ["PM10", "PM25", "SO2", "NO2", "O3", "dd", "vv"],
    "santabarbara": ["PM10", "PM25", "NO2", "CO"],
    "lauredal": ["PM10", "PM25", "NO2", "O3", "BEN", "dd", "vv"],
}

# Emission strength per source & pollutant (µg/m³ at 2 km, 1 m/s, dead centre of the plume)
EMIS = {
    "siderurgia": {"PM10": 70, "PM25": 30, "SO2": 22, "NO2": 25, "BEN": 9.0},
    "musel": {"PM10": 55, "PM25": 9, "SO2": 2, "NO2": 6, "BEN": 0.2},
    "abono": {"PM10": 22, "PM25": 12, "SO2": 75, "NO2": 45, "BEN": 0.2},
}
BACKGROUND = {"PM10": 13, "PM25": 7, "SO2": 2.5, "NO2": 9, "BEN": 0.4, "CO": 0.2, "O3": 55}
TRAFFIC = {"traffic": {"NO2": 32, "PM10": 9, "PM25": 4, "CO": 0.35, "BEN": 0.6},
           "background": {"NO2": 10, "PM10": 4, "PM25": 2, "CO": 0.1, "BEN": 0.2},
           "industrial": {"NO2": 14, "PM10": 6, "PM25": 3, "CO": 0.15, "BEN": 0.3}}

# Wind regimes: (mean direction 'from', mean speed m/s, winter prob, summer prob)
REGIMES = [
    ("NE", 45, 3.8, 0.12, 0.38),
    ("SSW", 200, 3.5, 0.30, 0.15),
    ("W", 275, 6.0, 0.22, 0.17),
    ("NW", 315, 5.0, 0.16, 0.18),
    ("calm", None, 0.6, 0.20, 0.12),
]


def _wind(times: pd.DatetimeIndex, rng) -> tuple[np.ndarray, np.ndarray]:
    days = times.normalize().unique()
    doy = days.dayofyear.values
    summer = 0.5 - 0.5 * np.cos(2 * np.pi * (doy - 15) / 365)    # 0 in mid-Jan, 1 in mid-Jul
    regime_idx = np.zeros(len(days), int)
    cur = 0
    for i, s in enumerate(summer):
        if i == 0 or rng.random() > 0.65:
            p = np.array([w * (1 - s) + su * s for _, _, _, w, su in REGIMES])
            cur = rng.choice(len(REGIMES), p=p / p.sum())
        regime_idx[i] = cur
    day_map = dict(zip(days, regime_idx))
    reg = np.array([day_map[t] for t in times.normalize()])
    local_hour = ((times.hour + 1) % 24).values
    n = len(times)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 9)
    dd = np.empty(n)
    vv = np.empty(n)
    for k, (name, mdir, msp, _, _) in enumerate(REGIMES):
        m = reg == k
        if name == "calm":
            dd[m] = rng.uniform(0, 360, m.sum())
            vv[m] = np.clip(rng.lognormal(np.log(msp), 0.4, m.sum()), 0.1, 1.6)
            continue
        d = mdir + noise[m]
        sp = msp * (0.8 + 0.4 * np.sin(np.pi * (local_hour[m] - 8) / 12).clip(0)) * rng.lognormal(0, 0.25, m.sum())
        if name == "NE":   # land breeze at night: turns southerly and weak
            night = (local_hour[m] < 9) | (local_hour[m] > 21)
            d = np.where(night, 180 + noise[m], d)
            sp = np.where(night, sp * 0.45, sp)
        dd[m] = d % 360
        vv[m] = np.clip(sp, 0.2, 15)
    return dd, vv


def generate(out_dir: Path, end="2026-12-11 10:00", hours=2 * 365 * 24, seed=7):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=hours, freq="h")
    n = len(times)
    dd0, vv0 = _wind(times, rng)
    local = times.tz_convert("Europe/Madrid")
    lh = local.hour.values
    weekday = local.dayofweek.values < 5
    rush = 0.5 + 0.9 * np.exp(-0.5 * ((lh - 8.5) / 1.3) ** 2) + 0.8 * np.exp(-0.5 * ((lh - 19.5) / 1.6) ** 2)
    rush = rush * np.where(weekday, 1.0, 0.7)
    doy = local.dayofyear.values
    winter = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365)

    # Source activity: slow drift + occasional upsets (lognormal bursts lasting hours)
    activity = {}
    for s in SOURCES:
        a = np.ones(n) * rng.uniform(0.85, 1.15)
        n_upsets = int(hours / 24 / 9)     # roughly one upset every 9 days
        for start in rng.integers(0, n - 12, n_upsets):
            a[start:start + rng.integers(2, 10)] *= rng.uniform(2.0, 4.0)
        activity[s.key] = a

    rows, truth = [], []
    for st in STATIONS:
        # station-specific wind: small rotation + speed factor (only measured at met stations)
        rot = {"constitucion": 8, "montevil": 12}.get(st.key, 0)
        spf = {"montevil": 0.8, "constitucion": 0.9}.get(st.key, 1.0)
        dd = (dd0 + rot + rng.normal(0, 6, n)) % 360
        vv = np.clip(vv0 * spf * rng.lognormal(0, 0.1, n), 0.1, None)
        u = np.maximum(vv0, 0.5)   # dispersion uses the 'true' regional wind
        calm = vv0 < 1.0
        contrib = {}
        for s in SOURCES:
            b = bearing(st.lat, st.lon, s.lat, s.lon)
            d = distance_km(st.lat, st.lon, s.lat, s.lon)
            sigma = 14 + 18 / u + s.half_width_deg
            plume = np.exp(-0.5 * (angdiff(dd0, b) / sigma) ** 2)
            dil = (1 / u) * (2.0 / d) ** 1.4
            fac = np.ones(n)
            if s.tall_stack:
                fac *= np.clip(u / 4.5, 0.25, 1.3) * (1 - np.exp(-d / 2.5))
            stag = np.where(calm, 0.22 * (2.0 / d) ** 1.5, 0)    # calm: weak isotropic build-up
            for p, q in EMIS[s.key].items():
                e = q * activity[s.key]
                if s.wind_erosion and p in ("PM10", "PM25"):
                    e = e * np.clip((vv0 / 5.0) ** 2.2, 0.05, 4)
                contrib[(s.key, p)] = e * (plume * dil * fac * np.where(calm, 0.3, 1) + stag)
        tr = TRAFFIC[st.kind]
        vent = np.clip(3.0 / np.maximum(vv0, 0.6), 0.5, 3.0)
        data = {}
        for p in ["PM10", "PM25", "SO2", "NO2", "BEN", "CO"]:
            base = BACKGROUND[p] * (1 + 0.3 * winter)
            traffic = tr.get(p, 0) * rush * vent
            ind = sum(contrib.get((s.key, p), 0) for s in SOURCES)
            val = (base + traffic + ind) * rng.lognormal(0, 0.18, n)
            data[p] = val
            contrib[("traffic", p)] = traffic
        o3_base = BACKGROUND["O3"] * (1 + 0.35 * (1 - winter)) * (0.7 + 0.5 * np.sin(np.pi * (lh - 7) / 14).clip(0))
        data["O3"] = np.clip(o3_base - 0.5 * data["NO2"] + rng.normal(0, 6, n), 2, None)
        data["NO"] = data["NO2"] * rng.uniform(0.3, 0.7, n)
        data["dd"], data["vv"] = dd, vv

        # truth: which source dominated the industrial excess (normalised by elevated floors)
        score = {}
        for k in [s.key for s in SOURCES] + ["traffic"]:
            score[k] = (contrib.get((k, "PM10"), 0) / 35 + contrib.get((k, "SO2"), 0) / 20 +
                        contrib.get((k, "BEN"), 0) / 3 + contrib.get((k, "NO2"), 0) / 60 * 0.5)
        keys = list(score)
        mat = np.vstack([score[k] for k in keys])
        dom = np.array(keys)[mat.argmax(0)]
        truth.append(pd.DataFrame({"time": times, "station": st.key, "true_source": dom,
                                   "true_calm": calm,
                                   **{f"c_{k}": score[k] for k in keys}}))

        meas = MEASURES[st.key]
        df = pd.DataFrame({"Estación": st.id, "Título": f"Estación {st.name}", "latitud": st.lat,
                           "longitud": st.lon,
                           "Fecha Solar (UTC)": times.strftime("%Y-%m-%dT%H:%M:%S")})
        for c in ["SO2", "NO", "NO2", "CO", "PM10", "O3", "BEN", "TOL", "MXIL", "PM25", "dd", "vv",
                  "TMP", "HR", "PRB", "RS", "LL"]:
            if c in meas or (c == "NO" and "NO2" in meas):
                v = data[c].round(1 if c not in ("CO",) else 2)
                df[c] = v
            else:
                df[c] = "NA"
        # gaps: random hours + a couple of multi-day outages; some -9999 sentinels
        for c in [c for c in df.columns if c in meas]:
            col = df[c].astype(object)
            col[rng.random(n) < 0.015] = "NA"
            col[rng.random(n) < 0.002] = -9999
            g = rng.integers(0, n - 100)
            col[g:g + rng.integers(24, 96)] = "NA"
            df[c] = col
        rows.append(df)

    full = pd.concat(rows, ignore_index=True)
    full["year"] = full["Fecha Solar (UTC)"].str[:4]
    for y, g in full.groupby("year"):
        g.drop(columns="year").to_csv(out_dir / f"calidad_aire_{y}.csv", index=False, encoding="iso-8859-1")
    pd.concat(truth, ignore_index=True).to_parquet(out_dir / "truth.parquet") if _has_pyarrow() else \
        pd.concat(truth, ignore_index=True).to_pickle(out_dir / "truth.pkl")
    return out_dir


def _has_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def load_truth(d: Path) -> pd.DataFrame:
    d = Path(d)
    return pd.read_parquet(d / "truth.parquet") if (d / "truth.parquet").exists() else pd.read_pickle(d / "truth.pkl")
