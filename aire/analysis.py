"""Baselines, elevated-hour flags, wind assignment and pollution roses (CPF)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CALM_MS, ELEVATED_FLOOR, ELEVATED_RATIO, STATION_BY_KEY, STATIONS, TRACKED, TZ

SECTOR = 10   # degrees per rose sector


def to_panel(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """station key -> hourly frame on a complete UTC index."""
    idx = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
    out = {}
    for key, g in df.groupby("station"):
        out[key] = g.set_index("time").drop(columns="station").reindex(idx)
    return out


def assign_wind(panel: dict[str, pd.DataFrame], window_h: int = 2) -> None:
    """Add wd/ws columns (vector mean of last `window_h` hours at the station's met mast).
    Falls back to any other met station when the assigned one is missing."""
    met = {}
    for k, f in panel.items():
        if f["dd"].notna().sum() > 0.3 * len(f):
            r = np.radians(f["dd"])
            u = (f["vv"] * np.sin(r)).rolling(window_h, min_periods=1).mean()
            v = (f["vv"] * np.cos(r)).rolling(window_h, min_periods=1).mean()
            wd = (np.degrees(np.arctan2(u, v)) + 360) % 360
            ws = f["vv"].rolling(window_h, min_periods=1).mean()
            met[k] = (wd, ws)
    for k, f in panel.items():
        pref = STATION_BY_KEY[k].met_station
        order = [pref] + [m for m in met if m != pref]
        wd = pd.Series(np.nan, index=f.index)
        ws = pd.Series(np.nan, index=f.index)
        for m in order:
            if m in met:
                fill = wd.isna()
                wd[fill], ws[fill] = met[m][0][fill], met[m][1][fill]
        f["wd"], f["ws"] = wd, ws


def add_baselines(panel: dict[str, pd.DataFrame], days: int = 30) -> None:
    """Per pollutant: rolling `days`-day median for the same local hour-of-day (past only),
    then an `elev_<p>` flag and a `ratio_<p>` = conc / baseline."""
    for k, f in panel.items():
        local_hour = f.index.tz_convert(TZ).hour
        for p in TRACKED:
            s = f[p]
            if s.notna().sum() < 24 * 14:
                f[f"base_{p}"] = np.nan
                f[f"elev_{p}"] = False
                f[f"ratio_{p}"] = np.nan
                continue
            base = pd.Series(np.nan, index=f.index)
            for h in range(24):
                sub = s[local_hour == h]
                base[sub.index] = sub.rolling(f"{days}D", min_periods=7).median().shift(1)
            f[f"base_{p}"] = base
            f[f"ratio_{p}"] = s / base
            f[f"elev_{p}"] = (s >= ELEVATED_RATIO * base) & (s >= ELEVATED_FLOOR[p])
        f["elevated"] = f[[f"elev_{p}" for p in TRACKED]].any(axis=1)


def cpf(f: pd.DataFrame, p: str, q: float = 0.9, min_n: int = 30):
    """Conditional Probability Function by 10° sector: P(conc >= q-quantile | wind from sector).
    Returns (cpf array len 36 with NaN where n<min_n, counts, threshold)."""
    d = f[[p, "wd", "ws"]].dropna()
    d = d[d["ws"] >= CALM_MS]
    nsec = 360 // SECTOR
    if len(d) < 500:
        return np.full(nsec, np.nan), np.zeros(nsec, int), np.nan
    thr = d[p].quantile(q)
    sec = ((d["wd"] + SECTOR / 2) // SECTOR).astype(int) % nsec
    n = np.bincount(sec, minlength=nsec)
    hi = np.bincount(sec[d[p] >= thr], minlength=nsec)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = hi / n
    c[n < min_n] = np.nan
    return c, n, float(thr)


def all_roses(panel, pollutants=("PM10", "SO2", "BEN", "NO2")):
    roses = {}
    for k, f in panel.items():
        for p in pollutants:
            if f[p].notna().sum() > 1000:
                c, n, thr = cpf(f, p)
                if np.isfinite(c).any():
                    roses[(k, p)] = {"cpf": c, "n": n, "thr": thr}
    return roses


def cpf_support(roses, station, p, bearing_deg, base_rate=0.1):
    """How strongly the long-term record supports pollution arriving from `bearing_deg`.
    1.0 = no information; >1 = high hours over-represented from that direction."""
    r = roses.get((station, p))
    if r is None:
        return 1.0
    c = r["cpf"]
    i = int(((bearing_deg + SECTOR / 2) // SECTOR) % len(c))
    vals = [c[(i + j) % len(c)] for j in (-1, 0, 1)]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return 1.0
    return float(np.clip(np.mean(vals) / base_rate, 0.3, 4.0))


def prepare(df: pd.DataFrame, dust: pd.Series | None = None):
    panel = to_panel(df)
    panel = {k: f for k, f in panel.items()
             if max(f[p].notna().sum() for p in ("PM10", "SO2", "NO2")) > 24 * 14}   # drop dead stations
    if dust is not None:
        for f in panel.values():
            f["dust"] = dust.reindex(f.index)
    assign_wind(panel)
    add_baselines(panel)
    roses = all_roses(panel)
    roses["_lift"] = lift_tables(panel)
    return panel, roses


__all__ = ["prepare", "to_panel", "assign_wind", "add_baselines", "cpf", "all_roses", "cpf_support", "STATIONS"]


LIFT_SECT = 30
LIFT_WS = [1.0, 2.5]      # calm | light | windy


def _lift_keys(wd, ws, hour_local):
    sec = (((np.asarray(wd) + LIFT_SECT / 2) // LIFT_SECT) % (360 // LIFT_SECT))
    wcl = np.digitize(np.asarray(ws), LIFT_WS)
    night = ((hour_local >= 20) | (hour_local < 8)).astype(int)
    return sec, wcl, night


def lift_tables(panel, pollutants=("PM10", "SO2", "BEN", "NO2"), q=0.9, prior=25):
    """Empirical lift of P(top-10% hour) by (wind sector, speed class, night) per station x pollutant,
    shrunk towards 1 for small cells. Learned from the station's own record."""
    out = {}
    for k, f in panel.items():
        hl = f.index.tz_convert(TZ).hour.to_numpy()
        for p in pollutants:
            if p not in f or f[p].notna().sum() < 1500:
                continue
            ok = f[p].notna() & f["wd"].notna() & f["ws"].notna()
            hi = (f[p] >= f[p].quantile(q)).to_numpy(float)
            sec, wcl, night = _lift_keys(f["wd"].to_numpy(float), f["ws"].to_numpy(float), hl)
            d = pd.DataFrame({"s": sec, "w": wcl, "n": night, "hi": hi})[ok.to_numpy()]
            d["s"] = d["s"].astype(int)
            base = d["hi"].mean()
            g = d.groupby(["s", "w", "n"])["hi"].agg(["sum", "size"])
            lift = ((g["sum"] + prior * base) / (g["size"] + prior)) / base
            out[(k, p)] = {tuple(map(int, i)): float(v) for i, v in lift.items()}
    return out


def lift_lookup(tables, station, p, wd, ws, hour_local):
    t = tables.get((station, p))
    if t is None:
        return np.ones(len(np.atleast_1d(wd)))
    sec, wcl, night = _lift_keys(np.nan_to_num(wd), np.nan_to_num(ws), hour_local)
    return np.array([t.get((int(a), int(b), int(c)), 1.0) for a, b, c in zip(sec, wcl, night)])
