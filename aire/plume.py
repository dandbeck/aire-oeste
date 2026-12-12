"""Gaussian plume model, calibrated against the stations.

Forward part (physics): for every hour, each emission point and each station, the ground-level
concentration a unit release (1 g/s) would cause, using
  - wind direction/speed (El Lauredal mast near the ground, model 100 m wind for tall stacks),
  - Pasquill-Gifford stability from wind speed and day/night, Briggs rural dispersion curves,
  - Briggs plume rise from an assumed buoyancy flux,
  - the model's mixing height: a plume released above it can't reach the ground.

Inverse part (data): emission rates are unknown hour by hour, so for each pollutant we fit one
non-negative strength per emission point (NNLS) so the summed plumes best match the measured excess over
background at all stations. The fit is trained on the earlier months and scored on the later ones.

Known chimney heights (PLAN.md §11): Aboño 1 >175 m, Aboño 2 225 m. Everything marked ASSUMED is a guess
that the AAI "focos" table would replace.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import STATION_BY_KEY, TZ

G = 9.81


@dataclass(frozen=True)
class Emitter:
    key: str
    source: str          # parent source key used on the site
    name: str
    lat: float
    lon: float
    h: float             # release height (m)
    F: float             # buoyancy flux (m4/s3), 0 = no rise
    sigma0: float        # initial spread (m) for area/fugitive sources
    wind_erosion: bool = False
    known_height: bool = False


EMITTERS = [
    # positions and heights from OpenStreetMap (man_made=chimney, height tags) unless marked ASSUMED
    Emitter("abono2", "abono", "Aboño, chimenea principal (225 m)", 43.55359, -5.72181, 225, 400, 0, known_height=True),
    Emitter("abono1", "abono", "Aboño 1 (carbón, >175 m)", 43.55233, -5.72292, 175, 300, 0, known_height=True),
    Emitter("cemento", "abono", "Cementera de Aboño (horno, ASSUMED 70 m)", 43.5604, -5.7226, 70, 60, 0),
    Emitter("sinter", "siderurgia", "Siderurgia: chimeneas de 130 m", 43.52692, -5.72780, 130, 120, 0, known_height=True),
    Emitter("fugitivo", "siderurgia", "Siderurgia: baterías y patios (ras de suelo)", 43.5245, -5.7200, 15, 0, 150),
    Emitter("musel", "musel", "EBHISA: pilas de graneles (ras de suelo)", 43.5674, -5.6907, 5, 0, 250, wind_erosion=True),
]

# Briggs (1973) rural dispersion coefficients: (ay, az, bz_coef, bz_pow) per class
_SY = {"A": .22, "B": .16, "C": .11, "D": .08, "E": .06, "F": .04}


def _sigmas(x, cls):
    x = np.maximum(x, 1.0)
    sy = np.array([_SY[c] for c in cls]) * x / np.sqrt(1 + 1e-4 * x)
    sz = np.empty_like(x)
    for c in "ABCDEF":
        m = cls == c
        xm = x[m]
        if c == "A":
            sz[m] = 0.20 * xm
        elif c == "B":
            sz[m] = 0.12 * xm
        elif c == "C":
            sz[m] = 0.08 * xm / np.sqrt(1 + 2e-4 * xm)
        elif c == "D":
            sz[m] = 0.06 * xm / np.sqrt(1 + 1.5e-3 * xm)
        elif c == "E":
            sz[m] = 0.03 * xm / (1 + 3e-4 * xm)
        else:
            sz[m] = 0.016 * xm / (1 + 3e-4 * xm)
    return sy, sz


def sun_elevation(hour_local, month, lat=43.54, lon=-5.70):
    """Approximate solar elevation (deg) at mid-month, from local clock hour (CET/CEST)."""
    hour_local = np.asarray(hour_local, float) + 0.5
    month = np.asarray(month, int)
    utc = hour_local - np.where((month >= 4) & (month <= 10), 2, 1)
    doy = (month - 1) * 30.4 + 15
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians(15 * (utc + lon / 15 - 12))
    phi = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)))


def stability(ws, hour_local, month):
    """Pasquill-Turner classes from wind speed and solar elevation (no cloud data, so insolation is an upper bound)."""
    ws = np.asarray(ws, float)
    el = sun_elevation(hour_local, month)
    cls = np.full(ws.shape, "D", dtype="<U1")
    strong, moderate, slight = el > 60, (el > 35) & (el <= 60), (el > 15) & (el <= 35)
    table = [  # (ws upper bound, strong, moderate, slight)
        (2, "A", "B", "B"), (3, "B", "B", "C"), (5, "B", "C", "C"), (6, "C", "D", "D"), (99, "C", "D", "D")]
    lo = 0
    for hi, a_, b_, c_ in table:
        m = (ws >= lo) & (ws < hi)
        cls[m & strong], cls[m & moderate], cls[m & slight] = a_, b_, c_
        lo = hi
    night = el < 0
    cls[night & (ws < 2)] = "F"
    cls[night & (ws >= 2) & (ws < 3)] = "E"
    return cls


def plume_rise(F, u, x, cls):
    """Briggs rise (m) at downwind distance x."""
    if F <= 0:
        return np.zeros_like(x)
    xstar = 14 * F ** 0.625 if F < 55 else 34 * F ** 0.4
    xf = 3.5 * xstar
    neutral = 1.6 * F ** (1 / 3) * np.minimum(x, xf) ** (2 / 3) / u
    s = np.where(cls == "E", G / 293 * 0.02, np.where(cls == "F", G / 293 * 0.035, np.nan))
    stable = 2.6 * (F / (u * np.where(np.isnan(s), 1, s))) ** (1 / 3)
    return np.where(np.isnan(s), neutral, np.minimum(neutral, stable))


def _xy(src_lat, src_lon, rec_lat, rec_lon):
    kx = 111320 * np.cos(np.radians((src_lat + rec_lat) / 2))
    return (rec_lon - src_lon) * kx, (rec_lat - src_lat) * 111320


def unit_concentration(e: Emitter, station_key, wd, ws_low, ws_high, blh, hour_local, month):
    """µg/m3 at the station for a 1 g/s release, hour by hour."""
    st = STATION_BY_KEY[station_key]
    dx, dy = _xy(e.lat, e.lon, st.lat, st.lon)
    tall = e.h >= 100
    u = np.clip(np.where(tall, ws_high, ws_low), 1.0, None)
    to = np.radians((wd + 180) % 360)                      # direction the wind blows towards
    ex, ey = np.sin(to), np.cos(to)
    x = dx * ex + dy * ey                                  # downwind distance
    y = -dx * ey + dy * ex                                 # crosswind distance
    cls = stability(np.clip(ws_low, 0, None), hour_local, month)
    sy, sz = _sigmas(np.maximum(x, 1), cls)
    # hourly meander: wind direction wanders within the hour, much more in light wind (σθ ≈ 0.6 rad at 1 m/s)
    sig_theta = np.clip(0.6 / np.clip(ws_low, 0.5, None), 0.12, 0.9)
    sy = np.sqrt(sy ** 2 + e.sigma0 ** 2 + (np.maximum(x, 1) * sig_theta) ** 2)
    sz = np.sqrt(sz ** 2 + (e.sigma0 / 2) ** 2)
    H = e.h + plume_rise(e.F, u, np.maximum(x, 1), cls)
    c = 1e6 / (np.pi * sy * sz * u) * np.exp(-0.5 * (y / sy) ** 2) * np.exp(-0.5 * (H / sz) ** 2)
    c = np.where(x > 0, c, 0.0)
    trapped = np.where(np.isnan(blh), False, H > blh)      # released above the mixing layer
    c = np.where(trapped, 0.0, c)
    if e.wind_erosion:
        c = c * np.clip(ws_low / 5.0, 0, None) ** 2        # dust lifted by wind (∝ u³ emission / u dilution)
    return np.nan_to_num(c)


def design(panel, weather: pd.DataFrame, stations, wind_station="lauredal"):
    """Unit-concentration matrices: {(station, emitter): array} on the panel's index."""
    idx = panel[wind_station].index
    w = weather.reindex(idx)
    lau = panel[wind_station]
    wd = lau["wd"].to_numpy(float)
    ws_low = lau["ws"].to_numpy(float)
    # fill mast gaps with the model's 10 m wind (scaled to the mast)
    wd = np.where(np.isnan(wd), w["wind_direction_10m"].to_numpy(float), wd)
    ws_low = np.where(np.isnan(ws_low), 0.7 * w["wind_speed_10m"].to_numpy(float), ws_low)
    ws_high = w["wind_speed_100m"].to_numpy(float)
    ws_high = np.where(np.isnan(ws_high), ws_low * 2.0, ws_high)
    blh = w["boundary_layer_height"].to_numpy(float)
    loc = idx.tz_convert(TZ)
    hl, mon = loc.hour.to_numpy(), loc.month.to_numpy()
    D = {}
    for s in stations:
        for e in EMITTERS:
            D[(s, e.key)] = unit_concentration(e, s, wd, ws_low, ws_high, blh, hl, mon)
    return D, idx


def _excess(f: pd.Series):
    """Measured value minus a slow background (rolling 7-day 10th percentile)."""
    bg = f.rolling("7D", min_periods=24).quantile(0.10)
    return (f - bg).clip(lower=0)


POLL_EMITTERS = {
    "SO2": ["abono2", "abono1", "cemento", "sinter", "fugitivo"],
    "PM10": ["abono2", "abono1", "cemento", "sinter", "fugitivo", "musel"],
    "BEN": ["sinter", "fugitivo"],
}


def fit(panel, weather, pollutant, split="2026-09-01", stations=None):
    stations = stations or [k for k in ("lauredal", "argentina", "santabarbara", "constitucion", "castilla", "montevil")
                            if k in panel and pollutant in panel[k] and panel[k][pollutant].notna().sum() > 2000]
    D, idx = design(panel, weather, stations)
    em = POLL_EMITTERS[pollutant]
    rows_X, rows_y, rows_t, rows_s = [], [], [], []
    for s in stations:
        y = _excess(panel[s][pollutant]).to_numpy(float)
        X = np.column_stack([D[(s, k)] for k in em])
        ok = ~np.isnan(y)
        rows_X.append(X[ok]); rows_y.append(y[ok]); rows_t.append(idx[ok]); rows_s += [s] * int(ok.sum())
    # one background column per station (absorbs local sources the plume model doesn't hold)
    nst = len(stations)
    for i, s in enumerate(stations):
        onehot = np.zeros((len(rows_X[i]), nst)); onehot[:, i] = 1
        rows_X[i] = np.hstack([rows_X[i], onehot])
    X = np.vstack(rows_X); y = np.concatenate(rows_y)
    t = np.concatenate([np.asarray(a) for a in rows_t]); st = np.array(rows_s)
    tsplit = np.datetime64(pd.Timestamp(split, tz="UTC").tz_convert(None))
    tt = pd.DatetimeIndex(t).tz_convert(None).to_numpy() if hasattr(t[0], "tzinfo") else t
    train = tt < tsplit
    # scale columns for a well-conditioned NNLS
    scale = X[train].std(axis=0)
    scale[scale == 0] = 1
    qa, _ = nnls(X[train] / scale, y[train])
    qa = qa / scale
    q, bgq = qa[: len(em)], qa[len(em):]                   # g/s per emitter, background per station
    pred_plume = X[:, : len(em)] @ q
    pred = X @ qa
    tser = pd.DatetimeIndex(tt)

    def r2(m, h=1):
        if m.sum() < 50:
            return None
        if h == 1:
            a, b = pred[m], y[m]
        else:
            g = pd.DataFrame({"p": pred[m], "y": y[m], "s": st[m]}, index=tser[m])
            g = g.groupby(["s", pd.Grouper(freq=f"{h}h")]).mean().dropna()
            a, b = g["p"].to_numpy(), g["y"].to_numpy()
        if a.std() == 0 or len(a) < 20:
            return None
        return float(np.corrcoef(a, b)[0, 1] ** 2)

    out = {"pollutant": pollutant, "emitters": em, "q_gs": dict(zip(em, np.round(q, 2).tolist())),
           "r2_train": r2(train), "r2_test": r2(~train), "r2_test_6h": r2(~train, 6), "stations": {}}
    for s in stations:
        m = st == s
        contrib = {k: float((X[m][:, i] * q[i]).sum()) for i, k in enumerate(em)}
        tot = sum(contrib.values()) or 1
        out["stations"][s] = {"r2_test": r2(m & ~train), "r2_test_6h": r2(m & ~train, 6), "r2_all": r2(m),
                              "plume_share_of_excess": round(float(pred_plume[m].sum() / max(y[m].sum(), 1e-9)), 3),
                              "share": {k: round(v / tot, 3) for k, v in contrib.items()},
                              "modelled_excess_mean": round(float(pred_plume[m].mean()), 2),
                              "observed_excess_mean": round(float(y[m].mean()), 2)}
    return out, q


def hourly_shares(panel, weather, fits, stations):
    """Per hour: modelled contribution share of each parent source, summed over pollutants (normalised by each
    pollutant's typical excess). Used as an extra line of evidence in attribution."""
    D, idx = design(panel, weather, stations)
    acc = {}
    for p, (res, q) in fits.items():
        em = res["emitters"]
        norm = np.mean([v["observed_excess_mean"] for v in res["stations"].values()]) or 1
        for s in stations:
            for i, k in enumerate(em):
                src = next(e.source for e in EMITTERS if e.key == k)
                acc.setdefault((s, src), np.zeros(len(idx)))
                acc[(s, src)] += D[(s, k)] * q[i] / norm
    return acc, idx
