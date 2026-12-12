"""Hourly likely-source attribution.

For every station-hour that is elevated we score each candidate source by
  angular match (is the source upwind?) x fingerprint (is this pollutant typical of it?)
  x long-term support (does this station's pollution rose point that way?)
then combine stations hour by hour, penalising sources that should also have hit a nearby
station that stayed clean (triangulation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import cpf_support, lift_lookup
from .config import TZ
from .config import (CALM_MS, DUST_UGM3, SOURCES, STAGNANT, STATION_BY_KEY, STATION_WEIGHT, TRACKED, TRAFFIC,
                     UNCLEAR)
from .geo import angdiff, bearing, distance_km

CANDS = [s.key for s in SOURCES] + [TRAFFIC, UNCLEAR, STAGNANT]
UNCLEAR_FLOOR = 0.12


def _station_scores(f: pd.DataFrame, st_key: str, roses) -> np.ndarray:
    """Return array (n_hours, len(CANDS)) of unnormalised scores; zeros where not elevated."""
    st = STATION_BY_KEY[st_key]
    n = len(f)
    S = np.zeros((n, len(CANDS)))
    elev = f["elevated"].to_numpy(bool)
    wd, ws = f["wd"].to_numpy(float), f["ws"].to_numpy(float)
    hl = f.index.tz_convert(TZ).hour.to_numpy()

    # weight of each elevated pollutant = log of how far above baseline it is
    w = {}
    for p in TRACKED:
        r = f[f"ratio_{p}"].to_numpy(float)
        e = f[f"elev_{p}"].to_numpy(bool)
        w[p] = np.where(e, np.log(np.clip(r, 1, None)), 0.0)
    wsum = sum(w.values())
    wsum_safe = np.where(wsum > 0, wsum, 1)

    fingers = {}
    for s in SOURCES:
        finger = sum(w[p] * s.fingerprint.get(p, 0.1) for p in TRACKED) / wsum_safe
        if s.wind_erosion:   # open piles only lift dust when it's windy
            pm_share = w["PM10"] / wsum_safe
            finger = finger * (1 - pm_share + pm_share * np.clip(np.nan_to_num(ws / 5.0) ** 2, 0.05, 2.5))
        if s.tall_stack:     # tall stacks loft over nearby stations in light wind
            finger = finger * np.where(ws < 2, 0.6, 1.0)
        fingers[s.key] = finger

    for j, s in enumerate(SOURCES):
        b = bearing(st.lat, st.lon, s.lat, s.lon)
        sigma = 18 + 25 / np.clip(ws, 0.5, None) + s.half_width_deg
        ang = np.exp(-0.5 * (angdiff(wd, b) / sigma) ** 2)
        finger = fingers[s.key]
        # long-term support: does this station's record show high hours under this wind, speed and time of day?
        support = np.zeros(n)
        tot = np.zeros(n)
        for p in TRACKED:
            sp = cpf_support(roses, st_key, p, b)
            lift = lift_lookup(roses.get("_lift", {}), st_key, p, wd, ws, hl)
            support += w[p] * np.sqrt(sp * np.clip(lift, 0.3, 4))
            tot += w[p]
        support = np.where(tot > 0, support / np.where(tot > 0, tot, 1), 1)
        S[:, j] = ang * finger * np.clip(support, 0.4, 2.0)

    # traffic: NO2-led elevation, stronger at traffic stations
    no2_share = w["NO2"] / wsum_safe
    S[:, CANDS.index(TRAFFIC)] = 0.9 * no2_share ** 1.5 * (1.3 if st.kind == "traffic" else 1.0)
    S[:, CANDS.index(UNCLEAR)] = UNCLEAR_FLOOR

    # Calm: no direction claim. Keep a weak, direction-free hint from the pollutant mix and
    # proximity (e.g. benzene near the steelworks), and give "stagnant air" a strong floor.
    calm = ws < CALM_MS
    nowind = np.isnan(ws)
    for j, s in enumerate(SOURCES):
        d = distance_km(st.lat, st.lon, s.lat, s.lon)
        S[calm, j] = 0.6 * fingers[s.key][calm] * min(1.0, 2.5 / d)
    S[calm, CANDS.index(UNCLEAR)] = 0
    S[calm, CANDS.index(STAGNANT)] = 0.35
    S[nowind] = 0
    S[nowind, CANDS.index(UNCLEAR)] = 1
    S[~elev] = 0
    return S


def attribute(panel: dict[str, pd.DataFrame], roses) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (station_level, hour_level) attribution frames."""
    keys = list(panel)
    idx = panel[keys[0]].index
    station_rows = []
    combined = np.zeros((len(idx), len(CANDS)))
    n_elev = np.zeros(len(idx), int)
    tops = {}
    for k in keys:
        f = panel[k]
        S = _station_scores(f, k, roses)
        tot = S.sum(1, keepdims=True)
        P = np.divide(S, tot, out=np.zeros_like(S), where=tot > 0)
        elev = f["elevated"].to_numpy(bool)
        top = np.array(CANDS)[P.argmax(1)]
        tops[k] = np.where(elev, top, "")
        station_rows.append(pd.DataFrame({
            "time": idx, "station": k, "elevated": elev, "wd": f["wd"].values, "ws": f["ws"].values,
            "top": tops[k], "p_top": P.max(1), **{f"p_{c}": P[:, i] for i, c in enumerate(CANDS)}}))
        combined += STATION_WEIGHT.get(k, 0.3) * P * elev[:, None]
        n_elev += elev

    # triangulation penalty: a near (<4 km) station that is downwind of a source but stayed clean
    for k in keys:
        st = STATION_BY_KEY[k]
        f = panel[k]
        clean = (~f["elevated"].to_numpy(bool)) & f["PM10"].notna().to_numpy()
        ws = f["ws"].to_numpy(float)
        for j, s in enumerate(SOURCES):
            d = distance_km(st.lat, st.lon, s.lat, s.lon)
            if d > 4:
                continue
            b = bearing(st.lat, st.lon, s.lat, s.lon)
            ang = np.exp(-0.5 * (angdiff(f["wd"].to_numpy(float), b) / (18 + 25 / np.clip(ws, 0.5, None))) ** 2)
            pen = np.where(clean & (ws >= 1.5) & (n_elev > 0), 1 - 0.5 * STATION_WEIGHT.get(k, 0.3) * ang, 1)
            combined[:, j] *= pen

    tot = combined.sum(1, keepdims=True)
    P = np.divide(combined, tot, out=np.zeros_like(combined), where=tot > 0)
    top_i = P.argmax(1)
    top = np.where(n_elev > 0, np.array(CANDS)[top_i], "")
    srt = np.sort(P, 1)
    p1, p2 = srt[:, -1], srt[:, -2]
    # R2: if two industrial sources are nearly tied, report the zone instead of forcing a name
    ind_idx = [CANDS.index(s.key) for s in SOURCES]
    second_i = np.argsort(P, 1)[:, -2]
    tie = np.isin(top_i, ind_idx) & np.isin(second_i, ind_idx) & ((p1 - p2) < 0.1) & ((p1 + p2) > 0.6)
    label = np.where(tie, "oeste", top)
    agree = np.zeros(len(idx), int)
    for k in keys:
        agree += (tops[k] == top) & (top != "")
    conf = np.where(n_elev == 0, "",
                    np.where((p1 >= 0.6) & (agree >= 2), "alta", np.where(p1 >= 0.45, "media", "baja")))
    conf = np.where(np.isin(top, [UNCLEAR, STAGNANT]) & (n_elev > 0), "baja", conf)
    # Calm hours: any source named comes from the pollutant mix and proximity only, never from the wind.
    n_calm = np.zeros(len(idx), int)
    for k in keys:
        f = panel[k]
        n_calm += (f["elevated"].to_numpy(bool) & (f["ws"].to_numpy(float) < CALM_MS))
    calm = (n_elev > 0) & (n_calm * 2 >= n_elev)
    conf = np.where(calm, "baja", conf)
    # Saharan dust: when the regional model shows a dust intrusion, don't blame a local site for PM10
    dust = np.zeros(len(idx), bool)
    if "dust" in panel[keys[0]].columns:
        dust = (panel[keys[0]]["dust"].to_numpy(float) >= DUST_UGM3) & (n_elev > 0)
    label = np.where(dust, "polvo", label)
    conf = np.where(dust, "media", conf)
    # mechanism: which pollutant drives the rise, and under what conditions
    drive = {p: np.zeros(len(idx)) for p in TRACKED}
    for k in keys:
        f = panel[k]
        for p in TRACKED:
            drive[p] += np.where(f[f"elev_{p}"].to_numpy(bool), np.log(np.clip(f[f"ratio_{p}"].to_numpy(float), 1, None)), 0)
    lw = panel["lauredal"]["ws"].to_numpy(float) if "lauredal" in panel else panel[keys[0]]["ws"].to_numpy(float)
    hl_ = idx.tz_convert(TZ).hour.to_numpy()
    night_ = (hl_ >= 20) | (hl_ < 8)
    lead = np.array(TRACKED)[np.argmax(np.vstack([drive[p] for p in TRACKED]), axis=0)]
    mech = np.where(n_elev == 0, "",
            np.where(dust, "polvo",
            np.where((lead == "NO2"), "trafico",
            np.where((lead == "SO2") & ~night_ & (lw >= 1.5), "chimenea",
            np.where(np.isin(lead, ["BEN", "PM10"]) & (night_ | (lw < 1.5)), "ras_suelo",
            np.where(np.isin(lead, ["PM10"]) & (lw >= 4) & (label == "musel"), "viento_polvo", "mixto"))))))
    hour = pd.DataFrame({"time": idx, "n_elevated": n_elev, "top": top, "label": label, "p_top": p1,
                         "mech": mech, "lead": np.where(n_elev > 0, lead, ""),
                         "calm": calm, "dust": dust,
                         "agree": agree, "confidence": conf,
                         **{f"p_{c}": P[:, i] for i, c in enumerate(CANDS)}})
    return pd.concat(station_rows, ignore_index=True), hour
