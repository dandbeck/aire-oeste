"""Build the static site: one HTML page with all data embedded, plus JSON/CSV exports."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from . import aqi
from .attribution import CANDS
from .config import (CALM_MS, LABELS, POLL_LABEL, SOURCES, STAGNANT, STATION_BY_KEY, STATIONS, TRACKED,
                     TRAFFIC, TZ, UNCLEAR)
from .geo import bearing, compass, distance_km

ROOT = Path(__file__).resolve().parent.parent
CONF = {"alta": ("confianza alta", "high confidence"), "media": ("confianza media", "medium confidence"),
        "baja": ("confianza baja", "low confidence")}
WHY = {
    "siderurgia": ("el viento llega desde la siderurgia y sube el benceno/PM10",
                   "the wind comes from the steelworks and benzene/PM10 are up"),
    "musel": ("viento fuerte desde el puerto levantando polvo de las pilas de graneles",
              "strong wind from the port lifting dust off the bulk piles"),
    "abono": ("el viento llega desde Aboño y sube el SO₂", "the wind comes from Aboño and SO₂ is up"),
    "oeste": ("el viento llega del oeste industrial pero no se puede separar la fuente",
              "the wind comes from the western industrial area but the source can't be separated"),
    TRAFFIC: ("sube sobre todo el NO₂, típico del tráfico", "mostly NO₂ is up, typical of traffic"),
    STAGNANT: ("casi sin viento: la contaminación se acumula sin dirección clara",
               "almost no wind: pollution builds up with no clear direction"),
    "polvo": ("el modelo europeo CAMS muestra polvo africano sobre Asturias", "the European CAMS model shows African dust over Asturias"),
    UNCLEAR: ("ninguna fuente encaja con el viento y la mezcla de contaminantes",
              "no source fits the wind and the pollutant mix"),
}


MECHS = {
    "chimenea": ("humo de chimenea: llega de día, con viento", "chimney smoke: arrives by day, carried by wind"),
    "ras_suelo": ("emisión a ras de suelo: de noche o con viento flojo", "ground-level emission: at night or in light wind"),
    "viento_polvo": ("polvo levantado por viento fuerte", "dust lifted by strong wind"),
    "trafico": ("tráfico (NO₂)", "traffic (NO₂)"),
    "polvo": ("polvo africano", "African dust"),
    "mixto": ("mezcla de causas", "mixed causes"),
    "chimenea_": ("", ""),
}


def _f(x, nd=1):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(x) else round(x, nd)


def _now_block(panel, hour_attr, at):
    h = hour_attr.set_index("time").loc[at]
    lau = panel["lauredal"].loc[at]
    wd, ws = _f(lau["wd"], 0), _f(lau["ws"])
    elevated = []
    for st in [x for x in STATIONS if x.key in panel]:
        f = panel[st.key].loc[at]
        polls = [{"p": p, "value": _f(f[p]), "ratio": _f(f[f"ratio_{p}"], 1)}
                 for p in TRACKED if bool(f.get(f"elev_{p}", False))]
        if polls:
            elevated.append({"station": st.key, "pollutants": polls})
    label = h["label"] if h["n_elevated"] > 0 else ""
    probs = sorted([(c, float(h[f"p_{c}"])) for c in CANDS if h[f"p_{c}"] > 0.04], key=lambda x: -x[1])[:4]
    if not elevated:
        es = "Sin niveles elevados en el oeste ahora mismo."
        en = "No elevated levels in the west right now."
        why = ("", "")
    else:
        names_es = " y ".join(STATION_BY_KEY[e["station"]].name for e in elevated[:3])
        polls = sorted({p["p"] for e in elevated for p in e["pollutants"]})
        pl = ", ".join(POLL_LABEL[p] for p in polls)
        lab = LABELS.get(label, ("—", "—"))
        es = f"{pl} elevado en {names_es}. Origen probable: {lab[0]} ({CONF[h['confidence']][0]})."
        en = f"{pl.replace('Benceno', 'Benzene')} elevated at {names_es}. Likely source: {lab[1]} ({CONF[h['confidence']][1]})."
        why = WHY.get(label, ("", ""))
        if bool(h.get("calm", False)) and label not in ("polvo",):
            why = ("casi sin viento, así que no hay dirección fiable; la mezcla de contaminantes (" + pl + ") y la cercanía apuntan a "
                   + LABELS.get(label, ("—", "—"))[0].lower(),
                   "almost no wind, so no reliable direction; the pollutant mix (" + pl.replace("Benceno", "benzene") + ") and proximity point to "
                   + LABELS.get(label, ("—", "—"))[1].lower())
    return {"time": at.tz_convert(TZ).isoformat(), "wd": wd, "ws": ws, "calm": bool(ws is not None and ws < CALM_MS),
            "compass_es": compass(wd, "es"), "compass_en": compass(wd, "en"),
            "elevated": elevated, "label": label, "confidence": h["confidence"] if elevated else "",
            "calm_attr": bool(h.get("calm", False)) if elevated else False,
            "mech": (h.get("mech", "") or "") if elevated else "",
            "probs": probs, "headline_es": es, "headline_en": en, "why_es": why[0], "why_en": why[1]}


def _episode_rows(ep: pd.DataFrame, since: pd.Timestamp):
    rows = []
    for _, e in ep[ep["start"] >= since].sort_values("start", ascending=False).iterrows():
        rows.append({
            "start": e["start"].isoformat(), "end": e["end"].isoformat(), "hours": int(e["hours"]),
            "stations": e["stations"], "pollutants": e["pollutants"], "peaks": e["peaks"],
            "likely": e["likely"], "p": e["p_likely"], "confidence": e["confidence"],
            "mech": e.get("mech", "") if isinstance(e.get("mech", ""), str) else "",
            "calm_share": e["calm_share"], "hint": e["hint"] if isinstance(e.get("hint"), str) else None, "wd": _f(e["wind_dir"], 0), "ws": e["wind_speed"],
            "compass_es": compass(e["wind_dir"], "es") if e["wind_dir"] is not None else "—",
            "compass_en": compass(e["wind_dir"], "en") if e["wind_dir"] is not None else "—",
        })
    return rows


def build_payload(panel, roses, station_attr, hour_attr, ep, at=None, simulated=True, validation=None, store=None):
    idx = panel["lauredal"].index
    if at is None:
        has = panel["lauredal"][["PM10", "vv"]].notna().any(axis=1)
        at = has[has].index[-1]
    at = pd.Timestamp(at)
    at = at.tz_localize(TZ).tz_convert("UTC") if at.tzinfo is None else at.tz_convert("UTC")

    stations = []
    for st in [x for x in STATIONS if x.key in panel]:
        si = aqi.station_index(panel[st.key], at)
        stations.append({"key": st.key, "name": st.name, "lat": st.lat, "lon": st.lon, "kind": st.kind,
                         "west": st.west, "band": si["band"], "driver": si["driver"],
                         "values": {p: v["value"] for p, v in si["pollutants"].items()},
                         "bearings": {s.key: round(bearing(st.lat, st.lon, s.lat, s.lon)) for s in SOURCES},
                         "dist": {s.key: round(distance_km(st.lat, st.lon, s.lat, s.lon), 1) for s in SOURCES},
                         "verify": st.verify})

    t0 = at - pd.Timedelta(hours=47)
    series = {"t": [t.tz_convert(TZ).strftime("%Y-%m-%dT%H:%M") for t in pd.date_range(t0, at, freq="h")]}
    for k in ["lauredal", "argentina", "santabarbara"]:
        f = panel[k].loc[t0:at]
        series[k] = {p: [_f(v) for v in f[p]] for p in ["PM10", "BEN", "NO2"]}
    w = panel["lauredal"].loc[t0:at]
    series["wd"] = [_f(v, 0) for v in w["wd"]]
    series["ws"] = [_f(v) for v in w["ws"]]

    rose_out = {}
    for key, r in roses.items():
        if not isinstance(key, tuple):
            continue
        k, p = key
        rose_out.setdefault(k, {})[p] = {"cpf": [_f(v, 3) for v in r["cpf"]], "thr": _f(r["thr"])}

    year_ago = at.tz_convert(TZ) - pd.Timedelta(days=365)
    ep_year = ep[ep["start"] >= year_ago]
    counts = ep_year.groupby("likely").agg(n=("hours", "size"), hours=("hours", "sum")).reset_index()
    counts = counts.sort_values("hours", ascending=False).to_dict("records")

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "simulated": simulated,
        "at": at.tz_convert(TZ).isoformat(),
        "stations": stations,
        "sources": [{"key": s.key, "es": s.name_es, "en": s.name_en, "lat": s.lat, "lon": s.lon,
                     "verify": s.verify} for s in SOURCES],
        "labels": {k: {"es": v[0], "en": v[1]} for k, v in LABELS.items()},
        "mechs": {k: {"es": v[0], "en": v[1]} for k, v in MECHS.items()},
        "now": _now_block(panel, hour_attr, at),
        "barrios": aqi.barrio_verdicts(panel, at),
        "series": series,
        "episodes": _episode_rows(ep, at.tz_convert(TZ) - pd.Timedelta(days=90)),
        "episode_counts": counts,
        "episodes_year": int(len(ep_year)),
        "roses": rose_out,
        "validation": validation or {},
        "coverage": {"from": idx[0].tz_convert(TZ).isoformat(), "to": at.tz_convert(TZ).isoformat(),
                     "stations": sorted(panel.keys()),
                     "hours": int(sum(f[["PM10", "SO2", "NO2"]].notna().any(axis=1).sum() for f in panel.values()))},
    }
    if store is not None:
        from .outlook import outlook, outlook_model
        try:
            payload["outlook"] = outlook_model(panel, Path(store), at) or outlook(panel, Path(store) / "forecast.json", at)
        except Exception as e:      # outlook is optional
            print("[site] outlook failed:", e)
        try:
            from . import plume3d
            dem = Path(__file__).resolve().parent.parent / "data" / "reference" / "dem_gijon_oeste.json"
            payload["plume3d"] = plume3d.build(panel, Path(store), at, dem, (validation or {}).get("plume"))
        except Exception as e:      # the 3D view is optional
            print("[site] plume3d failed:", e)
        ap = Path(store) / "aemet.json"
        if ap.exists():
            try:
                rows = [r for r in json.loads(ap.read_text()) if r.get("dd") is not None]
                if rows:
                    payload["aemet"] = rows[-1]
            except Exception:
                pass
    return payload


def write(payload, ep: pd.DataFrame, out: Path):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=False)
    blob = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = env.get_template("index.html.j2").render(data=blob, simulated=payload["simulated"])
    (out / "index.html").write_text(html, encoding="utf-8")
    import shutil
    for fn in ("basemap.jpg", "buildings.bin"):
        src = ROOT / "data" / "reference" / fn
        if src.exists():
            shutil.copyfile(src, out / "data" / fn)
    (out / "data" / "now.json").write_text(json.dumps(payload["now"], ensure_ascii=False, default=str, indent=1))
    (out / "data" / "episodes.json").write_text(json.dumps(payload["episodes"], ensure_ascii=False, default=str))
    e = ep.copy()
    e["stations"] = e["stations"].map(";".join)
    e["pollutants"] = e["pollutants"].map(";".join)
    e["peaks"] = e["peaks"].map(lambda d: ";".join(f"{p}={v['value']}@{v['station']}" for p, v in d.items()))
    e.to_csv(out / "data" / "episodios.csv", index=False)
    return out / "index.html"
