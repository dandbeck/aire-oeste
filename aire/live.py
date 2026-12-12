"""Fetchers for the live pipeline (run hourly in GitHub Actions; network needed).

Store layout (committed to the repo so history accumulates):
  data/store/city.csv.gz   hourly city network rows in the Ayuntamiento feed format
  data/store/dust.csv.gz   CAMS dust (Open-Meteo air-quality API), UTC
Each run also writes data/store/forecast.json and data/store/aemet.json (not accumulated).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import requests

CITY = "https://opendata.gijon.es/descargar.php?id={id}&tipo=CSV"
LAST_WEEK_ID = 1
CURRENT_YEAR_IDS = {2026: 875}     # yearly file ids on opendata.gijon.es; add the new id each January
LAT, LON = 43.5428, -5.7012        # El Lauredal
UA = {"User-Agent": "aire-oeste (open data project)"}


def _get(url, **kw):
    import time
    timeout = kw.pop("timeout", 120)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=timeout, headers=UA, **kw)
            r.raise_for_status()
            return r
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def update_city(store: Path, seed_year: bool = False):
    store.mkdir(parents=True, exist_ok=True)
    path = store / "city.csv.gz"
    frames = []
    if path.exists():
        frames.append(pd.read_csv(path, dtype=str))
    ids = [LAST_WEEK_ID]
    if seed_year or not path.exists():
        ids = list(CURRENT_YEAR_IDS.values()) + ids
    for i in ids:
        txt = _get(CITY.format(id=i), timeout=300).content.decode("utf-8", errors="replace")
        frames.append(pd.read_csv(io.StringIO(txt), dtype=str))
    df = pd.concat(frames, ignore_index=True)
    # keep the latest version of each station-hour, but never overwrite a value with an empty row
    vals = [c for c in df.columns if c not in ("Estación", "Título", "latitud", "longitud", "Fecha", "Periodo")]
    df["_n"] = df[vals].notna().sum(axis=1)
    df = df.sort_values("_n").drop_duplicates(["Estación", "Fecha", "Periodo"], keep="last").drop(columns="_n")
    df = df[df["Fecha"] >= "2025-12-01"].copy()
    df["_p"] = pd.to_numeric(df["Periodo"], errors="coerce")
    df = df.sort_values(["Estación", "Fecha", "_p"]).drop(columns="_p")
    df.to_csv(path, index=False, compression="gzip")
    return path


def update_dust(store: Path, start="2025-12-01"):
    path = store / "dust.csv.gz"
    old = pd.read_csv(path, parse_dates=["time"]) if path.exists() else pd.DataFrame(columns=["time", "dust"])
    if len(old):
        start = (old["time"].max() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    end = (pd.Timestamp.utcnow() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    j = _get("https://air-quality-api.open-meteo.com/v1/air-quality",
             params=dict(latitude=43.54, longitude=-5.70, start_date=start, end_date=end, hourly="dust",
                         timezone="GMT")).json()
    new = pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"]), "dust": j["hourly"]["dust"]})
    df = pd.concat([old, new]).drop_duplicates("time", keep="last").sort_values("time")
    df.to_csv(path, index=False, compression="gzip")
    return path


WEATHER_VARS = ("wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m,temperature_2m,"
                "relative_humidity_2m,boundary_layer_height")


def update_weather_history(store: Path, start="2026-01-01"):
    """Archived model forecasts at El Lauredal (training data for the outlook model)."""
    path = store / "weather.csv.gz"
    old = pd.read_csv(path, parse_dates=["time"]) if path.exists() else pd.DataFrame()
    if len(old):
        start = (old["time"].max() - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    frames = [old]
    for a, b in _chunks(start, end, days=60):
        j = _get("https://historical-forecast-api.open-meteo.com/v1/forecast", timeout=300,
                 params=dict(latitude=LAT, longitude=LON, start_date=a, end_date=b, hourly=WEATHER_VARS,
                             wind_speed_unit="ms", timezone="GMT")).json()
        frames.append(pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"]),
                                    **{k: v for k, v in j["hourly"].items() if k != "time"}}))
    df = pd.concat(frames).drop_duplicates("time", keep="last").sort_values("time")
    df.to_csv(path, index=False, compression="gzip")
    return path


def _chunks(start, end, days=60):
    a = pd.Timestamp(start)
    e = pd.Timestamp(end)
    while a <= e:
        b = min(a + pd.Timedelta(days=days - 1), e)
        yield a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
        a = b + pd.Timedelta(days=1)


def update_forecast(store: Path):
    params = dict(latitude=LAT, longitude=LON, hourly=WEATHER_VARS,
                  wind_speed_unit="ms", timezone="GMT")
    try:
        j = _get("https://api.open-meteo.com/v1/forecast", params={**params, "forecast_days": 2}).json()
    except Exception:
        today = pd.Timestamp.utcnow().normalize()
        j = _get("https://historical-forecast-api.open-meteo.com/v1/forecast",
                 params={**params, "start_date": today.strftime("%Y-%m-%d"),
                         "end_date": (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}).json()
    (store / "forecast.json").write_text(json.dumps(j["hourly"]))


def update_aemet(store: Path, station="1208H"):
    """AEMET 'Gijón, Puerto' (at El Musel): last 24 h of conventional observations."""
    key = os.environ.get("AEMET_API_KEY")
    if not key:
        raise RuntimeError("skipped: no AEMET_API_KEY")
    meta = _get(f"https://opendata.aemet.es/opendata/api/observacion/convencional/datos/estacion/{station}",
                params={"api_key": key}).json()
    data = _get(meta["datos"]).json()
    keep = [{"time": d.get("fint"), "dd": d.get("dv"), "vv": d.get("vv"), "ta": d.get("ta"), "hr": d.get("hr")}
            for d in data]
    (store / "aemet.json").write_text(json.dumps(keep))
    # accumulate: AEMET only serves the last 24 h of hourly observations, so we build our own history
    path = store / "aemet_1208H.csv.gz"
    new = pd.DataFrame(keep)
    new["time"] = pd.to_datetime(new["time"], utc=True)
    if path.exists():
        old = pd.read_csv(path)
        old["time"] = pd.to_datetime(old["time"], utc=True)
        new = pd.concat([old, new])
    new.drop_duplicates("time", keep="last").sort_values("time").to_csv(path, index=False, compression="gzip")
    return keep


def update_all(store: Path, seed_year=False):
    store = Path(store)
    out = {}
    for name, fn in [("city", lambda: update_city(store, seed_year)), ("dust", lambda: update_dust(store)),
                     ("weather", lambda: update_weather_history(store)),
                     ("forecast", lambda: update_forecast(store)), ("aemet", lambda: update_aemet(store))]:
        try:
            fn()
            out[name] = "ok"
        except Exception as e:          # one failing source must not stop the site from building
            out[name] = f"failed: {e}"[:200]
    print(json.dumps(out, indent=1))
    return out
