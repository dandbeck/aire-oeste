"""Load Gijón air-quality CSVs (the Ayuntamiento's open-data format) into one tidy frame.

Output: DataFrame with columns
    time (UTC, tz-aware), station (key), PM10, PM25, SO2, NO2, NO, CO, O3, BEN, dd, vv
one row per station-hour. Pollutants the station doesn't measure are NaN.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from .config import STATION_BY_ID, STATIONS

COLMAP = {
    "Estación": "station_id", "Estacion": "station_id", "Título": "title", "Titulo": "title",
    "Fecha Solar (UTC)": "time", "Fecha": "time", "fecha": "time", "Periodo": "Periodo",
    "dd": "dd", "DD": "dd", "vv": "vv", "VV": "vv",
}
KEEP = ["PM10", "PM25", "SO2", "NO2", "NO", "CO", "O3", "BEN", "TOL", "MXIL", "dd", "vv"]
SENTINELS = [-9999, -9999.0]
# Offset of the feed clock from UTC (hours). Set from a lag check against model temperature.
PERIOD_TZ_OFFSET_H = 0   # Periodo is UTC hour-ending (checked against model temperature and wind)


def _read_one(path_or_buf) -> pd.DataFrame:
    raw = path_or_buf
    if isinstance(path_or_buf, (str, Path)):
        raw = Path(path_or_buf).read_bytes()
        if str(path_or_buf).endswith(".gz"):
            import gzip
            raw = gzip.decompress(raw)
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("iso-8859-1")
    else:
        text = raw
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, na_values=["NA", "", "-9999", "-9999.0"])
    df = df.rename(columns={c: COLMAP.get(c.strip(), c.strip()) for c in df.columns})
    return df


def load(paths) -> pd.DataFrame:
    """Load one or more CSV files in the Gijón format and return the tidy frame."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        paths = sorted(list(p.glob("*.csv")) + list(p.glob("city*.csv.gz"))) if p.is_dir() else [p]
    frames = [_read_one(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)

    if "Periodo" in df.columns:
        # Feed format: Fecha (date) + Periodo (hour 1..24, hour-ending) in a fixed offset (see PERIOD_TZ_OFFSET_H)
        h = pd.to_numeric(df["Periodo"], errors="coerce")
        base = pd.to_datetime(df["time"], errors="coerce")
        df["time"] = (base + pd.to_timedelta(h - 1, unit="h") - pd.Timedelta(hours=PERIOD_TZ_OFFSET_H)).dt.tz_localize("UTC")
    else:
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["station_id"] = pd.to_numeric(df["station_id"], errors="coerce")
    df = df.dropna(subset=["time", "station_id"])
    df["station"] = df["station_id"].astype(int).map(lambda i: STATION_BY_ID[i].key if i in STATION_BY_ID else None)
    if "title" in df.columns:   # mobile unit campaigns (id 12) become their own pseudo-stations
        mob = df["station_id"].astype(int) == 12
        df.loc[mob, "station"] = "movil_" + df.loc[mob, "title"].str.lower().str.replace("estación móvil", "", regex=False) \
            .str.replace("zona", "", regex=False).str.strip().str.replace(" ", "_")
        df.loc[mob & (df["station"] == "movil_"), "station"] = "movil"
    for c in ("latitud", "longitud"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    unknown = df.loc[df["station"].isna(), "station_id"].unique()
    if len(unknown):
        print(f"[ingest] ignoring unknown station ids: {sorted(unknown)}")
    df = df.dropna(subset=["station"])

    for c in KEEP:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        df.loc[df[c].isin(SENTINELS), c] = np.nan
        if c not in ("dd",):
            df.loc[df[c] < 0, c] = np.nan
    df.loc[(df["dd"] < 0) | (df["dd"] > 360), "dd"] = np.nan

    extra = [c for c in ("latitud", "longitud", "TMP", "HR") if c in df.columns]
    for c in ("TMP", "HR"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    out = (df[["time", "station"] + KEEP + extra]
           .drop_duplicates(subset=["time", "station"], keep="last")
           .sort_values(["station", "time"])
           .reset_index(drop=True))
    return out


def wind_table(df: pd.DataFrame) -> pd.DataFrame:
    """Hourly wind per met station: columns multiindex (station, dd|vv), index time."""
    met = df.dropna(subset=["dd", "vv"], how="any")
    return met.pivot_table(index="time", columns="station", values=["dd", "vv"])


def fetch(urls, dest: Path):
    """Download CSVs (for live use on a machine with internet access)."""
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    for u in urls:
        r = requests.get(u, timeout=60)
        r.raise_for_status()
        name = u.rstrip("/").split("/")[-1].split("?")[0] or "data.csv"
        if not name.endswith(".csv"):
            name += ".csv"
        (dest / name).write_bytes(r.content)
        print(f"[fetch] {u} -> {dest / name}")


def station_list():
    return [s.key for s in STATIONS]
