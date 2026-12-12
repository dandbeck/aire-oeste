"""Command line.

  python -m aire synth   [--out data/sim]                  make simulated data (sandbox/demo)
  python -m aire build   --data DIR [--out dist] [--at "2026-11-16 13:00"] [--simulated]
  python -m aire validate --data DIR [--truth]             the one-evening test on real data
  python -m aire fetch   --out DIR URL [URL...]            download CSVs (needs internet)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _pipeline(data_dir):
    from . import analysis, attribution, episodes, ingest
    from .config import ANALYSIS_SINCE
    df = ingest.load(data_dir)
    df = df[df["time"] >= pd.Timestamp(ANALYSIS_SINCE, tz="UTC")]
    dust = None
    dpath = Path(data_dir) / "dust.csv.gz"
    if dpath.exists():
        d = pd.read_csv(dpath, parse_dates=["time"])
        dust = d.set_index(pd.to_datetime(d["time"], utc=True))["dust"]
    panel, roses = analysis.prepare(df, dust)
    st, hr = attribution.attribute(panel, roses)
    ep = episodes.detect(panel, hr)
    return panel, roses, st, hr, ep


def _validation(panel, roses, st, data_dir, with_truth):
    from . import backtest, fingerprints, validate
    v = {"clustering": validate.wind_clustering_test(panel, roses),
         "fingerprints": fingerprints.table(panel)}
    wp = Path(data_dir) / "weather.csv.gz"
    try:
        if wp.exists() and "lauredal" in panel:
            v["backtest"] = backtest.run_model(panel, wp)
    except Exception as e:
        print("[validate] backtest failed:", e)
    try:
        if wp.exists() and "lauredal" in panel:
            from . import plume
            w = pd.read_csv(wp)
            w.index = pd.DatetimeIndex(pd.to_datetime(w.pop("time"))).tz_localize("UTC")
            v["plume"] = {p: plume.fit(panel, w, p)[0] for p in ("SO2", "BEN", "PM10")}
            v["plume_emitters"] = [{"key": e.key, "name": e.name, "h": e.h, "known": e.known_height}
                                   for e in plume.EMITTERS]
    except Exception as e:
        print("[validate] plume failed:", e)
    ref = Path(__file__).resolve().parent.parent / "data" / "reference" / "trend.json"
    if ref.exists():
        import json as _json
        v["trend"] = _json.loads(ref.read_text())
    if with_truth:
        from . import synth
        r = validate.score_against_truth(st, synth.load_truth(data_dir))
        r.pop("confusion")
        v["truth"] = r
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aire")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--out", default="data/sim")
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--out", default="dist")
    b.add_argument("--at", default=None)
    b.add_argument("--simulated", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("--data", required=True)
    v.add_argument("--truth", action="store_true", help="score against truth file (simulated data only)")
    u = sub.add_parser("update")
    u.add_argument("--store", default="data/store")
    u.add_argument("--seed-year", action="store_true")
    o = sub.add_parser("osm")
    o.add_argument("--out", default="data/reference/osm_gijon.json.gz")
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("urls", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd == "synth":
        from . import synth
        print(synth.generate(Path(a.out)))
    elif a.cmd == "update":
        from . import live
        live.update_all(Path(a.store), seed_year=a.seed_year)
    elif a.cmd == "osm":
        from . import osm
        osm.fetch(Path(a.out))
    elif a.cmd == "fetch":
        from . import ingest
        ingest.fetch(a.urls, Path(a.out))
    elif a.cmd == "build":
        from . import site
        panel, roses, st, hr, ep = _pipeline(a.data)
        val = _validation(panel, roses, st, a.data, a.simulated)
        payload = site.build_payload(panel, roses, st, hr, ep, at=a.at, simulated=a.simulated, validation=val,
                                     store=Path(a.data))
        print(site.write(payload, ep, Path(a.out)))
    elif a.cmd == "validate":
        panel, roses, st, hr, ep = _pipeline(a.data)
        val = _validation(panel, roses, st, a.data, a.truth)
        print("\nDo high-pollution hours cluster by wind direction, towards a known source?\n")
        print(pd.DataFrame(val["clustering"]).to_string(index=False))
        hits = sum(r["points_at_source"] for r in val["clustering"])
        print(f"\n{hits}/{len(val['clustering'])} station-pollutant roses have a clear peak pointing at a source.")
        print("GO: the method has signal in this data." if hits >= 2 else
              "NO-GO: little directional signal. Check wind data, thresholds, or the idea itself.")
        if "truth" in val:
            print("\nAgainst simulated truth:\n" + json.dumps(val["truth"], indent=1))
        print(f"\nEpisodes detected: {len(ep)}")


if __name__ == "__main__":
    main()
