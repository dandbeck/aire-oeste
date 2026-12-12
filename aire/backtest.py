"""Backtest the 24-hour outlook: learn the risk table on the earlier months, score it on the later ones.

Two versions are scored on the test months:
  perfect: the table looked up with the wind the mast actually measured (upper bound)
  model:   the table looked up with the archived model forecast wind (what the site really uses)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import outlook as ol
from .config import TZ


def _auc(y, p):
    y = np.asarray(y, bool)
    p = np.asarray(p, float)
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _target(panel):
    lau = panel["lauredal"]
    y = np.zeros(len(lau), bool)
    for k in ("lauredal", "argentina", "santabarbara"):
        if k in panel:
            y |= panel[k]["elevated"].to_numpy(bool)
    return pd.Series(y, index=lau.index)


def run(panel, model_wind_json: Path | None, split: str = "2026-09-01"):
    split = pd.Timestamp(split, tz="UTC")
    train = {k: f[f.index < split] for k, f in panel.items()}
    test_idx = panel["lauredal"].index[panel["lauredal"].index >= split]
    table, base = ol.risk_table(train)
    y = _target(panel).reindex(test_idx)
    lau = panel["lauredal"].reindex(test_idx)
    hl = test_idx.tz_convert(TZ).hour.to_numpy()

    def score(wd, ws, name):
        ok = ~(np.isnan(wd) | np.isnan(ws))
        sec, wcl, night = ol._cls(np.nan_to_num(wd), np.nan_to_num(ws), hl)
        p = np.array([table.get((int(a), int(b), int(c)), base) for a, b, c in zip(sec, wcl, night)])
        yy, pp = y.to_numpy(bool)[ok], p[ok]
        brier = float(np.mean((pp - yy) ** 2))
        brier_clim = float(np.mean((base - yy) ** 2))
        hi = pp >= 1.55 * base
        return {"name": name, "hours": int(ok.sum()), "base_rate_train": round(base, 3),
                "event_rate_test": round(float(yy.mean()), 3), "auc": round(_auc(yy, pp), 3),
                "brier_skill": round(1 - brier / brier_clim, 3),
                "hit_rate_high": round(float(yy[hi].mean()), 3) if hi.any() else None,
                "share_flagged_high": round(float(hi.mean()), 3),
                "lift_high": round(float(yy[hi].mean() / yy.mean()), 2) if hi.any() and yy.mean() > 0 else None}

    res = [score(lau["wd"].to_numpy(float), lau["ws"].to_numpy(float), "perfect")]
    if model_wind_json and Path(model_wind_json).exists():
        j = json.loads(Path(model_wind_json).read_text())["hourly"]
        m = pd.DataFrame({"wd": j["wind_direction_10m"], "ws": j["wind_speed_10m"]},
                         index=pd.to_datetime(j["time"]).tz_localize("UTC")).reindex(test_idx)
        res.append(score(m["wd"].to_numpy(float), m["ws"].to_numpy(float) * ol.MODEL_TO_MAST, "model"))
    return res


def run_model(panel, weather_path, split="2026-09-01"):
    """Score the gradient-boosting outlook trained only on months before `split`."""
    from .outlook import _load_weather, target, train, weather_features
    split = pd.Timestamp(split, tz="UTC")
    m = train(panel, weather_path, until=split)
    if m is None:
        return None
    y = target(panel)
    X = weather_features(_load_weather(weather_path)).reindex(y.index)
    te = X.notna().all(axis=1) & (X.index >= split)
    p = m["clf"].predict_proba(X[te])[:, 1]
    yy = y[te].to_numpy()
    brier, clim = float(np.mean((p - yy) ** 2)), float(np.mean((m["base"] - yy) ** 2))
    top = p >= np.quantile(p, 0.8)
    return {"name": "gbm", "test_from": split.strftime("%Y-%m-%d"), "hours": int(te.sum()),
            "auc": round(_auc(yy, p), 3), "brier_skill": round(1 - brier / clim, 3),
            "event_rate_test": round(float(yy.mean()), 3), "hit_rate_top20": round(float(yy[top].mean()), 3)}
