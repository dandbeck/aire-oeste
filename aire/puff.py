"""Lagrangian puff model: the plume as a chain of puffs, each carried by the wind that blew when and where it was.

The hourly Gaussian model (aire/plume.py) points every plume straight downwind of the current hour's wind. A real
plume carries its history: smoke released 40 minutes ago is wherever the wind of 40 minutes ago took it. Here
each emitter releases a puff every DT seconds; each puff is advected with the wind interpolated in time (between
hourly values) and in height (between the 10 m mast and 100 m model wind), rises by the Briggs formula, spreads
with the Briggs dispersion curves for its travel distance, and is capped or mixed under the mixing-layer top.
The puffs' centres at a given moment form the curved plume centreline (a streakline).

Limits: one wind for the whole area (no valley or sea-breeze structure), hourly wind interpolated linearly,
no terrain steering. The curvature comes from changes of wind in time and with height.
"""
from __future__ import annotations

import numpy as np

from . import plume

DT = 30.0            # s between puffs
STEP = 30.0          # s integration step
MAX_AGE = 120 * 60   # s
MAX_DIST = 7000.0    # m along the path
MIN_DRIFT = 0.4      # m/s: in calm air puffs still spread as if they had moved this fast


class Wind:
    """Hourly wind at 10 m and 100 m, as 'towards' vectors, interpolated in time and height."""

    def __init__(self, t_sec, wd10, ws10, wd100, ws100, blh):
        self.t = np.asarray(t_sec, float)
        to10, to100 = np.radians((np.asarray(wd10) + 180) % 360), np.radians((np.asarray(wd100) + 180) % 360)
        self.u10, self.v10 = ws10 * np.sin(to10), ws10 * np.cos(to10)
        self.u100, self.v100 = ws100 * np.sin(to100), ws100 * np.cos(to100)
        self.blh = np.asarray([np.nan if b is None else b for b in blh], float)

    def at(self, t, z):
        t = np.clip(t, self.t[0], self.t[-1])
        u10, v10 = np.interp(t, self.t, self.u10), np.interp(t, self.t, self.v10)
        u1, v1 = np.interp(t, self.t, self.u100), np.interp(t, self.t, self.v100)
        f = np.clip(np.log(np.maximum(z, 10) / 10) / np.log(10), 0, 1.15)   # log-height blend, mild extrapolation above 100 m
        return u10 + f * (u1 - u10), v10 + f * (v1 - v10)

    def classes(self, cls_hourly):
        """Function t -> stability class of the nearest hour."""
        c = np.asarray(cls_hourly)
        return lambda t: c[np.abs(self.t[None, :] - np.atleast_1d(t)[:, None]).argmin(axis=1)]

    def mix(self, t):
        ok = ~np.isnan(self.blh)
        if not ok.any():
            return None
        return float(np.interp(t, self.t[ok], self.blh[ok]))


def streak(e: plume.Emitter, W: Wind, T: float, cls: str, x0: float, y0: float, max_age=MAX_AGE, dt=DT,
           meander=0.0):
    """Puff centres and sizes at time T (seconds), ordered from the source outwards.

    meander: extra lateral spread per metre travelled (radians), for wind-direction wobble faster than the
    hourly wind data can show. 0 for a single moment; about σθ for an hourly average.
    """
    ages = np.arange(0, max_age + 1, dt)
    t0 = T - ages
    n = len(ages)
    x, y, s = np.full(n, x0), np.full(n, y0), np.zeros(n)
    blh = W.mix(T)
    # each puff keeps the stability class and the release-height wind of the moment it left the stack
    ur = np.maximum(np.hypot(*W.at(t0, np.full(n, max(e.h, 10)))), 1.0)
    cl = cls(t0) if callable(cls) else np.full(n, cls)
    for tau in np.arange(T - max_age, T, STEP):
        m = t0 <= tau
        if not m.any():
            continue
        z = e.h + plume.plume_rise(e.F, ur[m], np.maximum(s[m], 1), cl[m])
        u, v = W.at(np.full(m.sum(), tau), z)
        x[m] += u * STEP
        y[m] += v * STEP
        s[m] += np.hypot(u, v) * STEP
    xe = np.maximum(np.maximum(s, MIN_DRIFT * ages), 1)
    sy, sz = plume._sigmas(xe, cl)
    sy = np.sqrt(sy ** 2 + e.sigma0 ** 2 + (xe * meander) ** 2)
    sz = np.sqrt(sz ** 2 + (e.sigma0 / 2) ** 2)
    H = e.h + plume.plume_rise(e.F, ur, np.maximum(s, 1), cl)
    trapped = bool(blh is not None and e.h > 0 and H[-1] > blh)
    if blh is not None and not trapped:
        # under the lid: the plume stops rising, then mixes through the layer and flattens into a slab
        H = np.minimum(H, 0.95 * blh)
        mixed = np.clip((sz - 0.3 * blh) / (0.4 * blh), 0, 1)
        H = H * (1 - mixed) + 0.5 * blh * mixed
        sz = np.minimum(sz, 0.5 * blh)
    keep = s <= MAX_DIST
    keep[0] = True
    return {"x": x[keep], "y": y[keep], "H": H[keep], "sy": sy[keep], "sz": sz[keep], "s": s[keep],
            "age": ages[keep], "trapped": trapped}


def resample(st, n=16):
    """A few points along the streak for drawing: dense near the source, sparse far away."""
    s = st["s"]
    if s[-1] < 1:
        idx = np.array([0, len(s) - 1])
    else:
        targets = s[-1] * (np.linspace(0, 1, n) ** 1.6)
        idx = np.unique(np.searchsorted(s, targets).clip(0, len(s) - 1))
    # make path monotone in age, drop points that do not advance (calm pooling)
    return np.column_stack([st["x"][idx], st["y"][idx], st["H"][idx], st["sy"][idx], st["sz"][idx]])


def ground(st, X, Y, elev=None, rate=1.0, min_sy=120.0):
    """Ground-level concentration (relative) on grid X, Y from the puffs of one streak."""
    if st["trapped"]:
        return np.zeros_like(X)
    out = np.zeros(X.size)
    xs, ys = X.ravel(), Y.ravel()
    ez = None if elev is None else np.clip(elev.ravel(), 0, None) * 0.5
    for xi, yi, Hi, syi, szi in zip(st["x"], st["y"], st["H"], st["sy"], st["sz"]):
        sy = max(syi, min_sy)
        r2 = (xs - xi) ** 2 + (ys - yi) ** 2
        near = r2 < (4 * sy) ** 2
        if not near.any():
            continue
        h = Hi if ez is None else np.clip(Hi - ez[near], 0, None)
        out[near] += (rate * DT / (2 * np.pi * sy ** 2 * np.sqrt(2 * np.pi) * szi)
                      * np.exp(-0.5 * r2[near] / sy ** 2) * 2 * np.exp(-0.5 * (h / szi) ** 2))
    return out.reshape(X.shape)


def at_points(st, px, py):
    """Ground-level concentration at a few receptor points (for testing against stations)."""
    if st["trapped"]:
        return np.zeros(len(px))
    px, py = np.asarray(px, float)[:, None], np.asarray(py, float)[:, None]
    sy = np.maximum(st["sy"], 30)[None, :]
    sz = st["sz"][None, :]
    r2 = (px - st["x"][None, :]) ** 2 + (py - st["y"][None, :]) ** 2
    c = DT / (2 * np.pi * sy ** 2 * np.sqrt(2 * np.pi) * sz) * np.exp(-0.5 * r2 / sy ** 2) * 2 * np.exp(
        -0.5 * (st["H"][None, :] / sz) ** 2)
    return c.sum(axis=1)
