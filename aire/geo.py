import math

import numpy as np

R_KM = 6371.0


def bearing(lat1, lon1, lat2, lon2):
    """Initial bearing in degrees from point 1 to point 2 (0 = north, clockwise)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_KM * math.asin(math.sqrt(a))


def angdiff(a, b):
    """Smallest absolute difference between two angles in degrees (vectorised)."""
    d = np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)
    return d


def vector_mean_wind(dd, vv):
    """Vector-average wind direction (deg, 'from') and scalar mean speed."""
    dd, vv = np.asarray(dd, float), np.asarray(vv, float)
    m = ~(np.isnan(dd) | np.isnan(vv))
    if not m.any():
        return np.nan, np.nan
    r = np.radians(dd[m])
    u, v = (vv[m] * np.sin(r)).mean(), (vv[m] * np.cos(r)).mean()
    return (math.degrees(math.atan2(u, v)) + 360) % 360, float(vv[m].mean())


COMPASS_ES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]
COMPASS_EN = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(deg, lang="es"):
    if deg is None or (isinstance(deg, float) and math.isnan(deg)):
        return "—"
    i = int((deg % 360) / 22.5 + 0.5) % 16
    return (COMPASS_ES if lang == "es" else COMPASS_EN)[i]
