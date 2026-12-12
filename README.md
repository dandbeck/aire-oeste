# Aire Oeste · Gijón

Air-quality sites tell you how bad the air is. This one estimates **where it's probably coming from** in
west Gijón (Jove, La Calzada, El Natahoyo, Tremañes), using the city's hourly station data, the wind,
the pollutant mix and a dust filter. Plus a "good day for the park?" verdict per barrio, a public log of
pollution episodes and an empirical next-24-hours outlook.

Live site: https://dandbeck.github.io/aire-oeste/ (rebuilt hourly by GitHub Actions).

## Data
| Source | What | Where |
|---|---|---|
| Ayuntamiento de Gijón open data | hourly SO2, NO2, PM10, PM2.5, benzene, wind at 6 active stations | `opendata.gijon.es/descargar.php?id=1` (last week), yearly files (`aire/live.py`) |
| Open-Meteo air-quality API (CAMS) | modelled Saharan dust, to avoid blaming local sites | `air-quality-api.open-meteo.com` |
| Open-Meteo forecast | next-48 h wind and boundary-layer height for the outlook | `api.open-meteo.com` |
| AEMET OpenData | "Gijón, Puerto" (1208H) station at El Musel | needs `AEMET_API_KEY` secret |

The feed's `Periodo` (1–24) is the UTC hour-ending; checked against model temperature and wind.

## Commands
```bash
pip install -r requirements.txt
python -m aire update --store data/store [--seed-year]   # fetch data into the store
python -m aire validate --data data/store                 # go/no-go: do spikes cluster by wind towards a site?
python -m aire build --data data/store --out dist         # build the site
python -m pytest -q
```

## Method (short)
Baselines per station/hour → elevated hours → wind-direction × speed probability roses (CPF/CBPF) →
hourly likely-source scoring (upwind cone × pollutant fingerprint × long-term rose × cross-station check),
with no direction claimed in calm air and no local blame on Saharan-dust hours → episodes.
See `PLAN.md` for the full plan, review and the real-data findings.

## Each January
Add the new yearly file id to `CURRENT_YEAR_IDS` in `aire/live.py` (the ids aren't predictable).
