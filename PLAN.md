# Aire Gijón Oeste — "¿De dónde viene?" — Build plan

Working name: **Aire Oeste** (aireoeste.es / a subdomain of gijonplanes.es). One-line pitch:
*Air-quality sites tell you how bad the air is. This one tells you where it is probably coming from.*

## 1. Goals

| # | Goal | How we'll know |
|---|------|----------------|
| G1 | Answer "is today a good day for the park in La Calzada / Jove / Natahoyo?" in one glance | Verdict card per barrio, updated hourly |
| G2 | For every pollution spike, name the **likely** source with a stated confidence | "Ahora" banner + hourly attribution |
| G3 | Keep a public, downloadable **log of episodes** | Episode table + CSV/JSON export |
| G4 | Show the long-term evidence per station (which wind directions bring the dirt) | Pollution roses with source bearings overlaid |
| G5 | Open, plain-language methodology so nobody can call it a smear | Method page + open code + confidence levels |

Non-goals for v1: forecasts, push alerts, user accounts, a backend server, mobile app, other cities.

## 2. Users
1. West-side residents (Jove, La Calzada, El Natahoyo, Rubín, Tremañes, Veriña) — parents deciding on the park.
2. The citizens' anti-pollution platform / neighbourhood federation — want episode evidence they can cite.
3. Dan (personal utility: the candidate plot is on the west side).
4. Journalists (local press already covers benzene and PM10 peaks).

## 3. Data

### 3.1 Air quality — Ayuntamiento de Gijón open data
- Hourly CSVs, one per year since 2000, plus a "last week, current year (provisional)" feed.
- Columns (verified from a published analysis of the files): `Estación, Título, latitud, longitud, Fecha Solar (UTC), SO2, NO, NO2, CO, PM10, O3, BEN, TOL, MXIL, PM25, dd, vv, TMP, HR, PRB, RS, LL`.
- Units µg/m³ except CO (mg/m³). Missing = `NA` or `-9999`; some negatives → treat as missing. Encoding ISO-8859-1.
- Wind (`dd` degrees, `vv` m/s) is measured at the stations flagged "M": Constitución, Montevil, El Lauredal.
- Provisional data can change after validation; PM10 is uncorrected. Must be said on the site.

### 3.2 Stations (ETRS89 coordinates from the Principado's network resolution)
| Station | Type | Lat, Lon | Wind? | Barrio it represents |
|---|---|---|---|---|
| El Lauredal | Industrial | 43.54267, -5.70925 | yes | Jove, Tremañes |
| Argentina | Traffic | 43.53886, -5.69892 | no → use El Lauredal | La Calzada, El Natahoyo |
| Santa Bárbara | Background | 43.5229, -5.68945 | no → El Lauredal | Rubín area / Pumarín |
| Constitución | Traffic | 43.52986, -5.67350 | yes | Centro-sur |
| Montevil | Background | 43.51659, -5.67065 | yes | Montevil, Nuevo Gijón |
| Hnos. Felgueroso | Traffic | ≈43.533, -5.657 (**verify**) | no → Constitución | El Llano |
| Avda. Castilla | Traffic | 43.53777, -5.64631 | no → Constitución | La Arena, El Coto |

### 3.3 Candidate sources (coordinates approximate — **verify on a map before publishing**)
| Source | Approx. location | Fingerprint |
|---|---|---|
| Steelworks, Veriña (coke ovens, blast furnaces) | 43.537, -5.742 | PM10 + **benzene** + some SO2 |
| El Musel bulk terminal (coal & ore piles) | 43.558, -5.708 | PM10 that **rises with wind speed** (wind erosion), little gas |
| Aboño zone (power station + cement) | 43.554, -5.732 | **SO2** + NO2, PM10 moderate; tall stacks |
| Traffic / local | everywhere | NO2 + CO at rush hours |

### 3.4 Later: wind forecast (Open-Meteo) for "will Jove be downwind this afternoon?" — v2.

## 4. Method

1. **Clean**: parse, drop sentinels/negatives, UTC → Europe/Madrid for display.
2. **Baseline** per station × pollutant × hour-of-day: rolling 30-day median. An hour is *elevated* when it exceeds both 1.6× baseline and an absolute floor (PM10 ≥ 35, SO2 ≥ 20, BEN ≥ 3, NO2 ≥ 60).
3. **Pollution roses (CPF)** — Conditional Probability Function, the standard source-direction method (openair / EPA): for each 10° wind sector, the share of hours from that sector where the pollutant is in the station's top 10%. Calm hours (< 1 m/s) excluded. Peaks that line up with a source bearing are the long-term evidence.
4. **Hourly attribution** for each elevated station:
   - Wind = vector mean of the last 2 h at the assigned met station.
   - Calm (< 1 m/s): label "stagnant air — local build-up", no direction claim.
   - Otherwise for each source: angular match `exp(-½(Δθ/σ)²)` where σ = 18° + 25°/speed (wider when wind is weak) + source size.
   - × fingerprint weight (how typical this pollutant is of that source; musel PM10 weight grows with wind speed).
   - × historical support (CPF at that bearing for that station).
   - **Cross-station check**: sources upwind of *another* station that is *not* elevated are penalised (triangulation).
   - Normalise into probabilities incl. "traffic/local" and "unclear".
   - Confidence: high (top ≥ 0.6 and ≥ 2 stations agree), medium (≥ 0.45), low otherwise.
5. **Episodes**: runs of elevated hours (gaps ≤ 1 h) across the west stations; record start/end, peak, pollutants, stations, dominant likely source, confidence.
6. **Park verdict** (European Air Quality Index bands): PM2.5/PM10 24-h running mean, NO2/O3/SO2 hourly; the worst pollutant sets the band. Good/Fair → "yes"; Moderate → "OK, sensitive people take care"; Poor or worse → "better another time/place". Benzene shown separately (not in EAQI).

## 5. Architecture

```
gijon-aire/
  aire/
    config.py       stations, sources, thresholds, EAQI bands, barrios
    geo.py          bearing, distance, angle difference
    ingest.py       real Gijón CSV loader (+ fetcher for live use)
    synth.py        simulated 2-year dataset with known truth (sandbox only)
    analysis.py     baselines, elevated flags, CPF roses
    attribution.py  hourly source attribution + confidence
    episodes.py     episode detection
    aqi.py          EAQI + park verdicts
    site.py         builds the static site (Jinja → one HTML + JSON/CSV exports)
    validate.py     "one-evening test": do spikes cluster by wind direction?
    cli.py          python -m aire build | validate | synth
  templates/index.html.j2
  tests/
  .github/workflows/update.yml   hourly rebuild → GitHub Pages (free hosting)
```
- No server: Python runs hourly in GitHub Actions, writes `dist/`, Pages serves it. Zero cost.
- One HTML page with tabs (Ahora · Episodios · Estaciones · Método), ES default with EN toggle, charts pre-rendered as inline SVG (fast on phones, no chart library).

## 6. Pages
- **Ahora**: headline sentence ("PM10 elevated at El Lauredal and Argentina. Wind from WSW 4 m/s. Most likely: steelworks, Veriña — medium confidence"), barrio verdict cards, map (SVG: stations, sources, wind arrow, upwind cones), last-48-h sparkline for west stations.
- **Episodios**: last 90 days table, counts by likely source, CSV/JSON download.
- **Estaciones**: CPF rose per station for PM10 / SO2 / benzene with source bearings marked.
- **Método**: plain language, limits, wording policy ("likely source", never "culprit"), data licence & links.

## 7. Milestones
| M | What | Where |
|---|---|---|
| M1 | Data layer + simulated data in the real CSV format | sandbox (today) |
| M2 | Analysis + attribution + episodes, unit-tested; accuracy measured on simulated truth | sandbox (today) |
| M3 | Static site, previewable | sandbox (today) |
| M4 | **Real-data validation**: run `python -m aire validate` on 2 years of real data | Dan's machine, or allow datos.gijon.es in Claude settings |
| M5 | Verify coordinates, tune thresholds, deploy to GitHub Pages with hourly Action | Dan |
| M6 | Show it to the citizens' platform; collect feedback | Dan |

---

## 8. Plan review (critique → changes)

**R1. The core hypothesis is untested, and the sandbox can't test it.** datos.gijon.es is blocked from this
workspace. Everything built here runs on *simulated* data shaped exactly like the real CSVs. A method that
recovers a source I planted proves the code works, not that Gijón's real spikes cluster by wind.
→ Change: build `python -m aire validate` as a first-class command that runs the "one-evening test" on real
files and prints a yes/no with evidence. M4 is the go/no-go gate before any public launch.

**R2. From the city-centre stations the sources are nearly in a line.** Bearings computed from the coordinates:

| From | Steelworks | Aboño | Musel bulk |
|---|---|---|---|
| El Lauredal | 257° | 303° | 3° |
| Argentina | 267° | 302° | 341° |
| Constitución | 278° | 299° | 318° |
| Castilla | 269° | 285° | 294° |

El Lauredal sees the three sources ~50° apart — it is the key station. From Constitución or Castilla they sit
inside a 40° wedge, well within the error of hourly wind data. Power station and cement plant are on the
same bearing from *every* station.
→ Changes: (a) merge power station + cement into one "Aboño zone"; (b) attribution leans on El Lauredal and
Argentina, centre stations only add support; (c) when sources can't be separated, say
"zona industrial oeste" rather than forcing a name; (d) fingerprints (benzene, SO2, PM-rises-with-wind) do
the separating where bearings can't.

**R3. Wind at one mast ≠ wind at the plume.** Sea breeze, valley flow, tall stacks lofting above the mast.
→ σ widens at low speed; calm hours make no direction claim; tall-stack source (Aboño) gets low weight at
low wind speeds at nearby stations.

**R4. Political exposure.** Pointing at the city's largest employer invites pushback.
→ Neutral facility-zone labels ("Siderurgia (Veriña)", "Terminal de graneles (El Musel)"), always "probable",
always a confidence level, open code, a method page, and a "not an official measurement" note.

**R5. Scope creep risk (Dan has 10–15 h/week).** → v1 is a static site, no server, no accounts,
no alerts. Forecast-based "will Jove be downwind this afternoon?" is the best v2 feature; park it.

**R6. Language.** Audience is Spanish-speaking, Dan's constraint is doing *business* in Spanish, not
publishing. → Spanish-first UI generated from templates, English toggle; community outreach is the part
that will need care (written, async).

**R7. Coordinates I supplied for sources and Felgueroso are approximate.** → Flagged in config with
`verify=True`; the site shows a banner in dev builds until they're confirmed.

**R8. Data quality.** Provisional data, uncorrected PM10, gaps. → Show data timestamp and a "provisional"
tag; skip hours with missing wind rather than guessing.

**Verdict:** plan holds, with R1 and R2 as the two changes that matter most. Proceed to build M1–M3.

---

## 9. Real-data findings (12 Dec 2026, 2026 data, 6 active stations)

- **GO.** High-pollution hours cluster by wind direction. SO2 at Avda. Argentina is 3.5× more likely to be
  in its top 10% when the wind blows from ~220°; El Lauredal SO2 peaks at ~210°.
- **The signal points SW, into the Veriña valley (steelworks), not N/NW (El Musel, Aboño).** A grid search
  over all stations puts the main SO2/PM10 source on the eastern side of the steelworks site
  (~43.524, -5.715 to -5.720). Sinter (SO2) and coke ovens (benzene) are the plausible emitters; Aboño unit 2
  runs on gas since July 2025 and Sinter B stopped on 31 Dec 2025, so the 2026 picture differs from older studies.
- **Most benzene and many PM10 episodes are night-time, near-calm (≤1.5 m/s) southerly flows** — air draining
  from the valley towards the coast. In those hours no direction is claimed; the source name comes from the
  pollutant mix and proximity, at low confidence.
- El Lauredal's mast almost never records easterly wind (sheltering?). Hermanos Felgueroso has been offline
  since 2021; Montevil PM10 barely reports in 2026. Yearly files for 2024 and 2025 were not found on the portal.
- El Musel and Aboño are rarely the best explanation in 2026 data. The bulk-terminal and Aboño coordinates
  are still approximate.

## 9b. Model layers added (12 Dec 2026, afternoon)

- **Learned support tables**: P(top-10% hour) by wind sector × speed class × night/day per station and pollutant,
  shrunk to 1 for thin cells; replaces hand-tuned support in attribution.
- **Fingerprints (how it arrives)**: El Lauredal benzene/PM10/PM2.5 come from the SSW (~210°) in *light* wind and
  at night (×2–3) → ground-level emission draining from the Veriña valley. Argentina SO2 from SSW ×4.1, by day and
  with wind → chimney plume. Castilla/Constitución PM10 from NNW (330°) by day with wind → El Musel dust.
  Montevil SO2 from WNW (300°) ×3.4 → Aboño direction. El Lauredal SO2 from SSE by day is unexplained.
- **Mechanism label per hour/episode**: chimenea / ras_suelo / viento_polvo / tráfico / polvo africano / mixto.
  2026: 1,718 of 2,003 steelworks-episode hours are ground-level (night, light wind).
- **Outlook model**: gradient boosting on archived forecast weather (wind 10/100 m, mixing height, T, RH, hour).
  Backtest trained Jan–Aug, tested Sep–Dec: AUC 0.77, Brier skill 0.21; in the top-20% flagged hours, 65% were
  elevated vs 33% overall. (A simple wind lookup table with model wind scored AUC 0.60.)
- **2026 vs 2021–23**: PM10 −33% Argentina, −31% Constitución, −21% Castilla; SO2 −28/−41% in the centre but
  **+21% at Argentina**, where SO2 comes from the SSW. The west-side SO2 source has not improved.
- Not done, on purpose: a Gaussian plume model. Without stack heights and hourly emission rates (PRTR is annual)
  it would add false precision.

## 10. Next
1. Find the 2024–2025 yearly files (or ask the Ayuntamiento) to test the plant changes before/after.
2. Pollutant-ratio roses (SO2/PM10, BEN/PM10) and a factor split (NMF) to separate sinter from coke ovens.
3. AEMET's port station (1208H) only serves 24 h of hourly data, so the hourly job now accumulates it in
   `data/store/aemet_1208H.csv.gz`. After a few months, use it to test the El Musel direction with a mast that sees it.
4. Ask the Principado / ArcelorMittal for their industrial-network data.


## 11. Chimney heights (searched 12 Dec 2026)

| Site | Chimney | Height | Status | Source quality |
|---|---|---|---|---|
| Aboño 1 (coal) | main stack | more than 175 m | closure includes demolishing it | La Nueva España (press) |
| Aboño 2 (gas since Jul 2025) | main stack | 225 m ("tallest structure in Asturias") | operating | blog, not official — verify |
| ArcelorMittal, Sinter B secondary | old stack | 33 m → replaced by 60 m (approved 2022–23) | Sinter B stopped 31 Dec 2025 | BOPA via press, IIDMA |
| ArcelorMittal, Sinter A (primary, secondary, cooler) | — | not found publicly | operating | likely in the AAI annexes |
| ArcelorMittal, coke-oven batteries | — | not found publicly | operating | likely in the AAI annexes |
| ArcelorMittal, planned steelworks-gas power plant | stack | 80 m (2018 project) | status unknown | ecologist objections to the EIA |
| Tudela Veguín cement, Aboño | kiln stack | not found | operating; plant ≈ 43.5604, -5.7226 | Climate TRACE (approx. location) |

What it means for the model: Aboño's 175–225 m stacks release above the night-time mixing layer, so their
plume reaches the ground mainly by day when the mixing layer deepens (consistent with Montevil's daytime SO2
from the WNW). The steelworks' known stacks are low (60 m or less), so its emissions stay in the shallow night
layer and drain towards Jove and La Calzada. Sinter A and coke-oven stack heights are the missing piece:
ask the Principado for the AAI "focos" table (height, diameter, gas temperature, flow per stack).

## 12. Gaussian plume model (12 Dec 2026)

`aire/plume.py`: Briggs rural dispersion, Pasquill classes from wind speed and day/night, Briggs plume rise,
hourly meander, mixing-height cut-off (model boundary-layer height), mast wind near the ground and model 100 m
wind for tall stacks. Emission strengths fitted by non-negative least squares on Jan–Aug, scored on Sep–Dec.
Known heights: Aboño 1 >175 m, Aboño 2 225 m. Assumed: sinter 60 m, cement kiln 70 m, fugitive 15 m, port 5 m.

Results (test months, within-station R²):
- SO2 at Argentina 0.07 (1 h) / 0.12 (6 h); benzene at El Lauredal 0.09 / 0.15; PM10 at El Lauredal 0.08 / 0.13.
  Elsewhere ≈ 0. Modest, as expected without hourly emission data.
- **Aboño's tall stacks: no signal.** Their plumes correlate with no station's SO2 (r ≈ 0), with or without the
  mixing-height cut-off. NNLS gives them zero strength. Physically: released at 175–225 m plus rise, they reach
  the ground far beyond the city and well diluted.
- The fit prefers a **low-level steelworks emission**. Letting the location float: SO2 fits best south of the
  plant (~43.50–43.51, -5.72); benzene and PM10 fit best ~0.5–1 km south of El Lauredal. Both surfaces are flat
  (small R² differences), so these locations are weakly identified: one-mast wind + few stations.
- A pooled R² across stations looks higher (~0.1–0.2) but mostly reflects differences between station means;
  the site reports within-station R² only.

What would make it a real dispersion model: AAI stack table (heights, flows, temperatures), hourly or daily
emission reports, and more wind masts (AEMET port history is now accumulating).

## 13. 3D plume view (12 Dec 2026)

New tab "Penacho 3D" (three.js r128, loaded only when the tab opens). Terrain: 200 m grid of 90 m DEM
elevations from Open-Meteo (`data/reference/dem_gijon_oeste.json`), wireframe, relief ×2. Hour slider from 6 h
measured to 24 h forecast, with play. For each emitter: wireframe plume (1σ cross-sections along the centreline,
plume rise, mixing-layer cap), animated particles, and a ground-level footprint coloured on the terrain from
the calibrated plume strengths. The mixing-layer top is drawn as a grid; plumes above it are grey.
Camera presets at street level from La Calzada (Avda. Argentina), Jove (El Lauredal) and the centre
(Constitución), looking at the steelworks, so the view can be compared with what you see outside.
`aire/plume3d.py` builds the geometry; stability now uses solar elevation (Pasquill-Turner).

## 14. Map, buildings and corrected source positions (13 Dec 2026)

OpenStreetMap extract (`python -m aire osm`, run by the `osm` workflow): 27,032 features, 16,944 buildings.
`aire/basemap.py` renders, once, a light Google-Maps-style texture (`basemap.jpg`, 4096 px, ~3 m/px): land,
landuse, parks, beaches, rivers, buildings, rail, roads with casings, and the three plants outlined. The sea
comes from the OSM coastline (land on the left of each way), not from the terrain model: the 90 m DEM puts
low-lying parts of the city (Natahoyo, Calzada, the port) at sea level, which made the old view paint them blue.
It also writes `buildings.bin` (15,830 footprints ≥ 25 m², heights from `height`/`building:levels`, else by
type) and `maplabels.json` (OSM neighbourhoods, beaches, stations, museums, marinas, viewpoints).
The 3D view drapes the texture on the relief (now ×1.5), extrudes the buildings, and hides labels that overlap
or are far away.

OSM confirms and corrects the emission points:
- Aboño main stack 225 m at 43.5536, -5.7218 (height tag); second stack (Aboño 1) at 43.5523, -5.7229.
- Steelworks: two 130 m stacks at 43.5261, -5.7279 and 43.5278, -5.7277 (replaces the assumed 60 m).
- EBHISA bulk terminal centroid 43.5674, -5.6907 (was placed too far west).

Refit with these positions (test months, within-station R²): SO2 Argentina 0.09 / 0.14; benzene El Lauredal
0.10 / 0.15; PM10 El Lauredal 0.09 / 0.13. NNLS still gives all weight to the low-level steelworks source and
zero to Aboño, the 130 m stacks and EBHISA. EBHISA's signal shows in the wind roses (PM10 at Castilla and
Constitución from ~330°) but not in the hourly plume fit, which suggests its dust is episodic (wind-driven,
ship unloading) rather than a steady emission the fit can pick up.

## 15. Puff model: curved plumes (13 Dec 2026)

`aire/puff.py`: each emitter releases a puff every 30 s; each puff is advected with the wind interpolated in
time (hourly values) and height (log blend of the 10 m mast and 100 m model wind), rises by Briggs, spreads by the
Briggs curves for its travel distance (and, for hourly averages, by the within-hour direction wobble σθ the
hourly data can't resolve), stops under the mixing-layer top and flattens into a slab once it fills the layer.
Puff centres at one moment form the curved plume. The 3D view draws that moment as the solid shape, the
σθ-widened version as a dashed hourly outline, and animates particles with a travelling wave whose size depends
on stability (looping by day, coning in neutral air, fanning at night). The ground footprint averages four
snapshots over the hour.

Test against stations, steelworks ground-level source only, whole of 2026, Pearson r with measured excess
(1 h | 6 h). No strengths fitted, so no train/test split; the only choice was the wobble factor (1.0 vs 0.5).

| Station, pollutant | straight hourly | puffs, frozen wind | puffs, changing wind |
|---|---|---|---|
| El Lauredal benzene | 0.29 / 0.38 | 0.31 / 0.44 | 0.32 / 0.43 |
| El Lauredal PM10 | 0.27 / 0.33 | 0.34 / 0.43 | 0.33 / 0.42 |
| Argentina SO2 | 0.28 / 0.36 | 0.29 / 0.38 | 0.33 / 0.41 |
| Argentina PM10 | 0.16 / 0.19 | 0.20 / 0.26 | 0.21 / 0.27 |
| Santa Bárbara PM10 | 0.08 / 0.09 | 0.14 / 0.21 | 0.15 / 0.20 |
| Constitución PM10 | 0.04 / 0.05 | 0.10 / 0.15 | 0.11 / 0.15 |

Most of the gain comes from the puff treatment itself (calm air: puffs pile up near the source instead of the
hourly model's 1 m/s floor). The wind's history (curvature) adds most at Argentina SO2 (0.29 → 0.33) and little
at El Lauredal. Next: use puff unit concentrations in the NNLS fit (≈ 5 min per rebuild; cache by month).

### 15b. Continuous time (13 Dec 2026, 01:30)

Hourly snapshots made the plume jump: at 3–5 m/s the air crosses the 7 km map in 25–40 minutes, so one hour
later the whole plume has been replaced. The puff model now also runs in the browser (same physics, checked
against Python to the metre), and the time slider moves in 10-minute steps. Each puff keeps the stability class
and rise of the moment it left the stack. When the wind turns, the new section of the plume heads the new way
while older puffs further downwind still follow the old track, so the plume shows hooks and bends. The ground
footprint is blended between the two neighbouring hours.
