"""Static configuration: stations, candidate sources, thresholds, AQI bands, barrios.

Coordinates marked verify=True are approximate and must be checked on a map before publishing.
"""
from dataclasses import dataclass, field

TZ = "Europe/Madrid"


@dataclass(frozen=True)
class Station:
    id: int
    key: str
    name: str
    lat: float
    lon: float
    kind: str            # traffic | industrial | background
    met_station: str     # key of the station whose wind we use
    west: bool           # part of the west-side group used for episodes
    verify: bool = False


STATIONS = [
    # ids and coordinates as published in the Ayuntamiento's feed
    Station(18, "lauredal", "El Lauredal", 43.542791, -5.701243, "industrial", "lauredal", True),
    Station(2, "argentina", "Avda. Argentina", 43.538869, -5.698930, "traffic", "lauredal", True),
    Station(11, "santabarbara", "Santa Bárbara", 43.520957, -5.690707, "background", "lauredal", True),
    Station(1, "constitucion", "Avda. Constitución", 43.529806, -5.673428, "traffic", "constitucion", False),
    Station(10, "montevil", "Montevil", 43.517315, -5.672499, "background", "montevil", False),
    Station(3, "felgueroso", "Hnos. Felgueroso", 43.535061, -5.658123, "traffic", "constitucion", False),
    Station(4, "castilla", "Avda. Castilla", 43.537940, -5.645951, "traffic", "constitucion", False),
]
STATION_BY_KEY = {s.key: s for s in STATIONS}
STATION_BY_ID = {s.id: s for s in STATIONS}
MET_STATIONS = ["lauredal", "constitucion", "montevil"]

# How much each station's vote counts in attribution (R2 in the plan review: the west stations
# see the sources at well-separated bearings; the centre stations do not).
STATION_WEIGHT = {"lauredal": 1.0, "argentina": 0.9, "santabarbara": 0.6, "constitucion": 0.35,
                  "montevil": 0.3, "felgueroso": 0.25, "castilla": 0.2}


@dataclass(frozen=True)
class Source:
    key: str
    name_es: str
    name_en: str
    lat: float
    lon: float
    half_width_deg: float          # angular size seen from ~2-3 km (area sources are wide)
    fingerprint: dict = field(default_factory=dict)   # pollutant -> typicality 0..1
    tall_stack: bool = False
    wind_erosion: bool = False     # PM emissions grow with wind speed (open piles)
    stacks_m: tuple = ()           # known chimney heights (m), with sources in PLAN.md section 11
    verify: bool = True


SOURCES = [
    # Steelworks: the plant fills the Veriña valley (published plant point 43.525092,-5.731926). The point used
    # here sits on the plant's eastern side, where the 2026 station data triangulate the SO2/PM10 source.
    Source("siderurgia", "Siderurgia (valle de Veriña)", "Steelworks (Veriña valley)", 43.5245, -5.7200, 16,
           {"PM10": 0.8, "PM25": 0.7, "BEN": 1.0, "SO2": 1.0, "NO2": 0.3}, verify=False,
           stacks_m=(130, 130)),   # two 130 m chimneys mapped in OpenStreetMap inside the Acería de Veriña site
    # EBHISA bulk terminal, centroid of its OpenStreetMap outline (NE side of El Musel)
    Source("musel", "Terminal de graneles (EBHISA, El Musel)", "Bulk terminal (EBHISA, El Musel)", 43.5674, -5.6907, 10,
           {"PM10": 0.85, "PM25": 0.35, "BEN": 0.05, "SO2": 0.05, "NO2": 0.1}, wind_erosion=True),
    # Aboño: unit 2 runs on gas and steelworks gases since July 2025; unit 1 (coal) runs limited hours.
    # Aboño power station (OSM outline centroid) and the cement plant next to it
    Source("abono", "Zona de Aboño (térmica y cementera)", "Aboño zone (power & cement)", 43.5530, -5.7225, 8,
           {"PM10": 0.45, "PM25": 0.4, "BEN": 0.05, "SO2": 0.6, "NO2": 0.6}, tall_stack=True,
           stacks_m=(175, 225)),   # Aboño 1 (coal) >175 m (press); main stack 225 m (press + OpenStreetMap height tag)
]
SOURCE_BY_KEY = {s.key: s for s in SOURCES}

# Non-directional explanations
TRAFFIC = "trafico"
STAGNANT = "estancamiento"
UNCLEAR = "incierto"
LABELS = {
    TRAFFIC: ("Tráfico / fuentes locales", "Traffic / local sources"),
    STAGNANT: ("Aire estancado (acumulación local)", "Stagnant air (local build-up)"),
    UNCLEAR: ("Origen incierto", "Unclear origin"),
    "oeste": ("Zona industrial oeste", "Western industrial zone"),
    "polvo": ("Polvo sahariano (intrusión africana)", "Saharan dust (African intrusion)"),
}
for s in SOURCES:
    LABELS[s.key] = (s.name_es, s.name_en)

POLLUTANTS = ["PM10", "PM25", "SO2", "NO2", "BEN", "O3", "CO"]
TRACKED = ["PM10", "SO2", "BEN", "NO2"]          # pollutants used for attribution/episodes
POLL_LABEL = {"PM10": "PM10", "PM25": "PM2,5", "SO2": "SO₂", "NO2": "NO₂", "BEN": "Benceno",
              "O3": "O₃", "CO": "CO"}

# Elevated-hour rule: conc >= RATIO * baseline AND conc >= FLOOR
ELEVATED_RATIO = 1.6
ELEVATED_FLOOR = {"PM10": 35.0, "SO2": 20.0, "BEN": 3.0, "NO2": 60.0}
CALM_MS = 1.0
DUST_UGM3 = 20.0      # CAMS modelled dust at ground level above which PM10 rises are treated as Saharan dust
ANALYSIS_SINCE = "2026-01-01"   # after Sínter B stopped (31 Dec 2025) and Aboño 2 moved to gas (Jul 2025)

# European Air Quality Index bands (EEA). Upper bounds per band, µg/m³.
# Bands: good, fair, moderate, poor, very poor, extremely poor. VERIFY against current EEA table.
EAQI_BANDS = {
    "PM25": [10, 20, 25, 50, 75],
    "PM10": [20, 40, 50, 100, 150],
    "NO2": [40, 90, 120, 230, 340],
    "O3": [50, 100, 130, 240, 380],
    "SO2": [100, 200, 350, 500, 750],
}
EAQI_NAMES = [("Buena", "Good"), ("Razonable", "Fair"), ("Regular", "Moderate"),
              ("Mala", "Poor"), ("Muy mala", "Very poor"), ("Extremadamente mala", "Extremely poor")]

# Barrios -> stations that represent them (first = primary)
BARRIOS = [
    ("Jove / Tremañes", ["lauredal"]),
    ("La Calzada / El Natahoyo", ["argentina", "lauredal"]),
    ("Pumarín / Santa Bárbara", ["santabarbara"]),
    ("Centro", ["constitucion"]),
    ("Montevil / Nuevo Gijón", ["montevil"]),
    ("La Arena / El Coto", ["castilla"]),
]
