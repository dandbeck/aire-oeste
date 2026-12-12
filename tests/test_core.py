import numpy as np
import pandas as pd
import pytest

from aire import aqi, analysis, attribution, geo, ingest, synth, validate


def test_bearing_and_angles():
    assert geo.bearing(43.5, -5.7, 43.6, -5.7) == pytest.approx(0, abs=0.5)
    assert geo.bearing(43.5, -5.7, 43.5, -5.6) == pytest.approx(90, abs=0.5)
    assert geo.angdiff(350, 10) == pytest.approx(20)
    assert geo.compass(270, "es") == "O" and geo.compass(225, "en") == "SW"
    d, s = geo.vector_mean_wind([350, 10], [2, 2])
    assert min(d, 360 - d) < 1 and s == 2


def test_ingest_real_format(tmp_path):
    txt = ("Estación,Título,latitud,longitud,Fecha Solar (UTC),SO2,NO,NO2,CO,PM10,O3,BEN,TOL,MXIL,PM25,dd,vv,TMP,HR,PRB,RS,LL\n"
           "18,Estación El Lauredal,43.54,-5.71,2026-01-01T00:00:00,NA,5,20,NA,-9999,40,\"1,5\",NA,NA,8,250,3.2,NA,NA,NA,NA,NA\n"
           "2,Estación Avenida Argentina,43.53,-5.69,2026-01-01T00:00:00,-3,5,30,0.3,41,40,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA\n"
           "77,Desconocida,0,0,2026-01-01T00:00:00,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1\n")
    p = tmp_path / "x.csv"
    p.write_bytes(txt.encode("iso-8859-1"))
    df = ingest.load(p)
    assert set(df.station) == {"lauredal", "argentina"}
    lau = df[df.station == "lauredal"].iloc[0]
    assert np.isnan(lau.PM10) and lau.BEN == 1.5 and lau.dd == 250
    arg = df[df.station == "argentina"].iloc[0]
    assert np.isnan(arg.SO2) and arg.PM10 == 41
    assert str(df.time.dt.tz) == "UTC"


def test_aqi_bands():
    assert aqi.band("PM10", 15) == 0
    assert aqi.band("PM10", 45) == 2
    assert aqi.band("PM10", 500) == 5
    assert aqi.band("NO2", float("nan")) is None


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    synth.generate(d, hours=150 * 24, seed=3)
    df = ingest.load(d)
    panel, roses = analysis.prepare(df)
    st, hr = attribution.attribute(panel, roses)
    return d, panel, roses, st, hr


def test_attribution_recovers_planted_sources(sim):
    d, panel, roses, st, hr = sim
    r = validate.score_against_truth(st, synth.load_truth(d))
    assert r["elevated_station_hours"] > 200
    assert r["accuracy_named_windy"] > 0.7


def test_probabilities_are_normalised(sim):
    _, _, _, _, hr = sim
    cols = [c for c in hr.columns if c.startswith("p_") and c != "p_top"]
    s = hr.loc[hr.n_elevated > 0, cols].sum(axis=1)
    assert np.allclose(s, 1, atol=1e-6)


def test_calm_hours_make_no_direction_claim(sim):
    _, panel, _, st, _ = sim
    calm = st[st.elevated & (st.ws < 1.0)]
    assert len(calm) > 0
    assert (calm.p_estancamiento > 0).all()


def test_ingest_feed_format_fecha_periodo(tmp_path):
    txt = ('"Estación","Título","latitud","longitud","Fecha","Periodo","SO2","NO","NO2","CO","PM10","O3","dd","vv","TMP","HR","PRB","RS","LL","BEN","TOL","MXIL","PM25"\n'
           '"18","Estación El Lauredal","43.542791","-5.701243","2026-12-12",1,3,1,9,,22,30,210,1.2,11,90,1020,0,0,0.9,,,8\n'
           '"18","Estación El Lauredal","43.542791","-5.701243","2026-12-12",24,,,,,,,,,,,,,,,,,\n')
    p = tmp_path / "w.csv"
    p.write_text(txt, encoding="utf-8")
    df = ingest.load(p)
    assert list(df.station.unique()) == ["lauredal"]
    assert df.time.iloc[0] == pd.Timestamp("2026-12-12 00:00", tz="UTC")   # Periodo 1 = 00:00-01:00 UTC
    assert df.PM10.iloc[0] == 22 and df.dd.iloc[0] == 210


def test_fingerprints_and_lift_tables(sim):
    from aire import fingerprints
    _, panel, roses, _, _ = sim
    rows = fingerprints.table(panel)
    assert rows and all(r["kind"] in ("chimenea", "ras_suelo", "mixto", "difuso") for r in rows)
    assert "_lift" in roses and any(isinstance(k, tuple) for k in roses["_lift"])


def test_weather_features_shape():
    from aire.outlook import FEATURES, weather_features
    idx = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    w = pd.DataFrame({"wind_speed_10m": 2.0, "wind_direction_10m": 210.0, "wind_speed_100m": 5.0,
                      "wind_direction_100m": 220.0, "temperature_2m": 10.0, "relative_humidity_2m": 80.0,
                      "boundary_layer_height": 300.0}, index=idx)
    X = weather_features(w)
    assert list(X.columns) == FEATURES and X.notna().all().all()


def test_plume_downwind_only():
    import numpy as np
    from aire import plume
    e = plume.Emitter("t", "siderurgia", "t", 43.5300, -5.7012, 20, 0, 50)    # ~1.4 km south of El Lauredal
    n = 4
    wd = np.array([180.0, 0.0, 180.0, 90.0])     # from S (station downwind), from N, from S, from E
    ws = np.array([3.0, 3.0, 3.0, 3.0])
    c = plume.unit_concentration(e, "lauredal", wd, ws, ws * 2, np.full(n, 1000.0), np.array([12] * n), np.array([6] * n))
    assert c[0] > 0 and c[1] == 0 and c[3] < c[0]
    c2 = plume.unit_concentration(e, "lauredal", wd, ws, ws * 2, np.full(n, 10.0), np.array([12] * n), np.array([6] * n))
    assert c2[0] == 0          # released above a 10 m mixing layer: no ground-level signal
