import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_csv, parse_bcrp_json, parse_bcrp_period
from src.pipeline import Config, run_analysis
from src.preprocessing import add_returns, chronological_split, clean_series
from src.validation import forecast_evaluation, rolling_var_backtest

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "bcrp_PN01207PM_mensual_2010_2026.csv"


@pytest.fixture(scope="module")
def serie():
    df, _ = clean_series(load_csv(str(DATA)))
    return df


def test_parse_periodos_bcrp():
    assert parse_bcrp_period("02.Ene.20") == pd.Timestamp("2020-01-02")
    assert parse_bcrp_period("Set.2015") == pd.Timestamp("2015-09-01")
    assert parse_bcrp_period("Dic.2025") == pd.Timestamp("2025-12-01")


def test_parse_json_con_nd():
    payload = {"periods": [{"name": "02.Ene.20", "values": ["3.3135"]},
                           {"name": "03.Ene.20", "values": ["n.d."]}]}
    df = parse_bcrp_json(payload)
    assert len(df) == 2 and np.isnan(df["tipo_cambio"].iloc[1])


def test_limpieza_reporta_calidad(serie):
    raw = load_csv(str(DATA))
    raw.loc[5, "tipo_cambio"] = np.nan
    raw.loc[6, "tipo_cambio"] = -1
    raw = pd.concat([raw, raw.iloc[[10]]])
    df, rep = clean_series(raw)
    assert rep["sin_dato_nd"] == 1 and rep["no_positivos"] == 1 and rep["duplicados"] == 1
    assert len(df) == len(serie) - 2
    assert df["fecha"].is_monotonic_increasing


def test_csv_mal_formateado():
    with pytest.raises(ValueError):
        load_csv(io.StringIO("solo_una_columna\n1\n2\n"))
    with pytest.raises(ValueError):
        clean_series(pd.DataFrame({"fecha": ["2020-01-01"] * 3, "tipo_cambio": [3.3, 3.4, 3.5]}))


def test_flujo_completo_con_20_por_ciento_faltante(serie):
    rng = np.random.default_rng(42)
    raw = serie.copy()
    idx = rng.choice(np.arange(1, len(raw) - 1), size=int(0.2 * len(raw)), replace=False)
    raw.loc[idx, "tipo_cambio"] = np.nan
    df, rep = clean_series(raw)
    assert rep["sin_dato_nd"] == len(idx)
    out = run_analysis(df, Config())
    assert out["riesgo"]["CVaR"] > out["riesgo"]["VaR"] > 0
    assert out["riesgo"]["masa_total"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("dist", ["Normal", "t-Student", "KDE"])
def test_pipeline_por_distribucion(serie, dist):
    out = run_analysis(serie, Config(distribucion=dist))
    assert 0 < out["riesgo"]["prob_perdida"] < 1
    assert abs(out["riesgo"]["VaR"] - out["riesgo_exacto"]["VaR"]) < 1.0


def test_sin_fuga_temporal(serie):
    data = add_returns(serie)
    tr, te = chronological_split(data, 0.8)
    assert tr["fecha"].max() < te["fecha"].min()


def test_backtesting_y_pronostico(serie):
    r = add_returns(serie)["rend_log"].dropna().to_numpy()
    bt, res = rolling_var_backtest(r, 0.95, 300_000.0, window=60, modelos=("Normal", "Histórico"))
    assert len(bt) == len(r) - 60
    assert set(res["modelo"]) == {"Normal", "Histórico"}
    fe, det = forecast_evaluation(serie["fecha"], serie["tipo_cambio"])
    assert len(det["real"]) == len(serie) - det["k"]
    assert (fe["RMSE"] > 0).all()


def test_cotejo_directo_bcrp(serie):
    archivo = DATA.with_name("bcrp_PN01207PM_oficial.json")
    oficial = parse_bcrp_json(json.loads(archivo.read_text(encoding="utf-8")))
    pd.testing.assert_series_equal(serie["fecha"], oficial["fecha"])
    np.testing.assert_allclose(serie["tipo_cambio"], oficial["tipo_cambio"], rtol=0, atol=5e-7)


def test_limpieza_infinito_y_hueco_mensual(serie):
    raw = serie.copy()
    raw.loc[10, "tipo_cambio"] = np.inf
    _, reporte = clean_series(raw)
    assert reporte["infinitos"] == reporte["meses_sin_registro"] == 1


def test_backtest_valora_al_origen_y_respeta_el_futuro(serie):
    datos = add_returns(serie)
    r = datos["rend_log"].iloc[1:].to_numpy()
    valores = 100_000 * datos["tipo_cambio"].iloc[:-1].to_numpy()
    kwargs = dict(window=60, modelos=("Histórico",), valores_previos=valores[:80])
    bt, _ = rolling_var_backtest(r[:80], 0.95, 1.0, **kwargs)
    alterado = r[:80].copy()
    alterado[-1] += 0.03
    bt_alterado, _ = rolling_var_backtest(alterado, 0.95, 1.0, **kwargs)
    pd.testing.assert_series_equal(bt["Histórico"], bt_alterado["Histórico"])
    assert bt["perdida_real"].iloc[0] == pytest.approx(valores[60] * np.expm1(r[60]))
    assert bt["perdida_real"].iloc[-1] != bt_alterado["perdida_real"].iloc[-1]
