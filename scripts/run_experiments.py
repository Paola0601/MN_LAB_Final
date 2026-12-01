"""Reproduce todas las tablas y figuras del paper: python scripts/run_experiments.py"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import plots
from src.data_loader import load_csv, parse_bcrp_json
from src.distributions import conditional_density, nu_from_kurtosis
from src.linalg import gauss_partial_pivot, residual_norm
from src.pipeline import Config, run_analysis
from src.preprocessing import add_returns, clean_series
from src.regression import fit_ar1, fit_polynomial, regression_metrics
from src.risk_metrics import ACTIVO, PASIVO, historical_risk, parametric_risk, student_cutoff_sensitivity
from src.validation import forecast_evaluation, integration_vs_reference, rolling_var_backtest

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
EXPO = 100_000.0


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plots.plt.close(fig)


def json_finite(value):
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def main():
    t0 = time.time()
    raw = load_csv(str(ROOT / "data/raw/bcrp_PN01207PM_mensual_2010_2026.csv"))
    df, rep = clean_series(raw)
    data = add_returns(df)
    data.to_csv(ROOT / "data/processed/serie_procesada.csv", index=False)
    r = data["rend_log"].dropna().to_numpy()
    x = data["variacion"].dropna().to_numpy()
    s0 = float(data["tipo_cambio"].iloc[-1])
    v0 = EXPO * s0
    S = {"datos": rep, "s0": s0, "v0": v0}

    v1 = pd.read_csv(ROOT / "data/raw/verificacion_fuente2_2010_2025.csv", parse_dates=["fecha"])
    v2 = pd.read_csv(ROOT / "data/raw/verificacion_PN01206PM_venta_2014_2024.csv", parse_dates=["fecha"])
    m1 = df.merge(v1, on="fecha", suffixes=("", "_v"))
    m2 = df.merge(v2, on="fecha", suffixes=("", "_v"))
    S["verificacion"] = {
        "fuente2_n": len(m1), "fuente2_max_dif_rel_%": float(100 * np.max(np.abs(m1.tipo_cambio_v / m1.tipo_cambio - 1))),
        "venta_n": len(m2), "venta_max_dif_rel_%": float(100 * np.max(np.abs(m2.tipo_cambio_v / m2.tipo_cambio - 1))),
    }
    oficial = parse_bcrp_json(json.loads(
        (ROOT / "data/raw/bcrp_PN01207PM_oficial.json").read_text(encoding="utf-8")
    ))
    cotejo = df.merge(oficial, on="fecha", how="outer", validate="one_to_one",
                     suffixes=("_csv", "_bcrp"), indicator=True)
    cotejo["diferencia_abs"] = (cotejo.tipo_cambio_csv - cotejo.tipo_cambio_bcrp).abs()
    cotejo.to_csv(RES / "cotejo_bcrp.csv", index=False)
    S["verificacion"]["oficial_n"] = int((cotejo["_merge"] == "both").sum())
    S["verificacion"]["oficial_diff_abs_max"] = float(cotejo.diferencia_abs.max())

    desc = {"N": len(r), "media": r.mean(), "desv": r.std(ddof=1), "min": r.min(), "max": r.max(),
            "asimetria": float(stats.skew(r, bias=False)), "curtosis_exceso": float(stats.kurtosis(r, bias=False)),
            "jarque_bera_p": float(stats.jarque_bera(r).pvalue), "x_abs_max": float(np.abs(x).max()),
            "nu_t": nu_from_kurtosis(r), "tc_min": float(df.tipo_cambio.min()), "tc_max": float(df.tipo_cambio.max()),
            "fecha_tc_max": str(df.loc[df.tipo_cambio.idxmax(), "fecha"].date()),
            "fecha_tc_min": str(df.loc[df.tipo_cambio.idxmin(), "fecha"].date())}
    S["descriptivos"] = desc

    base = run_analysis(df, Config(exposicion_usd=EXPO))
    base["taylor"].to_csv(RES / "tabla_taylor.csv", index=False)
    base["taylor_perdidas"].to_csv(RES / "tabla_taylor_perdidas.csv", index=False)
    S["taylor"] = base["taylor"].to_dict("records")
    S["taylor_perdidas"] = base["taylor_perdidas"].to_dict("records")

    t = np.arange(len(df), dtype=float)
    k = int(round(0.8 * len(df)))
    S["split"] = {"k": k, "fecha_corte": str(df.fecha.iloc[k].date()), "n_prueba": len(df) - k}
    reg_rows = []
    for g in (1, 2, 3):
        mdl = fit_polynomial(t[:k], df.tipo_cambio.to_numpy()[:k], g)
        pr = mdl.predict(t)
        ref = np.polyval(np.polyfit(t[:k], df.tipo_cambio.to_numpy()[:k], g), t)
        Xraw = np.vander(t[:k], g + 1, increasing=True)
        z = (t[:k] - t[:k].mean()) / t[:k].std()
        Xz = np.vander(z, g + 1, increasing=True)
        A = Xz.T @ Xz
        b = Xz.T @ df.tipo_cambio.to_numpy()[:k]
        sol = gauss_partial_pivot(A, b)
        mi = regression_metrics(df.tipo_cambio[:k], pr[:k])
        mo = regression_metrics(df.tipo_cambio[k:], pr[k:])
        reg_rows.append({"grado": g, "MAE_train": mi["MAE"], "RMSE_train": mi["RMSE"], "R2_train": mi["R2"],
                         "MAE_test": mo["MAE"], "RMSE_test": mo["RMSE"], "R2_test": mo["R2"],
                         "dif_max_numpy": float(np.max(np.abs(pr - ref))),
                         "cond_sin_escalar": float(np.linalg.cond(Xraw.T @ Xraw)), "cond_escalado": float(np.linalg.cond(A)),
                         "residuo_sistema": residual_norm(A, sol, b)})
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(RES / "tabla_regresion_tendencia.csv", index=False)
    S["regresion_tendencia"] = reg.to_dict("records")
    fe, det = forecast_evaluation(df.fecha, df.tipo_cambio)
    fe.to_csv(RES / "tabla_pronostico.csv", index=False)
    S["pronostico"] = fe.to_dict("records")
    ar = fit_ar1(r)
    S["ar1"] = {"a": ar["a"], "phi": ar["phi"], "sigma": ar["sigma"], "mu_cond": ar["a"] + ar["phi"] * r[-1],
                "r_ultimo": float(r[-1]), "drift_anual_%": base["drift_anual_%"]}
    lin = fit_polynomial(t[:k], df.tipo_cambio.to_numpy()[:k], 1)
    save(plots.fig_serie(df.fecha, df.tipo_cambio, lin.predict(t), k), "fig_serie")
    save(plots.fig_pronostico(det["fechas_prueba"], det["real"], det["predicciones"]), "fig_pronostico")

    conv = integration_vs_reference(r.mean(), r.std(ddof=1))
    conv.to_csv(RES / "tabla_convergencia.csv", index=False)
    S["convergencia"] = conv.to_dict("records")
    save(plots.fig_convergencia(conv), "fig_convergencia")
    save(plots.fig_taylor_errores(base["taylor"]), "fig_taylor")
    save(plots.fig_taylor_funcion(x, 3), "fig_taylor_funcion")

    rk_rows = []
    for pos in (PASIVO, ACTIVO):
        for dist in ("Normal", "t-Student", "KDE"):
            d = conditional_density(dist, r)
            for c in (0.95, 0.99):
                o = parametric_risk(d, c, v0, pos, 400, "Simpson 1/3", 3)
                rk_rows.append({"posicion": pos, "modelo": dist, "confianza": c, "VaR": o["VaR"], "CVaR": o["CVaR"],
                                "P_perdida": o["prob_perdida"], "r_critico": o["r_critico"]})
        for c in (0.95, 0.99):
            h = historical_risk(r, c, v0, pos)
            rk_rows.append({"posicion": pos, "modelo": "Histórico", "confianza": c, "VaR": h["VaR"], "CVaR": h["CVaR"],
                            "P_perdida": h["prob_perdida"], "r_critico": np.nan})
    rk = pd.DataFrame(rk_rows)
    rk.to_csv(RES / "tabla_riesgo.csv", index=False)
    S["riesgo"] = rk.to_dict("records")
    dN, dT, dK = (conditional_density(n, r) for n in ("Normal", "t-Student", "KDE"))
    S["densidades"] = {"normal": dN.params, "t": dT.params, "kde": dK.params}
    cortes = pd.DataFrame(student_cutoff_sensitivity(dT, 0.95, v0, PASIVO))
    cortes.to_csv(RES / "tabla_sensibilidad_corte_student.csv", index=False)
    S["sensibilidad_corte_student"] = {
        "posicion": PASIVO, "confianza": 0.95, "v0": v0, "tabla": cortes.to_dict("records")
    }
    oT = parametric_risk(dT, 0.95, v0, PASIVO)
    save(plots.fig_distribucion(r, [dT, dN, dK], oT["r_critico"], "derecha"), "fig_distribucion")

    nu = dT.params["nu"]
    ref_t = stats.t(nu, dT.params["mu"], dT.params["sigma"] * np.sqrt((nu - 2) / nu))
    ref_q = ref_t.ppf(ref_t.cdf(dT.lo) + .95 * (ref_t.cdf(dT.hi) - ref_t.cdf(dT.lo)))
    tay_rows = []
    for n_int in (20, 50, 100, 200, 400, 800):
        for m in ("Trapecio", "Simpson 1/3"):
            o = parametric_risk(dT, 0.95, v0, PASIVO, n_int, m, None)
            tay_rows.append({"n": n_int, "metodo": m, "r_critico": o["r_critico"], "error_cuantil": abs(o["r_critico"] - ref_q), "VaR": o["VaR"], "CVaR": o["CVaR"]})
    tq = pd.DataFrame(tay_rows)
    tq.to_csv(RES / "tabla_cuantil_t.csv", index=False)
    S["cuantil_t"] = {"referencia_scipy": float(ref_q), "tabla": tq.to_dict("records")}
    ord_rows = []
    exact = parametric_risk(dT, 0.99, v0, PASIVO, 400, "Simpson 1/3", None)
    for o_ in (1, 2, 3, 4):
        o = parametric_risk(dT, 0.99, v0, PASIVO, 400, "Simpson 1/3", o_)
        ord_rows.append({"orden": o_, "VaR": o["VaR"], "CVaR": o["CVaR"], "err_VaR": abs(o["VaR"] - exact["VaR"]), "err_CVaR": abs(o["CVaR"] - exact["CVaR"])})
    S["taylor_en_var"] = {"exacto": {"VaR": exact["VaR"], "CVaR": exact["CVaR"]}, "tabla": ord_rows}
    pd.DataFrame(ord_rows).to_csv(RES / "tabla_taylor_en_var.csv", index=False)

    bt_all = {}
    for c in (0.95, 0.99):
        bt, resu = rolling_var_backtest(
            r, c, v0, PASIVO, 60,
            valores_previos=EXPO * df.tipo_cambio.iloc[:-1].to_numpy(), taylor_order=3,
        )
        resu.to_csv(RES / f"tabla_backtesting_{int(c * 100)}.csv", index=False)
        bt_all[c] = resu.to_dict("records")
        if c == 0.95:
            fechas = data["fecha"].iloc[1:].reset_index(drop=True).iloc[bt["t"]].to_numpy()
            save(plots.fig_backtest(fechas, bt, ["t-Student", "KDE", "Histórico"]), "fig_backtest")
            S["backtest_periodo"] = [str(pd.Timestamp(fechas[0]).date()), str(pd.Timestamp(fechas[-1]).date())]
    S["backtesting"] = {str(k_): v for k_, v in bt_all.items()}

    esc = []
    for f in (1.0, 1.5, 2.0, 3.0):
        o = parametric_risk(conditional_density("t-Student", r, f), 0.95, v0, PASIVO)
        esc.append({"factor": f, "VaR": o["VaR"], "CVaR": o["CVaR"], "P_perdida": o["prob_perdida"]})
    S["estres"] = esc
    pd.DataFrame(esc).to_csv(RES / "tabla_estres.csv", index=False)
    t1 = time.time()
    run_analysis(df, Config(exposicion_usd=EXPO))
    S["tiempo_pipeline_s"] = time.time() - t1
    S["tiempo_total_s"] = time.time() - t0
    report = json.dumps(json_finite(S), indent=2, ensure_ascii=False, default=float, allow_nan=False)
    (RES / "resumen.json").write_text(report + "\n", encoding="utf-8")
    print(report[:6000])


if __name__ == "__main__":
    main()
