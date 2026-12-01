"""Validación: soluciones de referencia, backtesting de VaR (Kupiec) y pronóstico fuera de muestra."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .distributions import conditional_density, normal_density
from .regression import fit_ar1, fit_polynomial, regression_metrics
from .risk_metrics import ACTIVO, PASIVO, historical_risk, numeric_cdf, parametric_risk, value_change


def normal_cdf_exact(x: float, mu: float, sigma: float) -> float:
    """CDF normal cerrada Φ((x-μ)/σ) vía erf: solución de referencia para validar la integración."""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))


def normal_tail_reference(mu: float, sigma: float, r_star: float, value_pen: float, posicion: str, confianza: float) -> float:
    """CVaR exacto bajo normalidad para L = ±V0 (e^r - 1), usando E[e^R; cola] en forma cerrada."""
    a = 1 - confianza
    m = math.exp(mu + sigma ** 2 / 2)
    if posicion == PASIVO:
        e_exp = m * (1 - normal_cdf_exact(r_star, mu + sigma ** 2, sigma))
        prob = 1 - normal_cdf_exact(r_star, mu, sigma)
        return value_pen * (e_exp - prob) / a
    e_exp = m * normal_cdf_exact(r_star, mu + sigma ** 2, sigma)
    prob = normal_cdf_exact(r_star, mu, sigma)
    return -value_pen * (e_exp - prob) / a


def integration_vs_reference(mu: float, sigma: float, ns=(4, 8, 16, 32, 64, 128, 256, 512)) -> pd.DataFrame:
    """Error de P(R < 0) por trapecio y Simpson frente a la CDF normal exacta."""
    d = normal_density(mu, sigma)
    exact = normal_cdf_exact(0.0, mu, sigma)
    rows = []
    for method in ("Trapecio", "Simpson 1/3"):
        prev = None
        for n in ns:
            v = numeric_cdf(d, 0.0, n, method)
            e = abs(v - exact)
            rows.append({"metodo": method, "n": n, "P(R<0)": v, "referencia": exact, "error_abs": e,
                         "orden_observado": math.log2(prev / e) if prev and e > 0 else np.nan})
            prev = e
    return pd.DataFrame(rows)


def kupiec_pof(excepciones: int, T: int, confianza: float) -> dict:
    """Prueba de proporción de fallas de Kupiec (1995).

    LR = -2 ln[(1-p)^{T-x} p^x] + 2 ln[(1-x/T)^{T-x} (x/T)^x] ~ χ²(1), p = 1 - c.
    p-valor para χ²(1): erfc(sqrt(LR/2)).
    """
    p = 1 - confianza
    x = excepciones
    if T <= 0:
        raise ValueError("T debe ser positivo.")
    phat = x / T

    def ll(q):
        a = (T - x) * math.log(1 - q) if q < 1 else (0.0 if x == T else -math.inf)
        b = x * math.log(q) if q > 0 else (0.0 if x == 0 else -math.inf)
        return a + b

    lr = -2 * (ll(p) - ll(phat))
    lr = max(lr, 0.0)
    pval = math.erfc(math.sqrt(lr / 2))
    return {"T": T, "excepciones": x, "esperadas": p * T, "tasa_obs_%": 100 * phat, "LR_POF": lr,
            "p_valor": pval, "resultado": "No se rechaza" if pval > 0.05 else "Se rechaza"}


def rolling_var_backtest(r, confianza: float, value_pen: float, posicion: str = PASIVO, window: int = 60,
                         modelos=("Normal", "t-Student", "KDE", "Histórico"), n: int = 400,
                         method: str = "Simpson 1/3", *,
                         valores_previos=None, taylor_order: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtesting con ventana móvil: estima el VaR con los `window` rendimientos previos
    y lo compara con la pérdida exacta del periodo siguiente. valores_previos[t]
    es el valor en soles conocido al origen del rendimiento r[t]. Si se omite,
    value_pen se utiliza como escala fija para toda la prueba.
    """
    r = np.asarray(r, dtype=float)
    values = np.full(len(r), value_pen) if valores_previos is None else np.asarray(valores_previos, dtype=float)
    if values.shape != r.shape or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Se requiere un valor positivo y finito por rendimiento.")
    if len(r) <= window + 5:
        raise ValueError("Serie insuficiente para la ventana de backtesting elegida.")
    sign = 1.0 if posicion == PASIVO else -1.0
    rows = []
    for t in range(window, len(r)):
        hist = r[t - window:t]
        value_t = values[t]
        loss = sign * float(value_change(r[t], value_t))
        row = {"t": t, "perdida_real": loss}
        for m in modelos:
            if m == "Histórico":
                row[m] = historical_risk(hist, confianza, value_t, posicion)["VaR"]
            else:
                row[m] = parametric_risk(
                    conditional_density(m, hist), confianza, value_t, posicion, n, method, taylor_order
                )["VaR"]
        rows.append(row)
    bt = pd.DataFrame(rows)
    resumen = []
    for m in modelos:
        exc = int((bt["perdida_real"] > bt[m]).sum())
        k = kupiec_pof(exc, len(bt), confianza)
        k["modelo"] = m
        k["VaR_medio"] = float(bt[m].mean())
        resumen.append(k)
    cols = ["modelo", "T", "excepciones", "esperadas", "tasa_obs_%", "LR_POF", "p_valor", "resultado", "VaR_medio"]
    return bt, pd.DataFrame(resumen)[cols]


def forecast_evaluation(fechas, precios, frac_train: float = 0.8) -> tuple[pd.DataFrame, dict]:
    """Compara tendencias polinómicas (grado 1 y 2), AR(1) a un paso y paseo aleatorio en prueba.

    Las tendencias se ajustan solo con entrenamiento y se extrapolan; AR(1) y el paseo aleatorio
    pronostican un paso adelante usando la información disponible hasta t-1.
    """
    precios = np.asarray(precios, dtype=float)
    t = np.arange(len(precios), dtype=float)
    k = int(round(len(precios) * frac_train))
    tr, te = slice(0, k), slice(k, None)
    preds = {}
    for g in (1, 2):
        mdl = fit_polynomial(t[tr], precios[tr], g)
        preds[f"Tendencia grado {g}"] = mdl.predict(t[te])
    r = np.diff(np.log(precios))
    ar = fit_ar1(r[: k - 1])
    prev_r = r[k - 2: len(r) - 1]
    preds["AR(1) a un paso"] = precios[k - 1:-1] * np.exp(ar["a"] + ar["phi"] * prev_r)
    preds["Paseo aleatorio"] = precios[k - 1:-1]
    rows = []
    for name, p in preds.items():
        m = regression_metrics(precios[te], p)
        m["modelo"] = name
        rows.append(m)
    out = pd.DataFrame(rows)[["modelo", "MAE", "RMSE", "MAPE_%", "R2"]]
    detalle = {"fechas_prueba": np.asarray(fechas)[te], "real": precios[te], "predicciones": preds, "k": k, "ar1": ar}
    return out, detalle
