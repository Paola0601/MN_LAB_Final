"""Pipeline integrado: Taylor → Regresión → Integración → Métricas de riesgo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .distributions import conditional_density
from .preprocessing import add_returns, chronological_split
from .regression import fit_ar1, fit_polynomial
from .risk_metrics import PASIVO, historical_risk, parametric_risk, volatility
from .taylor import loss_mapping_error, taylor_error_table


@dataclass
class Config:
    exposicion_usd: float = 100_000.0
    confianza: float = 0.95
    posicion: str = PASIVO
    distribucion: str = "t-Student"
    metodo: str = "Simpson 1/3"
    n: int = 400
    orden_taylor: int = 3
    frac_train: float = 0.8
    shock_vol: float = 1.0
    periodos_anio: int = 12


def run_analysis(df: pd.DataFrame, cfg: Config) -> dict:
    """Ejecuta el flujo completo sobre una serie limpia (fecha, tipo_cambio).

    1) Taylor: aproxima ln(1+x) sobre las variaciones reales y mapea r → ΔV con e^r - 1.
    2) Regresión: tendencia del log-precio y AR(1) de los rendimientos → (μ̂, σ̂).
    3) Integración: P(pérdida), VaR (bisección sobre CDF integrada) y CVaR (integral de cola).
    """
    data = add_returns(df)
    x = data["variacion"].dropna().to_numpy()
    r = data["rend_log"].dropna().to_numpy()
    s0 = float(data["tipo_cambio"].iloc[-1])
    v0 = cfg.exposicion_usd * s0

    taylor_tab = taylor_error_table(x)
    mapping_tab = loss_mapping_error(r, v0)

    train, _ = chronological_split(data, cfg.frac_train)
    t_train = np.arange(len(train), dtype=float)
    trend = fit_polynomial(t_train, np.log(train["tipo_cambio"].to_numpy()), 1)
    drift = float(trend.coef[1] / trend.escala)
    ar = fit_ar1(r)

    dens = conditional_density(cfg.distribucion, r, cfg.shock_vol)
    risk = parametric_risk(dens, cfg.confianza, v0, cfg.posicion, cfg.n, cfg.metodo, cfg.orden_taylor)
    risk_exact = parametric_risk(dens, cfg.confianza, v0, cfg.posicion, cfg.n, cfg.metodo, None)
    hist = historical_risk(r, cfg.confianza, v0, cfg.posicion)
    vol = volatility(r, cfg.periodos_anio)

    return {
        "data": data,
        "s0": s0,
        "v0": v0,
        "taylor": taylor_tab,
        "taylor_perdidas": mapping_tab,
        "tendencia": trend,
        "drift_periodo": drift,
        "drift_anual_%": 100 * (np.exp(drift * cfg.periodos_anio) - 1),
        "ar1": ar,
        "densidad": dens,
        "riesgo": risk,
        "riesgo_exacto": risk_exact,
        "historico": hist,
        "volatilidad": vol,
    }
