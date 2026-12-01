"""Motor de riesgo: probabilidad de pérdida, VaR y CVaR por integración numérica."""

from __future__ import annotations

import numpy as np

from .distributions import Density, student_t_density
from .integration import integrate
from .taylor import taylor_expm1

ACTIVO = "Activo en USD"
PASIVO = "Pasivo en USD"


def numeric_cdf(d: Density, x: float, n: int = 400, method: str = "Simpson 1/3") -> float:
    """F(x) = ∫_{lo}^{x} f(r) dr, aproximación de la integral impropia desde -∞.

    Complejidad: O(n) evaluaciones de la densidad.
    """
    if x <= d.lo:
        return 0.0
    if x >= d.hi:
        x = d.hi
    return integrate(d.pdf, d.lo, x, n, method)


def bisection_quantile(d: Density, alpha: float, n: int = 400, method: str = "Simpson 1/3",
                       tol: float = 1e-10, max_iter: int = 200) -> float:
    """Cuantil q tal que F(q) = α tras normalizar en el soporte numérico.

    F es monótona creciente, por lo que la bisección converge en
    ceil(log2((hi - lo)/tol)) iteraciones. Complejidad: O(iter * n).
    """
    if not 0 < alpha < 1:
        raise ValueError("α debe estar en (0, 1).")
    mass = numeric_cdf(d, d.hi, n, method)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("No se pudo calcular la masa de la densidad.")
    target = alpha * mass
    a, b = d.lo, d.hi
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        if numeric_cdf(d, m, n, method) < target:
            a = m
        else:
            b = m
        if b - a < tol:
            break
    return 0.5 * (a + b)


def value_change(r, value_pen: float, taylor_order: int | None = None) -> np.ndarray:
    """ΔV = V0 (e^r - 1), exacto o aproximado por Taylor de orden dado."""
    g = np.expm1(r) if taylor_order is None else taylor_expm1(r, taylor_order)
    return value_pen * g


def parametric_risk(d: Density, confianza: float, value_pen: float, posicion: str = PASIVO,
                    n: int = 400, method: str = "Simpson 1/3", taylor_order: int | None = None) -> dict:
    """Probabilidad de pérdida, VaR y CVaR de una exposición en dólares.

    Pasivo en USD (deuda): pierde si el tipo de cambio sube, L = V0 (e^r - 1).
    Activo en USD (ahorro): pierde si el tipo de cambio baja, L = -V0 (e^r - 1).

    VaR_c = L(r*), con r* seleccionado según la cola adversa.
    CVaR_c = ∫_{cola} L(r) f(r) dr / ∫_{cola} f(r) dr en el soporte finito.

    Complejidad: O(iter_biseccion * n).
    """
    if not 0.5 < confianza < 1:
        raise ValueError("El nivel de confianza debe estar en (0.5, 1).")
    if not np.isfinite(value_pen) or value_pen <= 0:
        raise ValueError("La exposición debe ser finita y positiva.")
    if taylor_order is not None and taylor_order % 2 == 0:
        if 1 + taylor_expm1(d.lo, taylor_order - 1) <= 0:
            raise ValueError("Taylor pierde monotonía en el soporte. Usa un orden impar.")
    mass = numeric_cdf(d, d.hi, n, method)
    a = 1 - confianza
    if posicion == PASIVO:
        r_star = bisection_quantile(d, confianza, n, method)
        sign = 1.0
        lo, hi = r_star, d.hi
        p_loss = 1 - numeric_cdf(d, 0.0, n, method) / mass
    elif posicion == ACTIVO:
        r_star = bisection_quantile(d, a, n, method)
        sign = -1.0
        lo, hi = d.lo, r_star
        p_loss = numeric_cdf(d, 0.0, n, method) / mass
    else:
        raise ValueError(f"Posición desconocida: {posicion}")
    var = sign * float(value_change(r_star, value_pen, taylor_order))
    tail = integrate(lambda r: sign * value_change(r, value_pen, taylor_order) * d.pdf(r), lo, hi, n, method)
    tail_mass = integrate(d.pdf, lo, hi, n, method)
    if not (tail_mass > 0 and 0 <= p_loss <= 1 and np.isfinite(tail)):
        raise ValueError("Cuadratura inestable. Aumenta la cantidad de subintervalos.")
    return {
        "r_critico": r_star,
        "VaR": var,
        "CVaR": tail / tail_mass,
        "prob_perdida": p_loss,
        "masa_total": mass,
        "masa_cola_relativa": tail_mass / mass,
    }


def student_cutoff_sensitivity(d: Density, confianza: float, value_pen: float, posicion: str) -> list[dict]:
    """Compara cortes de Student con parámetros y exposición fijos.

    Usa la pérdida exponencial y Simpson 1/3. Duplicar n en cada corte permite
    estimar sensibilidad a la malla por separado. Los importes están en soles.
    """
    if d.nombre != "t-Student":
        raise ValueError("La sensibilidad del corte requiere una densidad t-Student.")
    rows = []
    for k in (10, 20, 30, 60):
        density = student_t_density(d.params["mu"], d.params["sigma"], d.params["nu"], k=k)
        n = 40 * k
        coarse = parametric_risk(density, confianza, value_pen, posicion, n)
        fine = parametric_risk(density, confianza, value_pen, posicion, 2 * n)
        rows.append({
            "k_sigma": k,
            "r_inferior": density.lo,
            "r_superior": density.hi,
            "subintervalos": 2 * n,
            "masa_total": fine["masa_total"],
            "VaR": fine["VaR"],
            "CVaR": fine["CVaR"],
            "cambio_VaR_al_doblar_n": abs(fine["VaR"] - coarse["VaR"]),
            "cambio_CVaR_al_doblar_n": abs(fine["CVaR"] - coarse["CVaR"]),
        })
    return rows


def historical_risk(r, confianza: float, value_pen: float, posicion: str = PASIVO) -> dict:
    """VaR y CVaR históricos (empíricos) sobre la muestra de rendimientos.

    Complejidad: O(N log N) por el ordenamiento implícito del percentil.
    """
    r = np.asarray(r, dtype=float)
    sign = 1.0 if posicion == PASIVO else -1.0
    losses = sign * value_change(r, value_pen)
    var = float(np.quantile(losses, confianza))
    tail = losses[losses >= var]
    return {"VaR": var, "CVaR": float(tail.mean()), "prob_perdida": float((losses > 0).mean())}


def volatility(r, periods_per_year: int = 12) -> dict:
    """Volatilidad del periodo y anualizada (σ √m)."""
    s = float(np.std(r, ddof=1))
    return {"periodo": s, "anual": s * np.sqrt(periods_per_year)}
