"""Módulo 1: aproximación por series de Taylor de los rendimientos y del mapeo de pérdidas."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def taylor_log1p(x, order: int) -> np.ndarray:
    """Polinomio de Taylor de ln(1+x) alrededor de x0 = 0.

    ln(1+x) ≈ Σ_{k=1}^{order} (-1)^{k+1} x^k / k,  válido para |x| < 1.

    Parámetros
    ----------
    x : float o array_like  Variación relativa del tipo de cambio.
    order : int             Grado del polinomio (>= 1).

    Retorna
    -------
    ndarray con la aproximación evaluada por esquema de Horner.

    Complejidad
    -----------
    O(order) por elemento.
    """
    if order < 1:
        raise ValueError("El orden debe ser >= 1.")
    x = np.asarray(x, dtype=float)
    if np.any(np.abs(x) >= 1):
        raise ValueError("La serie de ln(1+x) solo converge para |x| < 1.")
    acc = np.zeros_like(x)
    for k in range(order, 0, -1):
        acc = acc * x + ((-1) ** (k + 1)) / k
    return acc * x


def taylor_expm1(r, order: int) -> np.ndarray:
    """Polinomio de Taylor de e^r - 1 alrededor de r0 = 0.

    e^r - 1 ≈ Σ_{k=1}^{order} r^k / k!  (convergente para todo r).
    Se usa para mapear un rendimiento logarítmico a variación de valor de la posición.

    Complejidad: O(order) por elemento (Horner).
    """
    if order < 1:
        raise ValueError("El orden debe ser >= 1.")
    r = np.asarray(r, dtype=float)
    acc = np.zeros_like(r)
    for k in range(order, 0, -1):
        acc = acc * r + 1.0 / math.factorial(k)
    return acc * r


def lagrange_bound_log1p(x, order: int) -> np.ndarray:
    """Cota del residuo de Lagrange para ln(1+x).

    |R_n(x)| <= |x|^{n+1} / ((n+1) (1 - |x|)^{n+1}) para x en (-1, 1),
    obtenida acotando f^{(n+1)}(ξ) = (-1)^n n! / (1+ξ)^{n+1}.

    Complejidad: O(1) por elemento.
    """
    x = np.abs(np.asarray(x, dtype=float))
    n = order
    return x ** (n + 1) / ((n + 1) * (1 - x) ** (n + 1))


def taylor_error_table(x, orders=(1, 2, 3, 4)) -> pd.DataFrame:
    """Tabla de errores de Taylor frente al valor exacto ln(1+x) sobre datos reales.

    Para cada orden reporta error absoluto medio y máximo, error relativo medio
    (sobre |ln(1+x)| > 1e-12), cota de Lagrange máxima y verificación de la cota.

    Complejidad: O(len(orders) * N * max(orders)).
    """
    x = np.asarray(x, dtype=float)
    exact = np.log1p(x)
    rows = []
    for n in orders:
        approx = taylor_log1p(x, n)
        err = np.abs(approx - exact)
        mask = np.abs(exact) > 1e-12
        rel = err[mask] / np.abs(exact[mask])
        bound = lagrange_bound_log1p(x, n)
        rows.append(
            {
                "orden": n,
                "error_abs_medio": err.mean(),
                "error_abs_max": err.max(),
                "error_rel_medio_%": 100 * rel.mean(),
                "cota_lagrange_max": bound.max(),
                "cota_cumple": bool(np.all(err <= bound + 1e-18)),
            }
        )
    return pd.DataFrame(rows)


def loss_mapping_error(r, value_pen: float, orders=(1, 2, 3)) -> pd.DataFrame:
    """Error en soles al aproximar la variación de valor V0 (e^r - 1) con Taylor.

    Complejidad: O(len(orders) * N).
    """
    r = np.asarray(r, dtype=float)
    exact = value_pen * np.expm1(r)
    rows = []
    for n in orders:
        approx = value_pen * taylor_expm1(r, n)
        err = np.abs(approx - exact)
        rows.append({"orden": n, "error_medio_S/": err.mean(), "error_max_S/": err.max()})
    return pd.DataFrame(rows)
