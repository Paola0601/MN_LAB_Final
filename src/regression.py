"""Módulo 2: regresión por mínimos cuadrados resuelta con eliminación gaussiana propia."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .linalg import gauss_partial_pivot


@dataclass
class PolyModel:
    """Modelo polinómico y = Σ b_k z^k con z = (x - centro) / escala."""

    coef: np.ndarray
    centro: float
    escala: float
    grado: int
    sigma_residual: float = 0.0
    residuos: np.ndarray = field(default_factory=lambda: np.array([]))

    def predict(self, x) -> np.ndarray:
        z = (np.asarray(x, dtype=float) - self.centro) / self.escala
        return np.vander(z, self.grado + 1, increasing=True) @ self.coef


def fit_polynomial(x, y, grado: int = 1) -> PolyModel:
    """Ajuste polinómico por mínimos cuadrados mediante ecuaciones normales.

    Se construye la matriz de diseño X (Vandermonde sobre la variable estandarizada z)
    y se resuelve (X^T X) b = X^T y con eliminación gaussiana con pivoteo parcial.
    Estandarizar z reduce el número de condición de X^T X.

    Parámetros
    ----------
    x, y : array_like  Datos (N,).
    grado : int        Grado del polinomio (1 = tendencia lineal).

    Retorna
    -------
    PolyModel con coeficientes, sigma residual (con N - p grados de libertad) y residuos.

    Complejidad
    -----------
    O(N p^2) para formar X^T X y O(p^3) para resolver, con p = grado + 1.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    p = grado + 1
    if len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud.")
    if len(x) <= p:
        raise ValueError(f"Se requieren más de {p} observaciones para grado {grado}.")
    centro = float(x.mean())
    escala = float(x.std()) or 1.0
    z = (x - centro) / escala
    X = np.vander(z, p, increasing=True)
    coef = gauss_partial_pivot(X.T @ X, X.T @ y)
    res = y - X @ coef
    sigma = float(np.sqrt(res @ res / (len(y) - p)))
    return PolyModel(coef, centro, escala, grado, sigma, res)


def fit_ar1(r) -> dict:
    """Regresión autorregresiva r_t = a + φ r_{t-1} + ε_t por mínimos cuadrados.

    Complejidad: O(N).
    """
    r = np.asarray(r, dtype=float)
    if len(r) < 4:
        raise ValueError("Se requieren al menos 4 rendimientos para AR(1).")
    X = np.column_stack([np.ones(len(r) - 1), r[:-1]])
    y = r[1:]
    a, phi = gauss_partial_pivot(X.T @ X, X.T @ y)
    res = y - X @ np.array([a, phi])
    sigma = float(np.sqrt(res @ res / (len(y) - 2)))
    return {"a": float(a), "phi": float(phi), "sigma": sigma, "residuos": res}


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, MAPE (%) y coeficiente de determinación R².

    R² = 1 - SS_res / SS_tot. Fuera de muestra puede ser negativo, lo que indica que el
    modelo predice peor que la media del periodo evaluado. Complejidad: O(N).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    e = y_true - y_pred
    ss_res = float(e @ e)
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "MAPE_%": float(100 * np.abs(e / y_true).mean()),
        "R2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }
