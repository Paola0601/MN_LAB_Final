"""Álgebra lineal numérica implementada desde cero (sin solvers de caja negra)."""

from __future__ import annotations

import numpy as np


class SingularMatrixError(ValueError):
    """Se lanza cuando la matriz del sistema es singular o numéricamente singular."""


def gauss_partial_pivot(A, b, tol: float = 1e-12) -> np.ndarray:
    """Resuelve Ax = b por eliminación gaussiana con pivoteo parcial.

    Parámetros
    ----------
    A : array_like (n, n)  Matriz de coeficientes.
    b : array_like (n,)    Vector independiente.
    tol : float            Umbral relativo para declarar pivote nulo.

    Retorna
    -------
    x : ndarray (n,)  Solución del sistema.

    Complejidad
    -----------
    O(n^3) operaciones en la eliminación y O(n^2) en la sustitución regresiva.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1)
    n = A.shape[0]
    if A.shape != (n, n) or b.shape[0] != n:
        raise ValueError("Dimensiones incompatibles entre A y b.")
    M = np.hstack([A, b[:, None]])
    escala = max(np.abs(A).max(), 1.0)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[p, k]) < tol * escala:
            raise SingularMatrixError(f"Pivote nulo en la columna {k}: matriz singular.")
        if p != k:
            M[[k, p]] = M[[p, k]]
        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
    if abs(M[n - 1, n - 1]) < tol * escala:
        raise SingularMatrixError("Pivote nulo en la última fila: matriz singular.")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x


def residual_norm(A, x, b) -> float:
    """Norma infinito del residuo ||Ax - b||. Complejidad O(n^2)."""
    return float(np.max(np.abs(np.asarray(A) @ np.asarray(x) - np.asarray(b))))
