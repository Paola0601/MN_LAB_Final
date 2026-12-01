"""Módulo 3: integración numérica (trapecio compuesto, Simpson 1/3 y 3/8 compuestos)."""

from __future__ import annotations

from typing import Callable

import numpy as np


def trapezoid(f: Callable, a: float, b: float, n: int) -> float:
    """Regla del trapecio compuesta con n subintervalos.

    ∫_a^b f ≈ h/2 [f(x0) + 2 Σ f(xi) + f(xn)],  h = (b - a)/n.
    Error global O(h^2): E = -(b-a) h^2 f''(ξ) / 12.

    Complejidad: O(n) evaluaciones de f.
    """
    if n < 1:
        raise ValueError("n debe ser >= 1.")
    if b <= a:
        raise ValueError("Se requiere a < b.")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1]))


def simpson13(f: Callable, a: float, b: float, n: int) -> float:
    """Regla de Simpson 1/3 compuesta con n subintervalos (n par).

    ∫_a^b f ≈ h/3 [f(x0) + 4 Σ_impares f(xi) + 2 Σ_pares f(xi) + f(xn)].
    Error global O(h^4): E = -(b-a) h^4 f^{(4)}(ξ) / 180.

    Complejidad: O(n) evaluaciones de f.
    """
    if n < 2 or n % 2:
        raise ValueError("Simpson 1/3 requiere n par y >= 2.")
    if b <= a:
        raise ValueError("Se requiere a < b.")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1]))


def simpson38(f: Callable, a: float, b: float, n: int) -> float:
    """Regla de Simpson 3/8 compuesta (n múltiplo de 3). Error global O(h^4).

    Complejidad: O(n) evaluaciones de f.
    """
    if n < 3 or n % 3:
        raise ValueError("Simpson 3/8 requiere n múltiplo de 3.")
    if b <= a:
        raise ValueError("Se requiere a < b.")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    w = np.full(n + 1, 3.0)
    w[0] = w[-1] = 1.0
    w[3:-1:3] = 2.0
    return float(3 * h / 8 * (w @ y))


METHODS = {"Trapecio": trapezoid, "Simpson 1/3": simpson13, "Simpson 3/8": simpson38}


def integrate(f: Callable, a: float, b: float, n: int, method: str = "Simpson 1/3") -> float:
    """Despachador que ajusta n a la paridad exigida por cada método.

    Complejidad: O(n).
    """
    if method not in METHODS:
        raise ValueError(f"Método desconocido: {method}")
    if method == "Simpson 1/3" and n % 2:
        n += 1
    if method == "Simpson 3/8" and n % 3:
        n += 3 - n % 3
    return METHODS[method](f, a, b, n)


def convergence_study(f: Callable, a: float, b: float, exact: float, ns=(4, 8, 16, 32, 64, 128, 256)) -> list[dict]:
    """Errores absolutos y orden observado p = log2(E(n)/E(2n)) para cada método.

    Complejidad: O(Σ ns) evaluaciones por método.
    """
    rows = []
    for name in ("Trapecio", "Simpson 1/3"):
        prev = None
        for n in ns:
            val = integrate(f, a, b, n, name)
            err = abs(val - exact)
            p = np.log2(prev / err) if prev and err > 0 else np.nan
            rows.append({"metodo": name, "n": n, "valor": val, "error_abs": err, "orden_observado": p})
            prev = err
    return rows
