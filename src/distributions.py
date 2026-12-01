"""Densidades de probabilidad para los rendimientos, implementadas explícitamente."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Density:
    """Densidad f(r) con soporte numérico [lo, hi] usado para truncar las integrales impropias."""

    nombre: str
    pdf: callable
    lo: float
    hi: float
    params: dict


def normal_density(mu: float, sigma: float, k: float = 12.0) -> Density:
    """Normal N(μ, σ²). Soporte truncado a μ ± kσ (masa omitida < 1e-30 para k = 12)."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("σ debe ser finita y positiva.")
    c = 1.0 / (sigma * math.sqrt(2 * math.pi))
    return Density(
        "Normal",
        lambda r: c * np.exp(-0.5 * ((np.asarray(r) - mu) / sigma) ** 2),
        mu - k * sigma,
        mu + k * sigma,
        {"mu": mu, "sigma": sigma},
    )


def student_t_density(mu: float, sigma: float, nu: float, k: float = 30.0) -> Density:
    """t de Student escalada con varianza σ² (ν > 2): s = σ sqrt((ν-2)/ν).

    f(r) = Γ((ν+1)/2) / (Γ(ν/2) sqrt(νπ) s) [1 + ((r-μ)/s)²/ν]^{-(ν+1)/2}.
    Colas pesadas: el soporte se trunca a μ ± kσ.
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("σ debe ser finita y positiva.")
    if nu <= 2:
        raise ValueError("ν debe ser > 2 para varianza finita.")
    s = sigma * math.sqrt((nu - 2) / nu)
    c = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / (math.sqrt(nu * math.pi) * s)
    return Density(
        "t-Student",
        lambda r: c * (1 + ((np.asarray(r) - mu) / s) ** 2 / nu) ** (-(nu + 1) / 2),
        mu - k * sigma,
        mu + k * sigma,
        {"mu": mu, "sigma": sigma, "nu": nu},
    )


def nu_from_kurtosis(r) -> float:
    """Grados de libertad por momentos: ν = 4 + 6 / κ_exceso (κ > 0); si no, ν = 30."""
    r = np.asarray(r, dtype=float)
    spread = r.std()
    if spread == 0:
        return 30.0
    z = (r - r.mean()) / spread
    kex = float((z ** 4).mean() - 3)
    return float(min(4 + 6 / kex, 30.0)) if kex > 0 else 30.0


def kde_density(data, k: float = 8.0) -> Density:
    """Estimador de densidad por núcleos gaussianos con ancho de banda de Silverman.

    h = 0.9 min(σ, IQR/1.34) N^{-1/5};  f(r) = (1/(N h)) Σ φ((r - r_i)/h).
    Complejidad: O(N) por punto evaluado.
    """
    x = np.asarray(data, dtype=float)
    n = len(x)
    if n < 5:
        raise ValueError("KDE requiere al menos 5 observaciones.")
    q75, q25 = np.percentile(x, [75, 25])
    spread = min(x.std(ddof=1), (q75 - q25) / 1.34) or x.std(ddof=1)
    h = 0.9 * spread * n ** (-0.2)
    if not math.isfinite(h) or h <= 0:
        raise ValueError("KDE requiere residuos con dispersión positiva.")
    c = 1.0 / (n * h * math.sqrt(2 * math.pi))

    def pdf(r):
        r = np.atleast_1d(np.asarray(r, dtype=float))
        return c * np.exp(-0.5 * ((r[:, None] - x[None, :]) / h) ** 2).sum(axis=1)

    return Density("KDE", pdf, x.min() - k * h, x.max() + k * h, {"h": h})


def build_density(nombre: str, r, mu: float | None = None, sigma: float | None = None) -> Density:
    """Fábrica de densidades a partir de la muestra de rendimientos r."""
    r = np.asarray(r, dtype=float)
    mu = float(r.mean()) if mu is None else mu
    sigma = float(r.std(ddof=1)) if sigma is None else sigma
    if nombre == "Normal":
        return normal_density(mu, sigma)
    if nombre == "t-Student":
        return student_t_density(mu, sigma, nu_from_kurtosis(r))
    if nombre == "KDE":
        return kde_density(r)
    raise ValueError(f"Distribución desconocida: {nombre}")


def conditional_density(nombre: str, r, vol_shock: float = 1.0) -> Density:
    """Densidad del próximo rendimiento con media y dispersión estimadas por regresión AR(1).

    μ̂ = a + φ r_T (media condicional), σ̂ = desviación de los residuos × factor de estrés.
    Para KDE se usa la muestra μ̂ + vol_shock · ε̂ (residuos re-centrados).
    """
    from .regression import fit_ar1

    r = np.asarray(r, dtype=float)
    ar = fit_ar1(r)
    mu = ar["a"] + ar["phi"] * r[-1]
    sigma = ar["sigma"] * vol_shock
    if nombre == "Normal":
        return normal_density(mu, sigma)
    if nombre == "t-Student":
        return student_t_density(mu, sigma, nu_from_kurtosis(ar["residuos"]))
    if nombre == "KDE":
        return kde_density(mu + vol_shock * ar["residuos"])
    raise ValueError(f"Distribución desconocida: {nombre}")
