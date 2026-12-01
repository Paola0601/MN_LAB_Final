"""Figuras estáticas (matplotlib) para exportar en PNG y para el paper."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AZUL = "#1f4e79"
NARANJA = "#d9822b"
ROJO = "#b23a48"
GRIS = "#6b7280"
VERDE = "#2e7d32"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return buf.getvalue()


def fig_serie(fechas, precios, tendencia=None, k_train=None, size=(6.5, 2.8)):
    fig, ax = plt.subplots(figsize=size)
    ax.plot(fechas, precios, color=AZUL, lw=1.2, label="USD/PEN (BCRP)")
    if tendencia is not None:
        ax.plot(fechas, tendencia, color=NARANJA, lw=1.2, ls="--", label="Tendencia (MCO)")
    if k_train is not None:
        ax.axvline(fechas[k_train], color=GRIS, lw=0.8, ls=":")
        ax.text(fechas[k_train], ax.get_ylim()[1], " prueba", va="top", fontsize=7, color=GRIS)
    ax.set_ylabel("S/ por US$")
    ax.legend(frameon=False, fontsize=7)
    return fig


def fig_taylor_errores(tabla, size=(3.4, 2.5)):
    fig, ax = plt.subplots(figsize=size)
    ax.semilogy(tabla["orden"], tabla["error_abs_medio"], "o-", color=AZUL, label="Error medio")
    ax.semilogy(tabla["orden"], tabla["error_abs_max"], "s--", color=ROJO, label="Error máximo")
    ax.semilogy(tabla["orden"], tabla["cota_lagrange_max"], "^:", color=GRIS, label="Cota de Lagrange")
    ax.set_xlabel("Orden de Taylor n")
    ax.set_ylabel("Error absoluto")
    ax.set_xticks(tabla["orden"])
    ax.legend(frameon=False, fontsize=7)
    return fig


def fig_taylor_funcion(x_obs, order, size=(3.4, 2.5)):
    from .taylor import taylor_log1p

    xs = np.linspace(-0.5, 0.5, 400)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(xs, np.log1p(xs), color=AZUL, lw=1.4, label="ln(1+x)")
    for n, c in zip(range(1, order + 1), [GRIS, NARANJA, ROJO, VERDE]):
        ax.plot(xs, taylor_log1p(xs, n), lw=0.9, ls="--", color=c, label=f"P{n}(x)")
    lo, hi = np.min(x_obs), np.max(x_obs)
    ax.axvspan(lo, hi, color=AZUL, alpha=0.1, label="Rango observado")
    ax.set_xlabel("x (variación relativa)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    return fig


def fig_convergencia(df, size=(3.4, 2.5)):
    fig, ax = plt.subplots(figsize=size)
    for m, c, mk in (("Trapecio", AZUL, "o"), ("Simpson 1/3", ROJO, "s")):
        s = df[df["metodo"] == m]
        ax.loglog(s["n"], s["error_abs"], marker=mk, color=c, label=m)
    n = np.array(sorted(df["n"].unique()), dtype=float)
    ax.loglog(n, (n / n[2]) ** -2 * df[df["metodo"] == "Trapecio"]["error_abs"].iloc[2], ":", color=GRIS, lw=0.8, label="O(h²)")
    ax.loglog(n, (n / n[2]) ** -4 * df[df["metodo"] == "Simpson 1/3"]["error_abs"].iloc[2], "--", color=GRIS, lw=0.8, label="O(h⁴)")
    ax.set_xlabel("Subintervalos n")
    ax.set_ylabel("Error absoluto")
    ax.legend(frameon=False, fontsize=7)
    return fig


def fig_distribucion(r, densidades, r_star=None, cola="derecha", size=(3.4, 2.5)):
    fig, ax = plt.subplots(figsize=size)
    ax.hist(r, bins=30, density=True, color="#c9d6e3", edgecolor="white", label="Histograma")
    lo, hi = np.min(r) - 0.01, np.max(r) + 0.01
    xs = np.linspace(lo, hi, 500)
    for d, c in zip(densidades, [AZUL, ROJO, VERDE]):
        ax.plot(xs, d.pdf(xs), color=c, lw=1.2, label=d.nombre)
    if r_star is not None:
        d = densidades[0]
        if cola == "derecha":
            xx = np.linspace(r_star, hi, 200)
        else:
            xx = np.linspace(lo, r_star, 200)
        ax.fill_between(xx, d.pdf(xx), color=ROJO, alpha=0.25, label="Cola VaR")
        ax.axvline(r_star, color=ROJO, lw=0.8, ls="--")
    ax.set_xlabel("Rendimiento logarítmico r")
    ax.set_ylabel("Densidad")
    ax.legend(frameon=False, fontsize=6)
    return fig


def fig_backtest(fechas, bt, modelos, size=(6.5, 2.6)):
    import matplotlib.dates as mdates
    import pandas as pd

    xd = mdates.date2num(pd.to_datetime(np.asarray(fechas)).to_pydatetime())
    fig, ax = plt.subplots(figsize=size)
    colores = np.where(bt["perdida_real"].to_numpy() > bt[modelos[0]].to_numpy(), ROJO, "#9fb3c8")
    ax.bar(xd, bt["perdida_real"].to_numpy(), width=22, color=colores, label="Pérdida/ganancia realizada")
    for m, c in zip(modelos, [AZUL, NARANJA, VERDE, GRIS]):
        ax.plot(xd, bt[m].to_numpy(), lw=1.0, color=c, label=f"VaR {m}")
    ax.xaxis_date()
    ax.set_ylabel("S/")
    ax.legend(frameon=False, fontsize=6, ncol=3)
    return fig


def fig_pronostico(fechas, real, preds, size=(3.4, 2.5)):
    fig, ax = plt.subplots(figsize=size)
    ax.plot(fechas, real, color="black", lw=1.2, label="Real")
    for (name, p), c in zip(preds.items(), [NARANJA, ROJO, AZUL, GRIS]):
        ax.plot(fechas, p, lw=0.9, ls="--", color=c, label=name)
    import matplotlib.dates as mdates

    ax.set_ylabel("S/ por US$")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(frameon=False, fontsize=6)
    return fig
