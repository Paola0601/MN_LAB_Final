"""RiskAnalytics Perú — GUI Streamlit para el análisis de riesgo cambiario USD/PEN."""

from __future__ import annotations

import io
import json
import math
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import integrate as sint

from src import plots
from src.data_loader import SERIES, fetch_bcrp, load_csv
from src.distributions import conditional_density
from src.linalg import SingularMatrixError
from src.pipeline import Config, run_analysis
from src.preprocessing import chronological_split, clean_series, filter_dates
from src.regression import fit_polynomial, regression_metrics
from src.risk_metrics import ACTIVO, PASIVO, historical_risk, numeric_cdf, parametric_risk, student_cutoff_sensitivity
from src.taylor import lagrange_bound_log1p, taylor_log1p
from src.validation import (forecast_evaluation, integration_vs_reference, normal_cdf_exact,
                            rolling_var_backtest)

ROOT = Path(__file__).parent
DATASET = ROOT / "data" / "raw" / "bcrp_PN01207PM_mensual_2010_2026.csv"
AZUL, NARANJA, ROJO, GRIS = "#1f4e79", "#d9822b", "#b23a48", "#6b7280"

st.set_page_config(page_title="RiskAnalytics Perú", page_icon="📉", layout="wide")
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {background:#f5f7fa;border:1px solid #e3e8ef;border-radius:10px;padding:10px 14px;}
    div[data-testid="stMetricLabel"] p {font-size:0.8rem;color:#4b5563;}
    .pipeline {display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:0.85rem;}
    .pipeline span {background:#eef3f8;border:1px solid #c9d6e3;border-radius:8px;padding:6px 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def soles(v: float) -> str:
    return f"S/ {v:,.2f}"


def layout(fig, h=340, ytitle=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
                      legend=dict(orientation="h", y=1.08, x=0), yaxis_title=ytitle)
    return fig


@st.cache_data(show_spinner=False)
def cargar_incluido() -> pd.DataFrame:
    return load_csv(str(DATASET))


@st.cache_data(show_spinner="Descargando serie del BCRP…", ttl=3600)
def cargar_bcrp(code: str, start: str, end: str) -> pd.DataFrame:
    return fetch_bcrp(code, start, end)


st.sidebar.title("RiskAnalytics Perú")
st.sidebar.caption("Riesgo cambiario USD/PEN · Taylor + Regresión + Integración")
modulo = st.sidebar.radio("Módulo", ["Resumen", "Datos", "Taylor", "Regresión", "Integración",
                                     "Riesgo y escenarios", "Validación", "Reportes"])

with st.sidebar.expander("1 · Fuente de datos", expanded=True):
    fuente = st.radio("Origen", ["Dataset incluido (BCRP mensual)", "Subir CSV", "Descargar del BCRP"], label_visibility="collapsed")
    raw = None
    try:
        if fuente.startswith("Dataset"):
            raw = cargar_incluido()
        elif fuente == "Subir CSV":
            up = st.file_uploader("CSV con columnas fecha y tipo_cambio", type=["csv", "txt"])
            if up is not None:
                raw = load_csv(up)
        else:
            code = st.selectbox("Serie", list(SERIES), format_func=lambda c: f"{c} · {SERIES[c]}")
            c1, c2 = st.columns(2)
            ini = c1.date_input("Desde", date(2020, 1, 1))
            fin = c2.date_input("Hasta", date.today())
            if st.button("Descargar", width="stretch"):
                st.session_state["bcrp"] = cargar_bcrp(code, ini.isoformat(), fin.isoformat())
            raw = st.session_state.get("bcrp")
    except Exception as exc:
        st.error(f"No se pudo cargar la serie: {exc}")
        raw = None

if raw is None:
    st.info("Selecciona o carga una serie de tipo de cambio en la barra lateral para comenzar.")
    st.stop()

try:
    df_all, reporte = clean_series(raw)
except ValueError as exc:
    st.error(f"Datos inválidos: {exc}")
    st.stop()

with st.sidebar.expander("2 · Periodo de análisis"):
    fmin, fmax = df_all["fecha"].min().date(), df_all["fecha"].max().date()
    rango = st.slider("Rango", min_value=fmin, max_value=fmax, value=(fmin, fmax), format="MM/YYYY")
df = filter_dates(df_all, rango[0], rango[1])
if len(df) < 24:
    st.error("El periodo elegido tiene menos de 24 observaciones. Amplía el rango.")
    st.stop()

with st.sidebar.expander("3 · Exposición y modelo", expanded=True):
    exposicion = st.number_input("Exposición (US$)", min_value=1_000.0, max_value=1e9, value=100_000.0, step=10_000.0)
    posicion = st.radio("Posición", [PASIVO, ACTIVO], help="Pasivo: deuda en dólares (pierde si sube el TC). Activo: ahorro en dólares (pierde si baja).")
    confianza = st.select_slider("Nivel de confianza", options=[0.90, 0.95, 0.975, 0.99], value=0.95, format_func=lambda v: f"{v:.1%}")
    distribucion = st.selectbox("Distribución de rendimientos", ["t-Student", "Normal", "KDE"])
    metodo = st.selectbox("Integración", ["Simpson 1/3", "Trapecio", "Simpson 3/8"])
    n_sub = st.slider("Subintervalos n", 200, 2000, 400, step=10)
    orden = st.slider("Orden de Taylor para ΔV", 1, 4, 3)
    shock = st.slider("Escenario de estrés: factor de volatilidad", 0.5, 3.0, 1.0, 0.1)

cfg = Config(exposicion, confianza, posicion, distribucion, metodo, n_sub, orden, 0.8, shock, reporte["periodos_por_anio"])
try:
    res = run_analysis(df, cfg)
except (ValueError, SingularMatrixError) as exc:
    st.error(f"No fue posible completar el análisis: {exc}")
    st.stop()

data = res["data"]
r = data["rend_log"].dropna().to_numpy()
x = data["variacion"].dropna().to_numpy()
per = "mes" if reporte["frecuencia"] == "Mensual" else "día"
if reporte.get("meses_sin_registro"):
    st.warning("La serie tiene meses sin registro. Algunos rendimientos abarcan varios meses y el análisis pierde la interpretación estrictamente mensual.")
if distribucion == "t-Student":
    st.caption("Student truncada a μ ± 30σ̂ para estimar el riesgo. Los importes dependen de ese intervalo.")
if abs(res["riesgo"]["masa_cola_relativa"] / (1 - confianza) - 1) > 0.01:
    st.warning("La masa de cola difiere de la esperada en más de 1 % relativo. Aumenta n para comprobar la estabilidad.")
st.session_state["figs"] = {}


def png_button(fig, nombre):
    png = plots.to_png(fig)
    st.session_state["figs"][nombre] = png
    st.download_button("Descargar PNG", png, file_name=f"{nombre}.png", mime="image/png", key=f"png_{nombre}")


def csv_button(tabla: pd.DataFrame, nombre: str):
    st.download_button("Descargar CSV", tabla.to_csv(index=False).encode("utf-8"), file_name=f"{nombre}.csv",
                       mime="text/csv", key=f"csv_{nombre}")


if modulo == "Resumen":
    st.title("Panel de riesgo cambiario USD/PEN")
    st.caption(f"Serie: {data['fecha'].iloc[0]:%Y-%m-%d} a {data['fecha'].iloc[-1]:%Y-%m-%d} · frecuencia {reporte['frecuencia'].lower()} · "
               f"{posicion} · US$ {exposicion:,.0f} · horizonte: 1 {per}")
    rk = res["riesgo"]
    c = st.columns(5)
    c[0].metric("Último tipo de cambio", f"S/ {res['s0']:.4f}")
    c[1].metric("Volatilidad anualizada", f"{100 * res['volatilidad']['anual']:.2f}%")
    c[2].metric(f"VaR {confianza:.1%}", f"S/ {rk['VaR']:,.0f}")
    c[3].metric(f"CVaR {confianza:.1%}", f"S/ {rk['CVaR']:,.0f}")
    c[4].metric("Prob. de pérdida", f"{100 * rk['prob_perdida']:.1f}%")
    st.markdown(
        '<div class="pipeline"><span>Serie USD/PEN</span>→<span>Rendimientos logarítmicos</span>→'
        '<span>AR(1): μ̂, σ̂</span>→<span>Integración con pérdidas aproximadas por Taylor</span>→'
        '<span>Validación: backtesting</span></div>', unsafe_allow_html=True)
    k = int(round(len(data) * cfg.frac_train))
    t = np.arange(len(data), dtype=float)
    trend = fit_polynomial(t[:k], np.log(data["tipo_cambio"].to_numpy()[:k]), 1)
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure()
        fig.add_scatter(x=data["fecha"], y=data["tipo_cambio"], name="Histórico", line=dict(color=AZUL))
        fig.add_scatter(x=data["fecha"], y=np.exp(trend.predict(t)), name="Tendencia (MCO, entrenamiento)", line=dict(color=NARANJA, dash="dash"))
        fig.add_vline(x=data["fecha"].iloc[k], line_dash="dot", line_color=GRIS)
        st.plotly_chart(layout(fig, ytitle="S/ por US$"), width="stretch")
    with col2:
        d = res["densidad"]
        xs = np.linspace(r.min() - 0.01, r.max() + 0.01, 400)
        fig = go.Figure()
        fig.add_histogram(x=r, histnorm="probability density", nbinsx=30, name="Histograma", marker_color="#c9d6e3")
        fig.add_scatter(x=xs, y=d.pdf(xs), name=d.nombre, line=dict(color=AZUL))
        fig.add_vline(x=rk["r_critico"], line_dash="dash", line_color=ROJO, annotation_text="r* VaR")
        st.plotly_chart(layout(fig, ytitle="Densidad"), width="stretch")
    st.info(f"Bajo el modelo, el cuantil de pérdida al {confianza:.1%} para el próximo {per} es **{soles(rk['VaR'])}**. "
            f"La pérdida media en esa cola (CVaR) es **{soles(rk['CVaR'])}**. "
            f"La regresión AR(1) estima una media condicional μ̂ = {100 * (res['ar1']['a'] + res['ar1']['phi'] * r[-1]):.3f}% por {per}.")

elif modulo == "Datos":
    st.title("Gestión de datos")
    c = st.columns(4)
    c[0].metric("Registros originales", reporte["registros_originales"])
    c[1].metric("Registros válidos", reporte["registros_validos"])
    c[2].metric("Sin dato (n.d.)", reporte["sin_dato_nd"])
    c[3].metric("Duplicados", reporte["duplicados"])
    st.caption(f"Frecuencia detectada: {reporte['frecuencia']} · {reporte['fecha_inicio']} a {reporte['fecha_fin']}. "
               "Fuente del dataset incluido: BCRPData, serie PN01207PM (tipo de cambio interbancario promedio mensual).")
    col1, col2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=data["fecha"], y=data["tipo_cambio"], line=dict(color=AZUL)))
    col1.plotly_chart(layout(fig, 300, "S/ por US$"), width="stretch")
    fig = go.Figure(go.Bar(x=data["fecha"], y=100 * data["rend_log"], marker_color=np.where(data["rend_log"] > 0, ROJO, AZUL)))
    col2.plotly_chart(layout(fig, 300, "Rendimiento log (%)"), width="stretch")
    est = pd.DataFrame({"estadístico": ["N", "media", "desv. estándar", "mínimo", "máximo", "asimetría", "curtosis exceso"],
                        "rend_log": [len(r), r.mean(), r.std(ddof=1), r.min(), r.max(), pd.Series(r).skew(), pd.Series(r).kurt()]})
    st.dataframe(est, hide_index=True, width="stretch")
    st.dataframe(data, hide_index=True, width="stretch", height=300)
    csv_button(data, "serie_procesada")

elif modulo == "Taylor":
    st.title("Series de Taylor")
    st.latex(r"r=\ln(1+x)\approx P_n(x)=\sum_{k=1}^{n}\frac{(-1)^{k+1}x^k}{k},\qquad |R_n(x)|\le\frac{|x|^{n+1}}{(n+1)(1-|x|)^{n+1}}")
    col1, col2 = st.columns([1, 2])
    with col1:
        xv = st.slider("Variación del tipo de cambio x (%)", -30.0, 30.0, 10.0, 0.5) / 100
        n_dem = st.slider("Orden n", 1, 6, 3)
        ex, ap = math.log1p(xv), float(taylor_log1p(xv, n_dem))
        st.metric("Valor exacto ln(1+x)", f"{ex:.6f}")
        st.metric(f"Aproximación P{n_dem}(x)", f"{ap:.6f}")
        st.metric("Error absoluto", f"{abs(ex - ap):.3e}", help=f"Cota de Lagrange: {float(lagrange_bound_log1p(xv, n_dem)):.3e}")
    with col2:
        xs = np.linspace(-0.5, 0.5, 400)
        fig = go.Figure()
        fig.add_scatter(x=xs, y=np.log1p(xs), name="ln(1+x)", line=dict(color=AZUL, width=3))
        fig.add_scatter(x=xs, y=taylor_log1p(xs, n_dem), name=f"P{n_dem}(x)", line=dict(color=NARANJA, dash="dash"))
        fig.add_vrect(x0=x.min(), x1=x.max(), fillcolor=AZUL, opacity=0.08, line_width=0, annotation_text="rango observado")
        fig.add_scatter(x=[xv], y=[ex], mode="markers", marker=dict(size=10, color=ROJO), name="x elegido")
        st.plotly_chart(layout(fig, 330), width="stretch")
    st.subheader(f"Error sobre las {len(x)} variaciones reales")
    st.dataframe(res["taylor"].style.format({"error_abs_medio": "{:.3e}", "error_abs_max": "{:.3e}", "error_rel_medio_%": "{:.4f}", "cota_lagrange_max": "{:.3e}"}),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        f = plots.fig_taylor_errores(res["taylor"])
        st.pyplot(f)
        png_button(plots.fig_taylor_errores(res["taylor"]), "taylor_errores")
    with c2:
        st.markdown(f"**Mapeo de pérdidas** ΔV = V₀(e^r − 1) con V₀ = {soles(res['v0'])}")
        st.dataframe(res["taylor_perdidas"].style.format({"error_medio_S/": "{:.4f}", "error_max_S/": "{:.4f}"}), hide_index=True, width="stretch")
        st.caption("El orden elegido en la barra lateral se usa para calcular VaR y CVaR en el motor de riesgo.")
    csv_button(res["taylor"], "taylor_errores")

elif modulo == "Regresión":
    st.title("Regresión por mínimos cuadrados")
    st.latex(r"(X^\top X)\,\boldsymbol\beta = X^\top \mathbf y \;\;\text{(eliminación gaussiana con pivoteo parcial)}")
    c1, c2 = st.columns(2)
    grado = c1.selectbox("Grado del polinomio de tendencia", [1, 2, 3])
    frac = c2.slider("Fracción de entrenamiento", 0.6, 0.95, 0.8, 0.05)
    precios = data["tipo_cambio"].to_numpy()
    t = np.arange(len(precios), dtype=float)
    k = int(round(len(precios) * frac))
    try:
        mdl = fit_polynomial(t[:k], precios[:k], grado)
    except (ValueError, SingularMatrixError) as exc:
        st.error(str(exc))
        st.stop()
    pred = mdl.predict(t)
    ref = np.polyval(np.polyfit(t[:k], precios[:k], grado), t)
    fig = go.Figure()
    fig.add_scatter(x=data["fecha"], y=precios, name="Real", line=dict(color=AZUL))
    fig.add_scatter(x=data["fecha"][:k], y=pred[:k], name="Ajuste (entrenamiento)", line=dict(color=NARANJA))
    fig.add_scatter(x=data["fecha"][k:], y=pred[k:], name="Extrapolación (prueba)", line=dict(color=ROJO, dash="dash"))
    st.plotly_chart(layout(fig, 340, "S/ por US$"), width="stretch")
    m_in = regression_metrics(precios[:k], pred[:k])
    m_out = regression_metrics(precios[k:], pred[k:])
    tabla = pd.DataFrame([{"conjunto": "Entrenamiento", **m_in}, {"conjunto": "Prueba", **m_out}])
    st.dataframe(tabla.style.format(precision=4), hide_index=True, width="stretch")
    st.caption(f"Verificación: diferencia máxima con numpy.polyfit (referencia) = {np.max(np.abs(pred - ref)):.2e}")
    st.subheader("Pronóstico a un paso en el conjunto de prueba")
    fe, det = forecast_evaluation(data["fecha"], precios, frac)
    st.dataframe(fe.style.format(precision=4), hide_index=True, width="stretch")
    ar = det["ar1"]
    st.markdown(f"AR(1) de entrenamiento: rₜ = {ar['a']:.5f} + {ar['phi']:.4f}·rₜ₋₁ + εₜ, σ̂ = {ar['sigma']:.5f}.")
    residuos = go.Figure()
    for name in ("AR(1) a un paso", "Paseo aleatorio"):
        residuos.add_scatter(x=det["fechas_prueba"], y=det["real"] - det["predicciones"][name], name=name)
    residuos.add_hline(y=0, line_dash="dot", line_color=GRIS)
    st.plotly_chart(layout(residuos, 280, "Error fuera de muestra (S/ por US$)"), width="stretch")
    st.caption("El motor de riesgo recalibra el AR(1) con todo el periodo seleccionado. La evaluación anterior usa parámetros de entrenamiento.")
    csv_button(fe, "regresion_pronostico")
    png_button(plots.fig_pronostico(det["fechas_prueba"], det["real"], det["predicciones"]), "regresion_pronostico")

elif modulo == "Integración":
    st.title("Integración numérica")
    st.latex(r"F(x)=\frac{\int_a^x f(r)\,dr}{\int_a^b f(r)\,dr},\qquad \mathrm{CVaR}=\frac{\int_{\text{cola}} L(r)f(r)\,dr}{\int_{\text{cola}} f(r)\,dr}")
    d = res["densidad"]
    filas = []
    if d.nombre == "Normal":
        ref = normal_cdf_exact(0.0, d.params["mu"], d.params["sigma"])
        ref_txt = "forma cerrada (erf)"
    else:
        pdf = d.pdf if d.nombre != "KDE" else (lambda v: float(d.pdf(v)[0]))
        ref = sint.quad(pdf, d.lo, min(max(0.0, d.lo), d.hi), limit=200)[0]
        ref_txt = "scipy.integrate.quad (adaptativa)"
    for m in ["Trapecio", "Simpson 1/3", "Simpson 3/8"]:
        v = numeric_cdf(d, 0.0, n_sub, m)
        filas.append({"método": m, "n": n_sub, "P(R<0)": v, "error_abs": abs(v - ref)})
    st.markdown(f"Densidad **{d.nombre}** con parámetros de la regresión AR(1). Referencia: {ref_txt} = {ref:.10f}")
    st.dataframe(pd.DataFrame(filas).style.format({"P(R<0)": "{:.10f}", "error_abs": "{:.3e}"}), hide_index=True, width="stretch")
    mu, sg = r.mean(), r.std(ddof=1)
    conv = integration_vs_reference(mu, sg)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for mth, col in (("Trapecio", AZUL), ("Simpson 1/3", ROJO)):
            s = conv[conv["metodo"] == mth]
            fig.add_scatter(x=s["n"], y=s["error_abs"], name=mth, mode="lines+markers", line=dict(color=col))
        fig.update_xaxes(type="log", title="n")
        fig.update_yaxes(type="log", title="error absoluto")
        st.plotly_chart(layout(fig, 320), width="stretch")
        png_button(plots.fig_convergencia(conv), "integracion_convergencia")
    with c2:
        st.dataframe(conv.style.format({"P(R<0)": "{:.10f}", "referencia": "{:.10f}", "error_abs": "{:.2e}", "orden_observado": "{:.2f}"}),
                     hide_index=True, width="stretch", height=330)
        csv_button(conv, "integracion_convergencia")
    st.caption("Estudio de convergencia con N(μ, σ) muestral frente a la CDF exacta: el orden observado tiende a 2 (trapecio) y 4 (Simpson).")

elif modulo == "Riesgo y escenarios":
    st.title("Motor de riesgo financiero")
    st.caption("La comparación utiliza Student en soporte finito y una referencia histórica sin estrés.")
    filas = []
    for dist in ["Normal", "t-Student", "KDE"]:
        dd = conditional_density(dist, r, shock)
        for c in [0.90, 0.95, 0.99]:
            o = parametric_risk(dd, c, res["v0"], posicion, n_sub, metodo, orden)
            filas.append({"modelo": dist, "confianza": c, "VaR_S/": o["VaR"], "CVaR_S/": o["CVaR"], "P_perdida": o["prob_perdida"]})
    for c in [0.90, 0.95, 0.99]:
        h = historical_risk(r, c, res["v0"], posicion)
        filas.append({"modelo": "Histórico", "confianza": c, "VaR_S/": h["VaR"], "CVaR_S/": h["CVaR"], "P_perdida": h["prob_perdida"]})
    tabla = pd.DataFrame(filas)
    st.dataframe(tabla.style.format({"confianza": "{:.0%}", "VaR_S/": "{:,.2f}", "CVaR_S/": "{:,.2f}", "P_perdida": "{:.2%}"}), hide_index=True, width="stretch")
    csv_button(tabla, "riesgo_modelos")
    st.subheader("Escenarios de estrés de volatilidad")
    shocks = np.round(np.arange(0.5, 3.01, 0.25), 2)
    esc = []
    for s in shocks:
        o = parametric_risk(conditional_density(distribucion, r, float(s)), confianza, res["v0"], posicion, n_sub, metodo, orden)
        esc.append({"factor": s, "VaR": o["VaR"], "CVaR": o["CVaR"]})
    esc = pd.DataFrame(esc)
    fig = go.Figure()
    fig.add_scatter(x=esc["factor"], y=esc["VaR"], name="VaR", line=dict(color=AZUL))
    fig.add_scatter(x=esc["factor"], y=esc["CVaR"], name="CVaR", line=dict(color=ROJO))
    fig.add_vline(x=shock, line_dash="dot", line_color=GRIS, annotation_text="escenario actual")
    fig.update_xaxes(title="Factor de volatilidad (×σ̂)")
    st.plotly_chart(layout(fig, 320, "S/"), width="stretch")
    csv_button(esc, "estres_volatilidad")
    if distribucion == "t-Student":
        st.subheader("Sensibilidad al corte de Student")
        st.caption("Se mantiene la exposición, la volatilidad elegida y la distribución. "
                   "Se compara el corte μ ± kσ con pérdida exponencial y Simpson 1/3. "
                   "Las dos últimas columnas miden cuánto cambia el resultado al refinar la malla.")
        cortes = pd.DataFrame(student_cutoff_sensitivity(res["densidad"], confianza, res["v0"], posicion))
        st.dataframe(cortes.style.format({
            "r_inferior": "{:.2%}", "r_superior": "{:.2%}", "masa_total": "{:.8%}",
            "VaR": "{:,.2f}", "CVaR": "{:,.2f}",
            "cambio_VaR_al_doblar_n": "{:.2e}", "cambio_CVaR_al_doblar_n": "{:.2e}",
        }), hide_index=True, width="stretch")
        csv_button(cortes, "sensibilidad_corte_student")
    cola = "derecha" if posicion == PASIVO else "izquierda"
    f = plots.fig_distribucion(r, [res["densidad"]], res["riesgo"]["r_critico"], cola)
    st.pyplot(f)
    png_button(plots.fig_distribucion(r, [res["densidad"]], res["riesgo"]["r_critico"], cola), "riesgo_distribucion")

elif modulo == "Validación":
    st.title("Validación y backtesting del VaR")
    c1, c2 = st.columns(2)
    if len(r) < 36:
        st.info("Amplía el rango a 37 observaciones para evaluar al menos 12 rendimientos.")
        st.stop()
    ventana_max = min(120, len(r) - 12)
    ventana = 24 if ventana_max == 24 else c1.slider("Ventana móvil de estimación", 24, ventana_max, min(60, ventana_max))
    conf_bt = c2.select_slider("Confianza", options=[0.90, 0.95, 0.99], value=0.95, format_func=lambda v: f"{v:.0%}")
    with st.spinner("Ejecutando backtesting…"):
        bt, resumen = rolling_var_backtest(
            r, conf_bt, res["v0"], posicion, ventana, n=n_sub, method=metodo,
            valores_previos=exposicion * data["tipo_cambio"].iloc[:-1].to_numpy(),
            taylor_order=orden,
        )
    st.caption("Cada pérdida se valora al tipo de cambio conocido al inicio del periodo.")
    st.dataframe(resumen.style.format({"esperadas": "{:.2f}", "tasa_obs_%": "{:.2f}", "LR_POF": "{:.3f}", "p_valor": "{:.4f}", "VaR_medio": "{:,.2f}"}),
                 hide_index=True, width="stretch")
    fechas = data["fecha"].iloc[1:].reset_index(drop=True).iloc[bt["t"]].to_numpy()
    modelo_sel = st.selectbox("Modelo a graficar", list(resumen["modelo"]))
    fig = go.Figure()
    exc = bt["perdida_real"] > bt[modelo_sel]
    fig.add_bar(x=fechas, y=bt["perdida_real"], marker_color=np.where(exc, ROJO, "#9fb3c8"), name="Pérdida realizada")
    fig.add_scatter(x=fechas, y=bt[modelo_sel], name=f"VaR {modelo_sel}", line=dict(color=AZUL))
    st.plotly_chart(layout(fig, 340, "S/"), width="stretch")
    st.caption("Prueba de Kupiec (POF): H0 = la tasa de excepciones coincide con 1 − c. p-valor > 0.05 → el modelo no se rechaza.")
    csv_button(resumen, "backtesting_kupiec")
    png_button(plots.fig_backtest(fechas, bt, [modelo_sel]), "backtesting")

elif modulo == "Reportes":
    st.title("Reportes y exportación")
    rk = res["riesgo"]
    resumen = {
        "periodo": [data["fecha"].iloc[0].date().isoformat(), data["fecha"].iloc[-1].date().isoformat()],
        "frecuencia": reporte["frecuencia"],
        "tipo_cambio_actual": res["s0"], "exposicion_usd": exposicion, "posicion": posicion, "valor_soles": res["v0"],
        "confianza": confianza, "distribucion": distribucion, "metodo_integracion": metodo, "n": n_sub,
        "orden_taylor": orden, "factor_volatilidad": shock, "VaR": rk["VaR"], "CVaR": rk["CVaR"],
        "prob_perdida": rk["prob_perdida"], "volatilidad_anual": res["volatilidad"]["anual"],
        "ar1": {"a": res["ar1"]["a"], "phi": res["ar1"]["phi"], "sigma": res["ar1"]["sigma"]},
    }
    st.json(resumen)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("resumen.json", json.dumps(resumen, indent=2, ensure_ascii=False, default=float))
        z.writestr("serie_procesada.csv", data.to_csv(index=False))
        z.writestr("taylor_errores.csv", res["taylor"].to_csv(index=False))
        z.writestr("taylor_perdidas.csv", res["taylor_perdidas"].to_csv(index=False))
        z.writestr("integracion_convergencia.csv", integration_vs_reference(r.mean(), r.std(ddof=1)).to_csv(index=False))
        if distribucion == "t-Student":
            cortes = pd.DataFrame(student_cutoff_sensitivity(res["densidad"], confianza, res["v0"], posicion))
            z.writestr("sensibilidad_corte_student.csv", cortes.to_csv(index=False))
        k = int(round(len(data) * 0.8))
        t = np.arange(len(data), dtype=float)
        trend = fit_polynomial(t[:k], data["tipo_cambio"].to_numpy()[:k], 1)
        z.writestr("fig_serie.png", plots.to_png(plots.fig_serie(data["fecha"], data["tipo_cambio"], trend.predict(t), k)))
        z.writestr("fig_taylor.png", plots.to_png(plots.fig_taylor_errores(res["taylor"])))
        z.writestr("fig_distribucion.png", plots.to_png(plots.fig_distribucion(r, [res["densidad"]], rk["r_critico"],
                                                                                "derecha" if posicion == PASIVO else "izquierda")))
        z.writestr("fig_convergencia.png", plots.to_png(plots.fig_convergencia(integration_vs_reference(r.mean(), r.std(ddof=1)))))
    st.download_button("Descargar reporte completo (ZIP)", buf.getvalue(), file_name="riskanalytics_reporte.zip",
                       mime="application/zip", width="stretch", type="primary")
