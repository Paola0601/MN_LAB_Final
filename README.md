# RiskAnalytics Perú

Análisis de riesgo cambiario USD/PEN para una deuda o un ahorro fijo en dólares. Trabajo final de Métodos Numéricos, versión D, Universidad Nacional de San Agustín de Arequipa.

**Integrantes** Brigitte Noelia Mengoa Valeriano y Paola Adamari Mayta Quispe.

## Objetivo y métodos

Estimar el riesgo de pérdida en soles a un periodo y medir la precisión de los procedimientos numéricos. Se calculan variaciones entre promedios mensuales de la serie PN01207PM y sus rendimientos logarítmicos. El AR(1) ajustado por mínimos cuadrados entrega la media y volatilidad condicionales. Taylor aproxima la función de pérdida en soles. Trapecio y Simpson integran la densidad y el producto pérdida por densidad para obtener probabilidad de pérdida, VaR y CVaR.

La aproximación de Taylor del logaritmo se evalúa frente a rendimientos exactos. Gauss con pivoteo resuelve el ajuste. SciPy y polyfit se usan como referencias en los experimentos y la comparación en la GUI.

## Instalación y ejecución

Desde la carpeta del proyecto, con Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

En Linux o macOS, usa `.venv/bin/python` en los dos últimos comandos. La GUI normalmente abre en `http://localhost:8501`. Incluye el dataset mensual para trabajar sin conexión. Los módulos muestran resumen, datos, Taylor, regresión, integración, escenarios, backtesting y exportación.

## Reproducción

Con el mismo Python del entorno virtual:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/run_experiments.py
```

El script relee los originales de `data/raw/` y genera la serie procesada, el cotejo por fecha, CSV, figuras y JSON. Las figuras experimentales están en `results/figures/`.

| Carpeta o archivo | Función |
|---|---|
| `app.py` | Interfaz Streamlit y exportaciones |
| `src/` | Carga, limpieza, álgebra lineal, Taylor, regresión, densidades, integrales y validación |
| `scripts/run_experiments.py` | Ejecución reproducible del caso de estudio |
| `tests/` | Pruebas matemáticas, datos, pipeline e interfaz |
| `data/raw/` y `data/processed/` | Datos originales, copia oficial y serie derivada |
| `results/` | Evidencia cuantitativa, visualizaciones y resumen |
| `docs/` | Procedencia, modelo matemático e informe de calidad |

## Datos y resultados

La serie PN01207PM registra el promedio interbancario mensual en S/ por US$. El CSV de enero de 2010 a octubre de 2026 se cotejó contra la API del BCRP. Coinciden las 202 fechas y la máxima diferencia absoluta es 0.0000004762 S/ por US$. Véase [Fuentes de datos](docs/FUENTES_DATOS.md).

| Indicador reproducido | Resultado |
|---|---:|
| VaR 95 % de una deuda de US$ 100 000, Student truncada | S/ 8 600.10 |
| CVaR 95 % del mismo modelo | S/ 11 062.07 |
| Probabilidad de pérdida bajo el modelo | 63.13 % |
| RMSE de AR(1) / paseo aleatorio en prueba | 0.05320 / 0.05097 S/ por US$ |
| Excepciones Student 95 % / 99 % | 13 / 4 de 141 |

El caso de estudio usa el promedio mensual. La interpretación de un periodo cambia con huecos o frecuencias distintas. El CVaR de Student depende del soporte finito. Kupiec evalúa cobertura con potencia limitada ante eventos raros. Los escenarios de volatilidad representan supuestos hipotéticos. En Riesgo y escenarios, la sensibilidad al corte Student mantiene fijo el ajuste y compara varios soportes mediante Simpson 1/3 con dos mallas por corte. Véanse el [modelo matemático](docs/MODELO_MATEMATICO.md) y la [validación](docs/VALIDACION.md).

Licencia MIT.
