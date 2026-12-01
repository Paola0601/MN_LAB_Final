# Fuentes de datos

| Archivo | Serie y procedencia declarada | Periodo y unidad |
|---|---|---|
| `data/raw/bcrp_PN01207PM_oficial.json` | Respuesta directa de BCRPData, PN01207PM, interbancario promedio del periodo | Enero 2010 a octubre 2026, mensual, S/ por US$ |
| `data/raw/bcrp_PN01207PM_mensual_2010_2026.csv` | CSV original del proyecto, derivado según la documentación inicial de `leonardovelasquez14-DETG/peru-macro-nowcast`, columna `tipo_cambio` de `data/raw/macro_peru_raw.csv` | Mismo periodo y unidad |
| `data/raw/verificacion_fuente2_2010_2025.csv` | Copia auxiliar atribuida a `jbbzz253/analisis-macroeconomico-peru-bcrp` | 192 meses de 2010 a 2025, S/ por US$ |
| `data/raw/verificacion_PN01206PM_venta_2014_2024.csv` | Copia auxiliar atribuida a `jairtarrilloecon/bcrp-exchange-rate-dashboard`, serie PN01206PM de venta | 132 meses de 2014 a 2024, S/ por US$ |

Se descargó el [JSON público de PN01207PM](https://estadisticas.bcrp.gob.pe/estadisticas/series/api/PN01207PM/json/2010-1/2026-10). La [ficha de BCRPData](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01207PM) confirma definición y unidad. SHA-256 del JSON archivado: `A0421883DBD2CD702147B320E8A45175F12F838D9892B9157CB88E56ED5992C2`.

El cotejo uno a uno, disponible en `results/cotejo_bcrp.csv`, encontró las 202 fechas en ambas fuentes. La diferencia absoluta máxima fue 0.00000047619048 S/ por US$. El CSV original redondeado a seis decimales se mantiene como entrada para preservar la reproducibilidad histórica. Las copias de terceros presentaron diferencias relativas máximas de 0.0610 % y 0.0897 %, respectivamente. Son comprobaciones auxiliares. La serie de venta tiene una definición distinta y las atribuciones de los repositorios terceros proceden de la documentación inicial.

## Calidad y transformaciones

| Control sobre el CSV principal | Resultado reproducido |
|---|---:|
| Registros válidos | 202 de 202 |
| Fechas inválidas, duplicadas o meses ausentes | 0 |
| Valores faltantes, infinitos o no positivos | 0 |
| Rendimientos mensuales calculados | 201 |

El lector interpreta fechas y valores, y la limpieza ordena la serie, conserva el último duplicado de cada fecha y elimina registros inválidos. No hubo descartes en el caso base. Se calcula la variación simple entre observaciones sucesivas y luego su logaritmo. La primera fila carece de rendimiento. El experimento escribe estos resultados en `data/processed/serie_procesada.csv`. Se preservaron los tres CSV originales. Los escenarios de estrés ajustan un parámetro del modelo y no añaden registros históricos.

La aplicación acepta también series diarias del BCRP y un CSV del usuario. Los resultados de esta investigación corresponden a PN01207PM mensual. Cuando otra serie mensual tenga huecos, la interfaz advierte que algunos rendimientos abarcan varios meses.
