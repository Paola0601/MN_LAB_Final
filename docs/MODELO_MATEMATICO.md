# Modelo matemático

## Pregunta y objetivos

¿Cómo estimar y contrastar fuera de muestra la pérdida mensual en soles asociada a una deuda o un ahorro fijo en dólares? El objetivo es estimar la distribución condicional de pérdidas USD/PEN con datos mensuales verificados y cuantificar el error numérico. Los objetivos específicos son (1) medir el error de Taylor en rendimientos y pérdidas, (2) estimar media y dispersión con AR(1) y evaluar su pronóstico frente al paseo aleatorio, (3) integrar las densidades para obtener probabilidad de pérdida, VaR y CVaR, y (4) contrastar cobertura histórica y exponer los cálculos en la GUI.

```mermaid
flowchart LR
    A["BCRP · promedio mensual USD/PEN"] --> B["Limpiar y calcular r = ln(1+x)"]
    B --> C["AR(1) por mínimos cuadrados"]
    B --> X["Taylor de ln(1+x) · medir error"]
    C --> D["Densidad condicional f(r)"]
    D --> F["Cuadratura y bisección"]
    E["Exposición y posición · Taylor de exp(r)−1"] --> F
    F --> G["Probabilidad de pérdida · VaR · CVaR"]
    G --> H["Backtesting móvil · GUI y exportación"]
```

## Taylor

Para el promedio mensual $S_t$ en soles por dólar, $x_t=S_t/S_{t-1}-1$ y $r_t=\ln(1+x_t)$. El polinomio en cero, $P_m(x)=\sum_{k=1}^m(-1)^{k+1}x^k/k$, converge en $|x|<1$. Allí el resto está acotado por $|x|^{m+1}/[(m+1)(1-|x|)^{m+1}]$. Se usa el logaritmo exacto en el AR(1) y se reportan errores de $P_m$ para órdenes 1–4, excluyendo denominadores casi nulos del error relativo.

Para una exposición $E$ en USD, $V_t=ES_t$. La pérdida exacta para pasivo es $L(r)=V_t(e^r-1)$ y para activo tiene signo opuesto. El motor usa $\sum_{k=1}^m r^k/k!$ en la pérdida evaluada en el cuantil y en el integrando, con opción de comparar con la exponencial. El resto absoluto de la exponencial queda acotado por $e^{\max(0,r)}|r|^{m+1}/(m+1)!$, multiplicado por $V_t$ para expresarlo en soles. Un orden par puede perder monotonía en una cola izquierda muy extendida. El motor comprueba su derivada en el extremo inferior antes de transformar cuantiles.

## Regresión

La tendencia polinómica describe el nivel por fecha. La estandarización del tiempo mejora el condicionamiento de $X^\top X$. Se resuelven las ecuaciones normales por eliminación gaussiana con pivoteo parcial. El AR(1) ajusta $r_t=a+\phi r_{t-1}+\varepsilon_t$ y entrega $\hat\mu_{t+1}=\hat a+\hat\phi r_t$ y $\hat\sigma=\sqrt{\sum\hat\varepsilon^2/(M-2)}$, donde $M$ es el número de pares de rendimientos. El AR(1) usa como predictor el rendimiento anterior y como respuesta el actual. El motor estima la próxima distribución con el rango disponible. La evaluación 80/20 ajusta parámetros solo con el tramo inicial y predice a un paso con observaciones ya conocidas. Las tendencias fijas se extrapolan desde el corte. El paseo aleatorio usa el último precio observado. Se reportan MAE, RMSE, MAPE, R² y residuos en prueba.

## Cuadratura y riesgo

Los modelos condicionales son Normal, Student escalada y KDE gaussiano. Student usa grados de libertad estimados de la curtosis de residuos y limitados a 30. KDE suaviza los residuos desplazados por $\hat\mu$. El escenario de estrés multiplica la dispersión de las innovaciones. Normal se integra en $\hat\mu\pm12\hat\sigma$ y Student en $\hat\mu\pm30\hat\sigma$, con la dispersión del escenario. KDE extiende el mínimo y máximo de los centros ocho anchos de banda.

Sea $Z=\int_a^b f(r)\,dr$ y $F(x)=Z^{-1}\int_a^x f(r)\,dr$ dentro del soporte. Fuera de él, $F$ es 0 o 1. En un pasivo, $P(L>0)=1-F(0)$ y el cuantil de rendimiento $r^*$ satisface $F(r^*)=c$. En un activo, $P(L>0)=F(0)$ y $F(r^*)=1-c$. La bisección aproxima $r^*$. El VaR es $L(r^*)$ y el CVaR computado es $\int_C Lf / \int_C f$, donde $C$ es la cola desfavorable del soporte finito. La cuadratura de la cola se puede diagnosticar comparando su masa relativa con $1-c$. Trapecio tiene error global de orden $h^2$ y Simpson 1/3 y 3/8 orden $h^4$ para funciones suficientemente suaves. La referencia normal usa erf y la de Student utiliza el cuantil de SciPy condicionado al mismo soporte.

Con Student sin truncar, $f(r)$ decae como una potencia y la pérdida exacta de la deuda crece exponencialmente en la cola derecha. La esperanza de esa pérdida diverge. El CVaR de este proyecto depende del soporte finito elegido. La referencia histórica usa un percentil empírico y el promedio de pérdidas observadas al nivel del umbral o por encima de él.

### Sensibilidad al soporte de Student

Con los mismos parámetros estimados, se compara el intervalo $\hat\mu\pm k\hat\sigma$ para $k=10,20,30,60$, evaluando la pérdida exponencial. Simpson 1/3 usa inicialmente $40k$ subdivisiones, lo que conserva una malla de resolución inicial comparable en el soporte. Se vuelve a calcular con $80k$ y se exportan el resultado refinado y la diferencia. En la deuda base al 95 %, el CVaR cambia de S/ 11 061.70 a S/ 11 062.10, con un cambio menor que S/ 0.0001 al duplicar la malla en cada corte. El ejercicio cuantifica el efecto en estos intervalos finitos.

## Backtesting

En cada origen se usan 60 rendimientos anteriores y $V_{t-1}=ES_{t-1}$. Se compara el VaR estimado con Taylor de orden 3 con la pérdida realizada usando $e^{r_t}-1$. Kupiec contrasta la frecuencia de excepciones con $1-c$. La ausencia de rechazo tiene alcance limitado, en especial cuando se esperan pocas excepciones, y la prueba no evalúa independencia. Los resultados miden cambios entre promedios mensuales y son condicionales a la ventana, posición y modelo. GARCH/EWMA e independencia de excepciones quedan como extensiones del estudio.
