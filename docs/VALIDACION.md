# Validación

La versión original pasó 36 pruebas. El Resumen original abrió con AppTest sin errores. La suite revisada pasó **51 pruebas** con Python 3.13.13, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, Streamlit 1.67.0 y pytest 9.2.0. El servidor local respondió HTTP 200 en la ruta de salud. Se compararon por SHA-256 14 CSV entre dos ejecuciones consecutivas y fueron idénticos.

| Área | Validación ejecutada |
|---|---|
| Taylor | Comparación con log1p y expm1, órdenes 1–4, cota de Lagrange, dominio y monotonía del mapeo |
| Regresión | Sistemas de solución conocida, pivote cero, singularidad, Hilbert, polyfit y evaluación cronológica |
| Integración | Polinomios conocidos, convergencia con exponencial, CDF normal cerrada y cuantiles frente a SciPy |
| Riesgo | CVaR normal cerrado, referencia SciPy para cola Student y caso uniforme con masa 0.4 y CVaR esperado 95 |
| Datos | Cotejo oficial completo, CSV inválido, duplicados, infinito, huecos y prueba del flujo con 20 % de observaciones retiradas |
| Backtesting | Ventana móvil, valoración al origen y prueba que altera el último rendimiento sin modificar el VaR emitido |
| GUI | Ocho módulos con datos incluidos y mensaje controlado de backtesting para un rango de análisis corto |

Las 36 pruebas originales pasaron también con los primeros cambios del motor. El entorno aislado de Windows bloqueó el socket de bucle invertido de AppTest. La validación de la interfaz y del servidor se ejecutó con acceso local habilitado.

## Indicadores del experimento

| Comparación | Resultado |
|---|---|
| Taylor cúbico del logaritmo | Error absoluto medio de aproximadamente 2.8 × 10⁻⁸ en 201 variaciones |
| VaR Student 99 %, Taylor 3 frente a expm1 | Error de S/ 0.02352 |
| Integración normal a n = 256 | Trapecio, 5.165 × 10⁻⁶. Simpson 1/3, 2.241 × 10⁻⁹ |
| Cuantil Student a n = 400 frente a referencia truncada | Trapecio, 1.120 × 10⁻⁵. Simpson 1/3, 4.457 × 10⁻⁹ |
| Pronóstico de tipo de cambio en 40 meses de prueba | AR(1) MAE 0.04147, RMSE 0.05320, R² 0.8903. Paseo aleatorio MAE 0.04013, RMSE 0.05097, R² 0.8993 |
| Cobertura Student de deuda | 13 excepciones a 95 % (p = 0.0386), 4 a 99 % (p = 0.0732), sobre 141 |
| Tiempo de una ejecución reproducida | Motor completo ≈ 5.9 ms, generación del experimento ≈ 8.0 s en este equipo |

El orden observado de integración tiende a 2 y 4. Las reglas cuestan O(n) evaluaciones de densidad con n subintervalos. El cuantil repite esa cuadratura hasta que la bisección alcanza su tolerancia. Los tiempos del JSON corresponden a una ejecución y varían por equipo. Los resultados de convergencia y riesgo comparan precisión a igual n. La prueba de sensibilidad al corte verifica masa, cuantil y CVaR de la deuda y el ahorro contra SciPy en cada soporte. El caso base de deuda al 95 % produjo CVaR entre S/ 11 061.70 y S/ 11 062.10 al pasar de 10 a 60 desviaciones. Al duplicar n, el cambio fue inferior a S/ 0.0001 en cada corte. Véase [tabla de sensibilidad](../results/tabla_sensibilidad_corte_student.csv). Para mallas gruesas, el cuantil Student puede variar de modo irregular. Los resultados para n = 20 y n = 50 son demostraciones de submuestreo, con n = 400 como configuración por defecto.

La prueba del 20 % de faltantes verifica continuidad operativa. La muestra recortada introduce rendimientos que pueden abarcar más de un mes y carece de un horizonte mensual homogéneo. El caso base verificado tiene cero meses ausentes.

## Evidencia

- [Salida de pytest](evidencia_pruebas.txt)
- [Comprobación de arranque](evidencia_servidor.txt)
- [Comprobación de reproducibilidad](evidencia_reproducibilidad.txt)
- [Resumen del experimento](../results/resumen.json)
- [Cotejo de las observaciones](../results/cotejo_bcrp.csv)
- [Fuentes de datos y calidad](FUENTES_DATOS.md)
