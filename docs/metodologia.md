# Metodología de reproducción

1. Cargar la serie mensual PN01207PM. Verificar el CSV original contra el JSON oficial y hacer el cruce por fecha.
2. Limpiar observaciones inválidas y calcular variación simple y rendimiento logarítmico. Medir error y cota de Taylor sobre la muestra.
3. Entrenar enero de 2010 a junio de 2023. Evaluar julio de 2023 a octubre de 2026. Ajustar el AR(1) condicional del caso base hasta el último origen disponible.
4. Calcular riesgo de la deuda y del ahorro con Normal, Student truncada, KDE y referencia histórica. Para el caso principal usar US$ 100 000, 95 %, Simpson 1/3, n = 400 y Taylor de orden 3.
5. Comparar integración con erf y con cuantil Student condicionado al intervalo. Evaluar backtesting de 60 meses móviles y valoración al origen.
6. Registrar escenarios de estrés con volatilidad multiplicada por 1, 1.5, 2 y 3. Generar tablas y gráficos con `python scripts/run_experiments.py`.

El [modelo matemático](MODELO_MATEMATICO.md) explica el flujo, los supuestos, las colas y los límites de interpretación.
