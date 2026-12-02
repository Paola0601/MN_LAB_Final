# Reporte QA

Consultar la [validación ejecutada](VALIDACION.md) y los [controles de calidad de la serie](FUENTES_DATOS.md).

| Incidencia inicial | Severidad | Estado |
|---|---|---|
| Confusión entre Student sin truncar y su versión de soporte finito | Alta | Corregido en motor, GUI, artículo y metodología |
| Valoración histórica con el último tipo de cambio de la muestra | Alta | Corregido y probado por origen |
| Evidencia indirecta del CSV principal | Alta | Cotejo de 202 meses con la respuesta oficial |
| Rango corto rompe el selector de backtesting | Media | Mensaje controlado y prueba de interfaz |
| Reporte JSON con NaN no estándar | Media | Exportación estricta con null |
| Malla gruesa submuestrea Student | Media | Mínimo del selector aumentado a 200 y diagnóstico de masa en el Resumen |
| Discontinuidad temporal después de eliminar datos | Media | Se señala en la GUI para series mensuales. Queda la restricción del horizonte |
