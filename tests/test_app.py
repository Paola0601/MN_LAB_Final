from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize("modulo", [
    "Resumen", "Datos", "Taylor", "Regresión", "Integración",
    "Riesgo y escenarios", "Validación", "Reportes",
])
def test_modulo_con_datos_incluidos(modulo):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.radio[0].set_value(modulo).run()
    assert not app.exception
    assert not app.error
    if modulo == "Riesgo y escenarios":
        assert any(title.value == "Sensibilidad al corte de Student" for title in app.subheader)


def test_validacion_con_rango_corto():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.radio[0].set_value("Validación")
    next(s for s in app.slider if s.label == "Rango").set_value(
        (date(2020, 1, 1), date(2022, 1, 1))
    )
    app.run()
    assert not app.exception
    assert any("37 observaciones" in message.value for message in app.info)
