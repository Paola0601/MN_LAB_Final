import math

import numpy as np
import pytest
from scipy import integrate as sint
from scipy import stats

from src.distributions import kde_density, normal_density, student_t_density
from src.integration import integrate, simpson13, simpson38, trapezoid
from src.linalg import SingularMatrixError, gauss_partial_pivot, residual_norm
from src.regression import fit_ar1, fit_polynomial, regression_metrics
from src.risk_metrics import ACTIVO, PASIVO, bisection_quantile, historical_risk, numeric_cdf, parametric_risk
from src.taylor import lagrange_bound_log1p, taylor_expm1, taylor_log1p
from src.validation import kupiec_pof, normal_tail_reference


def test_gauss_resuelve_sistema():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6)) + 6 * np.eye(6)
    b = rng.normal(size=6)
    x = gauss_partial_pivot(A, b)
    assert residual_norm(A, x, b) < 1e-12
    assert np.allclose(x, np.linalg.solve(A, b))


def test_gauss_requiere_pivoteo():
    A = [[0.0, 1.0], [1.0, 1.0]]
    assert np.allclose(gauss_partial_pivot(A, [1.0, 2.0]), [1.0, 1.0])


def test_gauss_detecta_singular():
    with pytest.raises(SingularMatrixError):
        gauss_partial_pivot([[1, 2], [2, 4]], [1, 2])


def test_gauss_hilbert_mal_condicionada():
    n = 6
    H = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)])
    x_true = np.ones(n)
    x = gauss_partial_pivot(H, H @ x_true)
    assert residual_norm(H, x, H @ x_true) < 1e-10
    assert np.max(np.abs(x - x_true)) < 1e-4


@pytest.mark.parametrize("x", [0.1, -0.05, 0.01, 0.3])
def test_taylor_log_converge(x):
    errs = [abs(taylor_log1p(x, n) - math.log1p(x)) for n in range(1, 7)]
    assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:]))
    for n, e in enumerate(errs, start=1):
        assert e <= lagrange_bound_log1p(x, n) + 1e-18


def test_taylor_ejemplo_10_por_ciento():
    assert abs(taylor_log1p(0.10, 3) - 0.0953333) < 1e-6
    assert abs(math.log1p(0.10) - taylor_log1p(0.10, 3)) == pytest.approx(2.315e-5, rel=1e-3)


def test_taylor_dominio():
    with pytest.raises(ValueError):
        taylor_log1p(1.2, 3)
    with pytest.raises(ValueError):
        taylor_log1p(0.1, 0)


def test_taylor_expm1():
    assert taylor_expm1(0.02, 8) == pytest.approx(math.expm1(0.02), abs=1e-15)


def test_regresion_recupera_polinomio():
    x = np.linspace(0, 10, 50)
    y = 2 - 0.5 * x + 0.1 * x ** 2
    m = fit_polynomial(x, y, 2)
    assert np.allclose(m.predict(x), y, atol=1e-9)
    assert np.allclose(np.polyval(np.polyfit(x, y, 2), x), m.predict(x), atol=1e-9)


def test_regresion_metricas():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1


def test_regresion_datos_insuficientes():
    with pytest.raises(ValueError):
        fit_polynomial([1, 2], [1, 2], 2)


def test_ar1_recupera_parametros():
    rng = np.random.default_rng(1)
    r = np.zeros(5000)
    for t in range(1, len(r)):
        r[t] = 0.001 + 0.3 * r[t - 1] + rng.normal(0, 0.01)
    ar = fit_ar1(r)
    assert ar["phi"] == pytest.approx(0.3, abs=0.04)
    assert ar["sigma"] == pytest.approx(0.01, rel=0.05)


def test_integracion_polinomios_exactos():
    f = lambda x: x ** 3 - 2 * x + 1
    exact = 0.25 * 16 - 4 + 2
    assert simpson13(f, 0, 2, 2) == pytest.approx(exact, abs=1e-12)
    assert simpson38(f, 0, 2, 3) == pytest.approx(exact, abs=1e-12)
    assert trapezoid(lambda x: 3 * x + 1, 0, 2, 1) == pytest.approx(8.0)


def test_orden_convergencia():
    f = np.exp
    exact = math.e - 1
    e1 = abs(trapezoid(f, 0, 1, 32) - exact)
    e2 = abs(trapezoid(f, 0, 1, 64) - exact)
    assert math.log2(e1 / e2) == pytest.approx(2, abs=0.05)
    s1 = abs(simpson13(f, 0, 1, 16) - exact)
    s2 = abs(simpson13(f, 0, 1, 32) - exact)
    assert math.log2(s1 / s2) == pytest.approx(4, abs=0.1)


def test_integracion_validaciones():
    with pytest.raises(ValueError):
        simpson13(np.exp, 0, 1, 3)
    with pytest.raises(ValueError):
        trapezoid(np.exp, 1, 0, 4)
    assert integrate(np.exp, 0, 1, 5, "Simpson 1/3") == pytest.approx(math.e - 1, abs=1e-5)


def test_densidades_integran_uno():
    for d in (normal_density(0.001, 0.013), student_t_density(0.0, 0.013, 5.0),
              kde_density(np.random.default_rng(2).normal(0, 0.01, 200))):
        assert numeric_cdf(d, d.hi, 2000) == pytest.approx(1.0, abs=1e-6)


def test_t_student_contra_scipy():
    d = student_t_density(0.0, 0.02, 6.0)
    s = 0.02 * math.sqrt(4 / 6)
    assert numeric_cdf(d, 0.03, 4000) == pytest.approx(stats.t.cdf(0.03 / s, 6), abs=1e-6)


@pytest.mark.parametrize("posicion", [PASIVO, ACTIVO])
def test_sensibilidad_student_contra_referencia(posicion):
    from src.risk_metrics import student_cutoff_sensitivity

    mu, sigma, nu, value = 0.002, 0.03, 5.0, 100_000.0
    d = student_t_density(mu, sigma, nu)
    reference = stats.t(nu, loc=mu, scale=sigma * math.sqrt((nu - 2) / nu))
    rows = student_cutoff_sensitivity(d, 0.95, value, posicion)
    assert [row["k_sigma"] for row in rows] == [10, 20, 30, 60]
    assert rows[0]["CVaR"] < rows[-1]["CVaR"]
    for row in rows:
        a, b = row["r_inferior"], row["r_superior"]
        mass = reference.cdf(b) - reference.cdf(a)
        alpha = 0.95 if posicion == PASIVO else 0.05
        q = reference.ppf(reference.cdf(a) + alpha * mass)
        lo, hi, sign = (q, b, 1) if posicion == PASIVO else (a, q, -1)
        tail, _ = sint.quad(lambda x: sign * value * math.expm1(x) * reference.pdf(x), lo, hi)
        assert row["masa_total"] == pytest.approx(mass, abs=1e-7)
        assert row["VaR"] == pytest.approx(sign * value * math.expm1(q), abs=0.005)
        assert row["CVaR"] == pytest.approx(tail / (0.05 * mass), abs=0.005)


def test_cuantil_normal_contra_referencia():
    d = normal_density(0.001, 0.013)
    q = bisection_quantile(d, 0.95)
    assert q == pytest.approx(stats.norm.ppf(0.95, 0.001, 0.013), abs=1e-7)


def test_cvar_normal_contra_forma_cerrada():
    mu, s, c, v = 0.001, 0.013, 0.95, 344_205.0
    d = normal_density(mu, s)
    for pos in (PASIVO, ACTIVO):
        out = parametric_risk(d, c, v, pos, n=800)
        ref = normal_tail_reference(mu, s, out["r_critico"], v, pos, c)
        assert out["CVaR"] == pytest.approx(ref, rel=1e-6)
        assert out["CVaR"] > out["VaR"] > 0


def test_cvar_contra_scipy_quad():
    d = student_t_density(0.0, 0.013, 5.0)
    out = parametric_risk(d, 0.99, 1.0, PASIVO, n=2000)
    ref, _ = sint.quad(lambda r: math.expm1(r) * float(d.pdf(r)), out["r_critico"], d.hi)
    assert out["CVaR"] == pytest.approx(ref / 0.01, rel=1e-5)


def test_riesgo_validaciones():
    d = normal_density(0, 0.01)
    with pytest.raises(ValueError):
        parametric_risk(d, 1.2, 1000)
    with pytest.raises(ValueError):
        parametric_risk(d, 0.95, -5)
    with pytest.raises(ValueError):
        parametric_risk(d, 0.95, float("inf"))
    with pytest.raises(ValueError, match="monotonía"):
        parametric_risk(normal_density(0, 0.2), 0.95, 1000, taylor_order=2)


def test_riesgo_normaliza_soporte_y_promedia_cola():
    from src.distributions import Density

    d = Density("Uniforme", lambda x: np.full_like(x, 0.2), -1.0, 1.0, {})
    riesgo = parametric_risk(d, 0.95, 100, taylor_order=1)
    assert riesgo["masa_total"] == pytest.approx(0.4)
    assert riesgo["prob_perdida"] == pytest.approx(0.5)
    assert riesgo["r_critico"] == pytest.approx(0.9)
    assert riesgo["VaR"] == pytest.approx(90)
    assert riesgo["CVaR"] == pytest.approx(95)


def test_historico_simple():
    r = np.linspace(-0.05, 0.05, 101)
    h = historical_risk(r, 0.95, 1000.0, PASIVO)
    assert h["VaR"] == pytest.approx(1000 * math.expm1(0.045), rel=1e-6)


def test_kupiec():
    k = kupiec_pof(7, 141, 0.95)
    assert k["p_valor"] > 0.9
    assert kupiec_pof(20, 141, 0.95)["resultado"] == "Se rechaza"
    assert stats.chi2.sf(kupiec_pof(13, 141, 0.95)["LR_POF"], 1) == pytest.approx(kupiec_pof(13, 141, 0.95)["p_valor"])
