"""Carga de datos: API pública del BCRP (BCRPData) e importación de archivos CSV."""

from __future__ import annotations

import io
import json
import re
import urllib.request
from datetime import date

import pandas as pd

BCRP_URL = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{code}/json/{start}/{end}"

SERIES = {
    "PD04638PD": "Tipo de cambio interbancario venta (S/ por US$), diario",
    "PD04637PD": "Tipo de cambio interbancario compra (S/ por US$), diario",
    "PN01207PM": "Tipo de cambio interbancario promedio (S/ por US$), mensual",
    "PN01206PM": "Tipo de cambio interbancario venta (S/ por US$), mensual",
}

MESES = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7,
         "ago": 8, "sep": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12}


def parse_bcrp_period(name: str) -> pd.Timestamp:
    """Convierte etiquetas BCRP ('02.Ene.20', 'Ene.2010', '2010-01-01') a fecha."""
    s = name.strip()
    m = re.fullmatch(r"(\d{1,2})\.([A-Za-z]{3})\.(\d{2,4})", s)
    if m:
        d, mes, y = m.groups()
        y = int(y) + (2000 if len(y) == 2 else 0)
        return pd.Timestamp(year=y, month=MESES[mes.lower()], day=int(d))
    m = re.fullmatch(r"([A-Za-z]{3})\.(\d{4})", s)
    if m:
        mes, y = m.groups()
        return pd.Timestamp(year=int(y), month=MESES[mes.lower()], day=1)
    return pd.Timestamp(s)


def parse_bcrp_json(payload: dict) -> pd.DataFrame:
    """Transforma la respuesta JSON del BCRP en un DataFrame (fecha, tipo_cambio).

    Los valores 'n.d.' (sin dato) se conservan como NaN para el preprocesamiento.
    """
    rows = []
    for p in payload.get("periods", []):
        raw = p["values"][0] if p.get("values") else "n.d."
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = float("nan")
        rows.append({"fecha": parse_bcrp_period(p["name"]), "tipo_cambio": val})
    if not rows:
        raise ValueError("La respuesta del BCRP no contiene periodos.")
    return pd.DataFrame(rows)


def fetch_bcrp(code: str = "PD04638PD", start: str = "2020-01-01", end: str | None = None,
               timeout: int = 30) -> pd.DataFrame:
    """Descarga una serie del BCRP. Fechas 'AAAA-MM-DD' (diarias) o 'AAAA-MM' (mensuales)."""
    end = end or date.today().isoformat()
    if code.endswith("PM"):
        start, end = start[:7], end[:7]
    url = BCRP_URL.format(code=code, start=start, end=end)
    req = urllib.request.Request(url, headers={"User-Agent": "RiskAnalytics-Peru/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    return parse_bcrp_json(json.loads(text))


def load_csv(source) -> pd.DataFrame:
    """Lee un CSV con columnas de fecha y tipo de cambio (detecta nombres y separador).

    Acepta la exportación del BCRP o cualquier CSV con al menos dos columnas.
    """
    if hasattr(source, "read"):
        content = source.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8-sig", errors="replace")
        buf = io.StringIO(content)
    else:
        buf = source
    df = pd.read_csv(buf, sep=None, engine="python")
    if df.shape[1] < 2:
        raise ValueError("El CSV debe tener al menos dos columnas (fecha y valor).")
    cols = {c.lower().strip(): c for c in df.columns}
    fcol = next((cols[c] for c in cols if c in ("fecha", "date", "periodo", "period")), df.columns[0])
    vcol = next((cols[c] for c in cols if c in ("tipo_cambio", "valor", "value", "tc", "venta")), None)
    if vcol is None:
        num = [c for c in df.columns if c != fcol and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
        if not num:
            raise ValueError("No se encontró una columna numérica de tipo de cambio.")
        vcol = num[-1]
    fechas = []
    for v in df[fcol].astype(str):
        try:
            fechas.append(parse_bcrp_period(v))
        except Exception:
            fechas.append(pd.NaT)
    out = pd.DataFrame({"fecha": fechas, "tipo_cambio": pd.to_numeric(df[vcol], errors="coerce")})
    if out["fecha"].isna().all():
        raise ValueError("No se pudieron interpretar las fechas del archivo.")
    return out
