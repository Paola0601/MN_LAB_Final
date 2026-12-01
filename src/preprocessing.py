"""Preprocesamiento: limpieza, ordenamiento, detección de faltantes y rendimientos."""

from __future__ import annotations

import numpy as np
import pandas as pd


def infer_frequency(fechas: pd.Series) -> tuple[str, int]:
    """Infiere la frecuencia ('Diaria' o 'Mensual') y los periodos por año."""
    d = pd.Series(fechas).sort_values().diff().dt.days.median()
    if d is not None and d >= 25:
        return "Mensual", 12
    return "Diaria", 252


def clean_series(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Limpia la serie: elimina fechas inválidas, duplicados, 'n.d.' y valores no positivos.

    Retorna el DataFrame limpio y un reporte de calidad de datos.
    """
    rep = {"registros_originales": int(len(df))}
    out = df.copy()
    out["fecha"] = pd.to_datetime(out["fecha"], errors="coerce")
    rep["fechas_invalidas"] = int(out["fecha"].isna().sum())
    out = out.dropna(subset=["fecha"])
    rep["duplicados"] = int(out.duplicated("fecha").sum())
    out = out.drop_duplicates("fecha", keep="last").sort_values("fecha")
    out["tipo_cambio"] = pd.to_numeric(out["tipo_cambio"], errors="coerce")
    rep["sin_dato_nd"] = int(out["tipo_cambio"].isna().sum())
    rep["infinitos"] = int(np.isinf(out["tipo_cambio"]).sum())
    rep["no_positivos"] = int((out["tipo_cambio"] <= 0).sum())
    out = out[np.isfinite(out["tipo_cambio"]) & (out["tipo_cambio"] > 0)].reset_index(drop=True)
    rep["registros_validos"] = int(len(out))
    if len(out) < 12:
        raise ValueError("Se requieren al menos 12 observaciones válidas tras la limpieza.")
    rep["frecuencia"], rep["periodos_por_anio"] = infer_frequency(out["fecha"])
    if rep["frecuencia"] == "Mensual":
        meses = out["fecha"].dt.to_period("M").astype("int64")
        if meses.duplicated().any():
            raise ValueError("Una serie mensual requiere una sola observación por mes.")
        rep["meses_sin_registro"] = int(meses.iloc[-1] - meses.iloc[0] + 1 - len(meses))
    rep["fecha_inicio"] = out["fecha"].min().date().isoformat()
    rep["fecha_fin"] = out["fecha"].max().date().isoformat()
    return out, rep


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega variación relativa x_t = S_t/S_{t-1} - 1 y rendimiento logarítmico r_t = ln(1 + x_t)."""
    out = df.copy()
    s = out["tipo_cambio"].to_numpy()
    x = np.r_[np.nan, s[1:] / s[:-1] - 1]
    out["variacion"] = x
    out["rend_log"] = np.log1p(x)
    return out


def filter_dates(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Filtra la serie por rango de fechas (inclusive)."""
    out = df
    if start is not None:
        out = out[out["fecha"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["fecha"] <= pd.Timestamp(end)]
    return out.reset_index(drop=True)


def chronological_split(df: pd.DataFrame, frac_train: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separación cronológica entrenamiento/prueba (sin mezclar el orden temporal)."""
    if not 0.5 <= frac_train < 1:
        raise ValueError("La fracción de entrenamiento debe estar en [0.5, 1).")
    k = int(round(len(df) * frac_train))
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)
