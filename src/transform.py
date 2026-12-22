"""Transformação e cálculo de indicadores agrometeorológicos."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_agro_indicators(df_clima: pd.DataFrame) -> pd.DataFrame:
    """Calcula temperatura média, balanço hídrico (Chuva - ET0) e Graus-Dia (GDD base 10°C)."""
    if df_clima.empty:
        return df_clima.copy()

    df = df_clima.copy()
    for col in ("temp_max_c", "temp_min_c", "precipitacao_mm", "et0_mm"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["precipitacao_mm"] = df["precipitacao_mm"].fillna(0.0).clip(lower=0.0)
    df["et0_mm"] = df["et0_mm"].fillna(0.0).clip(lower=0.0)

    df["temp_media_c"] = ((df["temp_max_c"] + df["temp_min_c"]) / 2.0).round(2)
    df["balanco_hidrico_mm"] = (df["precipitacao_mm"] - df["et0_mm"]).round(2)
    # Graus-Dia Acumulados (GDD) com temperatura base de 10°C para culturas de verão
    df["gdd_base10"] = np.maximum(df["temp_media_c"] - 10.0, 0.0).round(2)

    df = df.dropna(subset=["codigo_ibge", "data"]).drop_duplicates(
        subset=["codigo_ibge", "data"], keep="last"
    )
    return df


def summarize_water_stress(df_clima: pd.DataFrame) -> pd.DataFrame:
    """Agrega déficit hídrico e dias secos consecutivos/totais por município."""
    if df_clima.empty:
        return pd.DataFrame()

    df = df_clima.copy()
    df["dia_seco"] = (df["precipitacao_mm"] < 1.0).astype(int)
    df["deficit_dia"] = (df["balanco_hidrico_mm"] < 0.0).astype(int)

    summary = (
        df.groupby("codigo_ibge", as_index=False)
        .agg(
            dias_monitorados=("data", "count"),
            chuva_total_mm=("precipitacao_mm", "sum"),
            et0_total_mm=("et0_mm", "sum"),
            balanco_total_mm=("balanco_hidrico_mm", "sum"),
            gdd_total=("gdd_base10", "sum"),
            dias_secos=("dia_seco", "sum"),
            dias_deficit=("deficit_dia", "sum"),
        )
    )
    for col in ("chuva_total_mm", "et0_total_mm", "balanco_total_mm", "gdd_total"):
        summary[col] = summary[col].round(1)
    return summary
