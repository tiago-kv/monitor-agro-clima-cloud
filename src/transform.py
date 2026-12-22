"""Transformação de indicadores agrometeorológicos, alertas 14d e features de safra."""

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
    df["gdd_base10"] = np.maximum(df["temp_media_c"] - 10.0, 0.0).round(2)

    df = df.dropna(subset=["codigo_ibge", "data"]).drop_duplicates(
        subset=["codigo_ibge", "data"], keep="last"
    )
    return df


def summarize_water_stress(df_clima: pd.DataFrame) -> pd.DataFrame:
    """Agrega déficit hídrico e dias secos por município."""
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


def classify_forecast_alerts_14d(df_forecast: pd.DataFrame) -> pd.DataFrame:
    """Gera tabela de alertas de déficit hídrico para os próximos 14 dias por município."""
    summary = summarize_water_stress(df_forecast)
    if summary.empty:
        return summary

    def _level(balanco: float) -> str:
        if balanco <= -30.0:
            return "ALTO"
        if balanco < 0.0:
            return "MODERADO"
        return "BAIXO"

    summary["nivel_alerta"] = summary["balanco_total_mm"].apply(_level)
    return summary


def build_safra_features(
    df_clima: pd.DataFrame,
    df_producao: pd.DataFrame,
    df_municipios: pd.DataFrame,
) -> pd.DataFrame:
    """Constrói tabela analítica de safra (janela Out-Mar) unida ao rendimento IBGE (kg/ha)."""
    if df_clima.empty or df_producao.empty:
        return pd.DataFrame()

    df = df_clima.copy()
    dt = pd.to_datetime(df["data"])
    df["mes"] = dt.dt.month
    # Safra de verão no Brasil: Out-Dez do ano (t-1) + Jan-Mar do ano (t) -> atribuída à colheita do ano t
    df["ano_safra"] = np.where(df["mes"] >= 10, dt.dt.year + 1, dt.dt.year)
    df_janela = df[df["mes"].isin([10, 11, 12, 1, 2, 3])].copy()

    df_janela["dia_seco"] = (df_janela["precipitacao_mm"] < 1.0).astype(int)
    df_janela["dia_calor_extremo"] = (df_janela["temp_max_c"] >= 32.0).astype(int)
    df_janela["deficit_diario_mm"] = np.minimum(df_janela["balanco_hidrico_mm"], 0.0).abs()

    agg = (
        df_janela.groupby(["codigo_ibge", "ano_safra"], as_index=False)
        .agg(
            dias_janela=("data", "count"),
            chuva_safra_mm=("precipitacao_mm", "sum"),
            et0_safra_mm=("et0_mm", "sum"),
            balanco_hidrico_safra_mm=("balanco_hidrico_mm", "sum"),
            deficit_acumulado_mm=("deficit_diario_mm", "sum"),
            dias_secos_safra=("dia_seco", "sum"),
            dias_calor_extremo=("dia_calor_extremo", "sum"),
            gdd_safra=("gdd_base10", "sum"),
            temp_media_safra=("temp_media_c", "mean"),
        )
        .rename(columns={"ano_safra": "ano"})
    )
    # Exige janela mínima de 90 dias para evitar safras parciais
    agg = agg[agg["dias_janela"] >= 90].copy()

    prod_clean = df_producao.dropna(subset=["rendimento_kg_ha"]).copy()
    merged = agg.merge(
        prod_clean[["codigo_ibge", "ano", "rendimento_kg_ha", "quantidade_toneladas"]],
        on=["codigo_ibge", "ano"],
        how="inner",
    )
    if not df_municipios.empty:
        merged = merged.merge(
            df_municipios[["codigo_ibge", "nome", "uf", "latitude", "longitude"]],
            on="codigo_ibge",
            how="left",
        )
    return merged.sort_values(["ano", "codigo_ibge"]).reset_index(drop=True)
