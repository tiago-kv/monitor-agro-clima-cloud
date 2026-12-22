"""Extração resiliente: Open-Meteo (Archive + Forecast 14d) e IBGE SIDRA (PAM 10 anos)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


@dataclass(frozen=True)
class MunicipioAgro:
    """Metadados de polos agrícolas monitorados no Brasil."""

    codigo_ibge: str
    nome: str
    uf: str
    cultura_foco: str
    latitude: float
    longitude: float


# 12 polos estratégicos de grãos no Brasil (Sul, Centro-Oeste, Sudeste e MATOPIBA)
POLOS_AGRO: List[MunicipioAgro] = [
    MunicipioAgro("4104808", "Cascavel", "PR", "Soja / Milho", -24.9555, -53.4552),
    MunicipioAgro("4119905", "Ponta Grossa", "PR", "Soja / Milho", -25.0916, -50.1668),
    MunicipioAgro("5107925", "Sorriso", "MT", "Soja / Milho", -12.5425, -55.7211),
    MunicipioAgro("5107909", "Sinop", "MT", "Soja / Milho", -11.8604, -55.5091),
    MunicipioAgro("5105259", "Lucas do Rio Verde", "MT", "Soja / Milho", -13.0583, -55.9042),
    MunicipioAgro("5218805", "Rio Verde", "GO", "Soja / Milho", -17.7923, -50.9192),
    MunicipioAgro("5211909", "Jataí", "GO", "Soja / Milho", -17.8814, -51.7144),
    MunicipioAgro("5003702", "Dourados", "MS", "Soja / Milho", -22.2231, -54.8120),
    MunicipioAgro("2903201", "Barreiras", "BA", "Algodão / Soja", -12.1483, -44.9969),
    MunicipioAgro("2928901", "São Desidério", "BA", "Soja / Algodão", -12.3627, -44.9746),
    MunicipioAgro("4314100", "Passo Fundo", "RS", "Soja / Trigo", -28.2628, -52.4067),
    MunicipioAgro("2101400", "Balsas", "MA", "Soja / Milho", -7.5325, -46.0356),
]


def _build_session() -> requests.Session:
    """Cria sessão HTTP com política de retries para APIs públicas."""
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _parse_open_meteo_daily(municipio: MunicipioAgro, payload: Dict[str, Any]) -> pd.DataFrame:
    """Converte payload diário da Open-Meteo (Archive ou Forecast) em DataFrame."""
    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    if not dates:
        return pd.DataFrame()

    return pd.DataFrame(
        {
            "codigo_ibge": municipio.codigo_ibge,
            "data": pd.to_datetime(dates).date,
            "temp_max_c": daily.get("temperature_2m_max"),
            "temp_min_c": daily.get("temperature_2m_min"),
            "precipitacao_mm": daily.get("precipitation_sum"),
            "et0_mm": daily.get("et0_fao_evapotranspiration"),
        }
    )


def fetch_open_meteo_daily(
    municipio: MunicipioAgro,
    start_date: str,
    end_date: str,
    timeout: int = 30,
) -> pd.DataFrame:
    """Consulta séries diárias históricas de clima na Open-Meteo Archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params: Dict[str, Any] = {
        "latitude": municipio.latitude,
        "longitude": municipio.longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "et0_fao_evapotranspiration",
        ],
        "timezone": "America/Sao_Paulo",
    }

    with _build_session() as session:
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()

    return _parse_open_meteo_daily(municipio, payload)


def fetch_open_meteo_forecast_14d(
    municipio: MunicipioAgro,
    forecast_days: int = 14,
    timeout: int = 20,
) -> pd.DataFrame:
    """Consulta previsão climática de curto prazo (próximos 14 dias) na Open-Meteo Forecast API."""
    url = "https://api.open-meteo.com/v1/forecast"
    params: Dict[str, Any] = {
        "latitude": municipio.latitude,
        "longitude": municipio.longitude,
        "forecast_days": forecast_days,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "et0_fao_evapotranspiration",
        ],
        "timezone": "America/Sao_Paulo",
    }

    with _build_session() as session:
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()

    return _parse_open_meteo_daily(municipio, payload)


def fetch_ibge_pam_soja(
    municipios: List[MunicipioAgro],
    anos: List[int] | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Consulta quantidade produzida e rendimento médio de Soja (PAM/IBGE SIDRA, 10 anos)."""
    if anos is None:
        anos = list(range(2014, 2024))

    codigos = ",".join(m.codigo_ibge for m in municipios)
    periodos = "|".join(str(a) for a in anos)
    # Tabela 5457 (PAM): Var 214 = Quantidade produzida (t), Var 112 = Rendimento médio (kg/ha)
    # Produto 40124 = Soja (em grão)
    url = (
        f"https://servicodados.ibge.gov.br/api/v3/agregados/5457/periodos/{periodos}"
        f"/variaveis/214|112?localidades=N6[{codigos}]&classificacao=782[40124]"
    )

    with _build_session() as session:
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

    rows: Dict[tuple[str, int], Dict[str, Any]] = {}
    for var_block in data:
        var_id = str(var_block.get("id", ""))
        for res in var_block.get("resultados", []):
            for serie in res.get("series", []):
                cod_ibge = str(serie["localidade"]["id"])
                for ano_str, val_str in serie.get("serie", {}).items():
                    ano = int(ano_str)
                    key = (cod_ibge, ano)
                    if key not in rows:
                        rows[key] = {
                            "codigo_ibge": cod_ibge,
                            "ano": ano,
                            "produto": "Soja (em grão)",
                            "quantidade_toneladas": None,
                            "rendimento_kg_ha": None,
                        }
                    val = None if val_str in ("-", "..", "...", "X", None) else float(val_str)
                    if var_id == "214":
                        rows[key]["quantidade_toneladas"] = val
                    elif var_id == "112":
                        rows[key]["rendimento_kg_ha"] = val

    return pd.DataFrame(list(rows.values()))
