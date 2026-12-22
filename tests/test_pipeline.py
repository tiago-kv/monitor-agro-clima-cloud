"""Testes unitários e de idempotência do pipeline Climático-Agrícola."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sqlalchemy import text

from src.db import get_engine, init_schema, upsert_clima, upsert_municipios, upsert_producao
from src.extract import POLOS_AGRO
from src.transform import compute_agro_indicators, summarize_water_stress


def test_compute_agro_indicators_values() -> None:
    df = pd.DataFrame(
        [
            {
                "codigo_ibge": "4104808",
                "data": date(2025, 1, 10),
                "temp_max_c": 30.0,
                "temp_min_c": 20.0,
                "precipitacao_mm": 12.5,
                "et0_mm": 4.5,
            },
            {
                "codigo_ibge": "4104808",
                "data": date(2025, 1, 11),
                "temp_max_c": 12.0,
                "temp_min_c": 6.0,
                "precipitacao_mm": 0.0,
                "et0_mm": 3.0,
            },
        ]
    )
    out = compute_agro_indicators(df)
    assert out.loc[0, "temp_media_c"] == 25.0
    assert out.loc[0, "balanco_hidrico_mm"] == 8.0
    assert out.loc[0, "gdd_base10"] == 15.0
    # Temp média 9°C < 10°C -> GDD deve ser 0.0
    assert out.loc[1, "gdd_base10"] == 0.0
    assert out.loc[1, "balanco_hidrico_mm"] == -3.0


def test_idempotent_upsert_prevents_duplicates(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agro.db"
    engine = get_engine(f"sqlite:///{db_file.as_posix()}")
    init_schema(engine)

    upsert_municipios(engine, POLOS_AGRO[:2])
    upsert_municipios(engine, POLOS_AGRO[:2])

    df_clima = compute_agro_indicators(
        pd.DataFrame(
            [
                {
                    "codigo_ibge": "4104808",
                    "data": date(2025, 2, 1),
                    "temp_max_c": 28.0,
                    "temp_min_c": 18.0,
                    "precipitacao_mm": 10.0,
                    "et0_mm": 4.0,
                }
            ]
        )
    )
    upsert_clima(engine, df_clima)
    upsert_clima(engine, df_clima)

    df_prod = pd.DataFrame(
        [
            {
                "codigo_ibge": "4104808",
                "ano": 2023,
                "produto": "Soja (em grão)",
                "quantidade_toneladas": 500000.0,
                "rendimento_kg_ha": 3600.0,
            }
        ]
    )
    upsert_producao(engine, df_prod)
    upsert_producao(engine, df_prod)

    with engine.connect() as conn:
        n_mun = conn.execute(text("SELECT COUNT(*) FROM dim_municipios")).scalar_one()
        n_cli = conn.execute(text("SELECT COUNT(*) FROM fact_clima_diario")).scalar_one()
        n_prd = conn.execute(text("SELECT COUNT(*) FROM fact_producao_agricola")).scalar_one()
        n_vw = conn.execute(text("SELECT COUNT(*) FROM vw_resumo_hidrico_mensal")).scalar_one()

    assert n_mun == 2
    assert n_cli == 1
    assert n_prd == 1
    assert n_vw == 1


def test_summarize_water_stress() -> None:
    df = compute_agro_indicators(
        pd.DataFrame(
            [
                {
                    "codigo_ibge": "5107925",
                    "data": date(2025, 3, 1),
                    "temp_max_c": 32.0,
                    "temp_min_c": 22.0,
                    "precipitacao_mm": 0.2,
                    "et0_mm": 5.2,
                },
                {
                    "codigo_ibge": "5107925",
                    "data": date(2025, 3, 2),
                    "temp_max_c": 30.0,
                    "temp_min_c": 20.0,
                    "precipitacao_mm": 15.0,
                    "et0_mm": 4.0,
                },
            ]
        )
    )
    summary = summarize_water_stress(df)
    assert len(summary) == 1
    assert int(summary.loc[0, "dias_secos"]) == 1
    assert int(summary.loc[0, "dias_deficit"]) == 1
    assert float(summary.loc[0, "balanco_total_mm"]) == 6.0
