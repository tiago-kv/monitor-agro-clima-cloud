"""Testes unitários, idempotência, alertas 14d e modelagem OOT de safra."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.db import (
    get_engine,
    init_schema,
    upsert_cenarios_safra,
    upsert_clima,
    upsert_municipios,
    upsert_previsao_14d,
    upsert_previsao_safra,
    upsert_producao,
)
from src.extract import POLOS_AGRO
from src.model import simulate_safra_scenarios, train_and_evaluate_yield_model
from src.transform import (
    build_safra_features,
    classify_forecast_alerts_14d,
    compute_agro_indicators,
    summarize_water_stress,
)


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
    assert out.loc[1, "gdd_base10"] == 0.0
    assert out.loc[1, "balanco_hidrico_mm"] == -3.0


def test_idempotent_upsert_and_forecast_alerts(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agro.db"
    engine = get_engine(f"sqlite:///{db_file.as_posix()}")
    init_schema(engine)

    upsert_municipios(engine, POLOS_AGRO[:2])
    upsert_municipios(engine, POLOS_AGRO[:2])

    fc_rows = []
    for i in range(14):
        fc_rows.append(
            {
                "codigo_ibge": "4104808",
                "data": date(2026, 1, 1) + timedelta(days=i),
                "temp_max_c": 31.0,
                "temp_min_c": 20.0,
                "precipitacao_mm": 0.5,
                "et0_mm": 4.5,
            }
        )
    df_fc = compute_agro_indicators(pd.DataFrame(fc_rows))
    upsert_previsao_14d(engine, df_fc)
    upsert_previsao_14d(engine, df_fc)

    alerts = classify_forecast_alerts_14d(df_fc)
    assert alerts.loc[0, "nivel_alerta"] == "ALTO"

    with engine.connect() as conn:
        n_fc = conn.execute(text("SELECT COUNT(*) FROM fact_previsao_14d")).scalar_one()
        alert_lvl = conn.execute(
            text("SELECT nivel_alerta FROM vw_alertas_deficit_14d WHERE codigo_ibge = '4104808'")
        ).scalar_one()

    assert n_fc == 14
    assert alert_lvl == "ALTO"


def test_safra_features_and_oot_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    df_mun = pd.DataFrame([m.__dict__ for m in POLOS_AGRO[:4]])

    # Gera 5 safras sintéticas completas (100 dias/safra) para 4 municípios = 20 amostras
    clima_rows = []
    prod_rows = []
    for mun in POLOS_AGRO[:4]:
        for ano in range(2019, 2024):
            chuva_base = rng.uniform(2.0, 9.0)
            for d in range(100):
                dt = date(ano - 1, 11, 1) + timedelta(days=d)
                clima_rows.append(
                    {
                        "codigo_ibge": mun.codigo_ibge,
                        "data": dt,
                        "temp_max_c": 30.0 + rng.normal(0, 2),
                        "temp_min_c": 19.0 + rng.normal(0, 1.5),
                        "precipitacao_mm": max(0.0, chuva_base + rng.normal(0, 2)),
                        "et0_mm": 4.2,
                    }
                )
            prod_rows.append(
                {
                    "codigo_ibge": mun.codigo_ibge,
                    "ano": ano,
                    "produto": "Soja (em grão)",
                    "quantidade_toneladas": 400000.0,
                    "rendimento_kg_ha": 2500.0 + chuva_base * 180.0 + rng.normal(0, 40),
                }
            )

    df_clima = compute_agro_indicators(pd.DataFrame(clima_rows))
    df_prod = pd.DataFrame(prod_rows)
    df_safra = build_safra_features(df_clima, df_prod, df_mun)
    assert len(df_safra) == 20

    plot_path = tmp_path / "ml_oot.png"
    metrics, df_preds, best_model = train_and_evaluate_yield_model(
        df_safra, oot_cutoff_year=2021, output_path=plot_path, return_model=True
    )
    assert metrics["best_model"] in ("Ridge", "LightGBM")
    assert plot_path.exists() and plot_path.stat().st_size > 0
    assert len(df_preds) == 20

    # Valida simulação de cenários P10/P50/P90 e persistência idempotente
    scen_plot = tmp_path / "cenarios.png"
    df_cenarios = simulate_safra_scenarios(
        model=best_model,
        model_name=str(metrics["best_model"]),
        df_safra_hist=df_safra,
        df_clima=df_clima,
        df_forecast_14d=pd.DataFrame(),
        df_municipios=df_mun,
        ano_safra_alvo=2024,
        output_path=scen_plot,
    )
    assert len(df_cenarios) == 4
    assert (df_cenarios["p10_seco_kg_ha"] <= df_cenarios["p50_base_kg_ha"]).all()
    assert (df_cenarios["p50_base_kg_ha"] <= df_cenarios["p90_chuvoso_kg_ha"]).all()
    assert scen_plot.exists() and scen_plot.stat().st_size > 0

    engine = get_engine(f"sqlite:///{(tmp_path / 'ml.db').as_posix()}")
    init_schema(engine)
    upsert_municipios(engine, POLOS_AGRO[:4])
    upsert_producao(engine, df_prod)
    upsert_previsao_safra(engine, df_preds)
    upsert_previsao_safra(engine, df_preds)
    upsert_cenarios_safra(engine, df_cenarios)
    upsert_cenarios_safra(engine, df_cenarios)
    with engine.connect() as conn:
        n_preds = conn.execute(text("SELECT COUNT(*) FROM fact_previsao_safra")).scalar_one()
        n_cen = conn.execute(text("SELECT COUNT(*) FROM fact_cenarios_safra")).scalar_one()
    assert n_preds == 20
    assert n_cen == 4
