"""Camada de persistência relacional idempotente (PostgreSQL/Supabase ou SQLite local)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy import MetaData, Table, create_engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine

from src.extract import MunicipioAgro

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "agro_monitor.db"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"


def get_engine(database_url: str | None = None) -> Engine:
    """Cria engine SQLAlchemy para PostgreSQL/Supabase ou fallback SQLite local."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"
    return create_engine(url, future=True)


def init_schema(engine: Engine, schema_path: Path = SCHEMA_PATH) -> None:
    """Executa o DDL em sql/schema.sql de forma idempotente."""
    ddl = schema_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in ddl.split(";") if stmt.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            if engine.dialect.name == "sqlite" and stmt.upper().startswith("CREATE OR REPLACE VIEW"):
                stmt = stmt.replace("CREATE OR REPLACE VIEW", "CREATE VIEW IF NOT EXISTS", 1)
            conn.execute(text(stmt))


def _upsert_dataframe(
    engine: Engine,
    table_name: str,
    df: pd.DataFrame,
    pk_cols: list[str],
    chunk_size: int = 500,
) -> int:
    """Executa UPSERT idempotente em lotes para PostgreSQL ou SQLite."""
    if df.empty:
        return 0

    metadata = MetaData()
    table = Table(table_name, metadata, autoload_with=engine)
    records = df.where(pd.notnull(df), None).to_dict(orient="records")

    insert_fn = pg_insert if engine.dialect.name == "postgresql" else sqlite_insert
    update_cols = [c for c in df.columns if c not in pk_cols]

    with engine.begin() as conn:
        for start in range(0, len(records), chunk_size):
            batch = records[start : start + chunk_size]
            stmt = insert_fn(table).values(batch)
            if update_cols:
                set_map = {col: getattr(stmt.excluded, col) for col in update_cols}
                stmt = stmt.on_conflict_do_update(index_elements=pk_cols, set_=set_map)
            else:
                stmt = stmt.on_conflict_do_nothing(index_elements=pk_cols)
            conn.execute(stmt)
    return len(records)


def upsert_municipios(engine: Engine, municipios: Iterable[MunicipioAgro]) -> int:
    """Persiste a dimensão de municípios monitorados."""
    df = pd.DataFrame(
        [
            {
                "codigo_ibge": m.codigo_ibge,
                "nome": m.nome,
                "uf": m.uf,
                "cultura_foco": m.cultura_foco,
                "latitude": m.latitude,
                "longitude": m.longitude,
            }
            for m in municipios
        ]
    )
    return _upsert_dataframe(engine, "dim_municipios", df, ["codigo_ibge"])


def upsert_clima(engine: Engine, df_clima: pd.DataFrame) -> int:
    """Persiste séries climáticas diárias com idempotência por (codigo_ibge, data)."""
    cols = [
        "codigo_ibge",
        "data",
        "temp_max_c",
        "temp_min_c",
        "temp_media_c",
        "precipitacao_mm",
        "et0_mm",
        "balanco_hidrico_mm",
        "gdd_base10",
    ]
    return _upsert_dataframe(engine, "fact_clima_diario", df_clima[cols], ["codigo_ibge", "data"])


def upsert_previsao_14d(engine: Engine, df_forecast: pd.DataFrame) -> int:
    """Substitui a janela vigente de previsão 14 dias e grava via UPSERT idempotente."""
    if df_forecast.empty:
        return 0
    cols = [
        "codigo_ibge",
        "data",
        "temp_max_c",
        "temp_min_c",
        "temp_media_c",
        "precipitacao_mm",
        "et0_mm",
        "balanco_hidrico_mm",
        "gdd_base10",
    ]
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM fact_previsao_14d"))
    return _upsert_dataframe(engine, "fact_previsao_14d", df_forecast[cols], ["codigo_ibge", "data"])


def upsert_producao(engine: Engine, df_prod: pd.DataFrame) -> int:
    """Persiste produtividade agrícola municipal com idempotência por (codigo_ibge, ano, produto)."""
    if df_prod.empty:
        return 0
    cols = ["codigo_ibge", "ano", "produto", "quantidade_toneladas", "rendimento_kg_ha"]
    return _upsert_dataframe(
        engine, "fact_producao_agricola", df_prod[cols], ["codigo_ibge", "ano", "produto"]
    )


def upsert_previsao_safra(engine: Engine, df_preds: pd.DataFrame) -> int:
    """Persiste predições de rendimento de safra (kg/ha) para auditoria OOT e dashboard."""
    if df_preds.empty:
        return 0
    cols = [
        "codigo_ibge",
        "ano",
        "modelo",
        "rendimento_real_kg_ha",
        "rendimento_previsto_kg_ha",
        "erro_absoluto_kg_ha",
        "conjunto",
    ]
    return _upsert_dataframe(
        engine, "fact_previsao_safra", df_preds[cols], ["codigo_ibge", "ano", "modelo"]
    )


def upsert_cenarios_safra(engine: Engine, df_cenarios: pd.DataFrame) -> int:
    """Persiste cenários probabilísticos P10/P50/P90 da safra por município."""
    if df_cenarios.empty:
        return 0
    cols = [
        "codigo_ibge",
        "ano_safra",
        "modelo",
        "p10_seco_kg_ha",
        "p50_base_kg_ha",
        "p90_chuvoso_kg_ha",
        "amplitude_risco_kg_ha",
        "dias_observados",
        "dias_previsao_14d",
        "dias_simulados",
    ]
    return _upsert_dataframe(
        engine, "fact_cenarios_safra", df_cenarios[cols], ["codigo_ibge", "ano_safra", "modelo"]
    )
