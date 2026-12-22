"""Pipeline ETL idempotente via CLI: Open-Meteo + IBGE SIDRA -> PostgreSQL/SQLite."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text

from src.db import get_engine, init_schema, upsert_clima, upsert_municipios, upsert_producao
from src.extract import POLOS_AGRO, fetch_ibge_pam_soja, fetch_open_meteo_daily
from src.transform import compute_agro_indicators, summarize_water_stress


def parse_args() -> argparse.Namespace:
    """Lê argumentos de linha de comando para execução do pipeline."""
    default_end = date.today() - timedelta(days=5)
    default_start = default_end - timedelta(days=180)

    parser = argparse.ArgumentParser(
        description="ETL Climático-Agrícola (Open-Meteo + IBGE SIDRA -> PostgreSQL/Supabase)."
    )
    parser.add_argument("--start-date", type=str, default=default_start.isoformat(), help="Data inicial (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=default_end.isoformat(), help="Data final (YYYY-MM-DD).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Pasta de saída dos gráficos.")
    parser.add_argument("--skip-ibge", action="store_true", help="Pula extração do IBGE SIDRA.")
    return parser.parse_args()


def plot_water_balance(df_clima: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico comparativo de balanço hídrico acumulado por polo agrícola."""
    if df_clima.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_water_stress(df_clima)
    name_map = {m.codigo_ibge: f"{m.nome}/{m.uf}" for m in POLOS_AGRO}
    summary["polo"] = summary["codigo_ibge"].map(name_map)
    summary = summary.sort_values("balanco_total_mm")

    colors = ["#b91c1c" if v < 0 else "#15803d" for v in summary["balanco_total_mm"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(summary["polo"], summary["balanco_total_mm"], color=colors)
    ax.axvline(0, color="#18181b", linewidth=1)
    ax.set_xlabel("Balanço Hídrico Acumulado (Chuva − ET0 em mm)")
    ax.set_title("Balanço Hídrico nos Principais Polos Agrícolas")
    ax.bar_label(bars, fmt="%.0f mm", padding=4, fontsize=9)
    plt.xlim(summary["balanco_total_mm"].min() * 1.18 if summary["balanco_total_mm"].min() < 0 else -50,
             max(summary["balanco_total_mm"].max() * 1.18, 50))
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ibge_productivity(df_prod: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico de rendimento médio de soja (kg/ha) por polo municipal."""
    if df_prod.empty or df_prod["rendimento_kg_ha"].dropna().empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    name_map = {m.codigo_ibge: f"{m.nome}/{m.uf}" for m in POLOS_AGRO}
    df_valid = df_prod.dropna(subset=["rendimento_kg_ha"]).copy()
    df_valid["polo"] = df_valid["codigo_ibge"].map(name_map)
    pivot = df_valid.pivot(index="polo", columns="ano", values="rendimento_kg_ha")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    pivot.plot(kind="bar", ax=ax, colormap="Greens", edgecolor="#18181b", linewidth=0.5)
    ax.set_ylabel("Rendimento Médio (kg/ha)")
    ax.set_xlabel("")
    ax.set_title("Produtividade Municipal de Soja (IBGE PAM)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_pipeline(
    start_date: str,
    end_date: str,
    output_dir: str | Path = "outputs",
    database_url: str | None = None,
    skip_ibge: bool = False,
) -> Dict[str, int]:
    """Executa extração, transformação, carga idempotente e geração de gráficos."""
    load_dotenv()
    engine = get_engine(database_url)
    init_schema(engine)

    n_mun = upsert_municipios(engine, POLOS_AGRO)

    clima_frames = []
    for mun in POLOS_AGRO:
        raw_df = fetch_open_meteo_daily(mun, start_date=start_date, end_date=end_date)
        if not raw_df.empty:
            clima_frames.append(raw_df)

    df_clima_raw = pd.concat(clima_frames, ignore_index=True) if clima_frames else pd.DataFrame()
    df_clima = compute_agro_indicators(df_clima_raw)
    n_clima = upsert_clima(engine, df_clima)

    n_prod = 0
    df_prod = pd.DataFrame()
    if not skip_ibge:
        df_prod = fetch_ibge_pam_soja(POLOS_AGRO)
        n_prod = upsert_producao(engine, df_prod)

    out_path = Path(output_dir)
    plot_water_balance(df_clima, out_path / "balanco_hidrico_polos.png")
    if not df_prod.empty:
        plot_ibge_productivity(df_prod, out_path / "produtividade_ibge_polos.png")

    with engine.connect() as conn:
        view_rows = conn.execute(text("SELECT COUNT(*) FROM vw_resumo_hidrico_mensal")).scalar_one()

    print(
        f"[Pipeline OK] backend={engine.dialect.name} | municipios={n_mun} | "
        f"clima_upserts={n_clima} | producao_upserts={n_prod} | vw_mensal_linhas={view_rows}"
    )
    return {
        "municipios": n_mun,
        "clima_upserts": n_clima,
        "producao_upserts": n_prod,
        "view_rows": int(view_rows),
    }


def main() -> None:
    args = parse_args()
    run_pipeline(
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=args.output_dir,
        skip_ibge=args.skip_ibge,
    )


if __name__ == "__main__":
    main()
