"""Pipeline ETL + Previsão 14d + Modelagem de Safra (Open-Meteo + IBGE -> PostgreSQL/SQLite)."""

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
from src.extract import (
    POLOS_AGRO,
    fetch_ibge_pam_soja,
    fetch_open_meteo_daily,
    fetch_open_meteo_forecast_14d,
)
from src.model import simulate_safra_scenarios, train_and_evaluate_yield_model
from src.transform import (
    build_safra_features,
    classify_forecast_alerts_14d,
    compute_agro_indicators,
    summarize_water_stress,
)


def parse_args() -> argparse.Namespace:
    """Lê argumentos de linha de comando para execução do pipeline."""
    default_end = (date.today() - timedelta(days=5)).isoformat()
    parser = argparse.ArgumentParser(
        description="ETL Climático-Agrícola + Previsão 14d + ML Produtividade (Soja)."
    )
    parser.add_argument("--start-date", type=str, default="2013-10-01", help="Data inicial histórica (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=default_end, help="Data final histórica (YYYY-MM-DD).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Pasta de saída dos gráficos.")
    parser.add_argument("--skip-ibge", action="store_true", help="Pula extração do IBGE SIDRA e ML.")
    parser.add_argument("--skip-forecast", action="store_true", help="Pula previsão de 14 dias.")
    parser.add_argument("--use-cached-db", action="store_true", help="Usa dados já salvos no banco para re-treinar ML e cenários.")
    return parser.parse_args()


def plot_water_balance(df_clima: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico comparativo de balanço hídrico acumulado (últimos 180 dias) por polo."""
    if df_clima.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dt_max = pd.to_datetime(df_clima["data"]).max()
    recent = df_clima[pd.to_datetime(df_clima["data"]) >= (dt_max - pd.Timedelta(days=180))]
    summary = summarize_water_stress(recent)
    name_map = {m.codigo_ibge: f"{m.nome}/{m.uf}" for m in POLOS_AGRO}
    summary["polo"] = summary["codigo_ibge"].map(name_map)
    summary = summary.dropna(subset=["polo"]).sort_values("balanco_total_mm")

    colors = ["#b91c1c" if v < 0 else "#15803d" for v in summary["balanco_total_mm"]]
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    bars = ax.barh(summary["polo"], summary["balanco_total_mm"], color=colors)
    ax.axvline(0, color="#18181b", linewidth=1)
    ax.set_xlabel("Balanço Hídrico Acumulado — Últimos 180 Dias (Chuva − ET0 em mm)")
    ax.set_title("Balanço Hídrico nos 12 Polos Agrícolas")
    ax.bar_label(bars, fmt="%.0f mm", padding=4, fontsize=8.5)
    xmin = min(summary["balanco_total_mm"].min() * 1.22, -60)
    xmax = max(summary["balanco_total_mm"].max() * 1.22, 60)
    plt.xlim(xmin, xmax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_forecast_14d_alerts(df_forecast: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico de alertas de déficit hídrico projetado para os próximos 14 dias."""
    alerts = classify_forecast_alerts_14d(df_forecast)
    if alerts.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    name_map = {m.codigo_ibge: f"{m.nome}/{m.uf}" for m in POLOS_AGRO}
    alerts["polo"] = alerts["codigo_ibge"].map(name_map)
    alerts = alerts.dropna(subset=["polo"]).sort_values("balanco_total_mm")

    color_map = {"ALTO": "#b91c1c", "MODERADO": "#d97706", "BAIXO": "#15803d"}
    colors = [color_map.get(lvl, "#64748b") for lvl in alerts["nivel_alerta"]]

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    bars = ax.barh(alerts["polo"], alerts["balanco_total_mm"], color=colors)
    ax.axvline(0, color="#18181b", linewidth=1)
    ax.axvline(-30, color="#b91c1c", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xlabel("Balanço Hídrico Projetado — Próximos 14 Dias (Chuva − ET0 em mm)")
    ax.set_title("Alertas de Déficit Hídrico (Previsão 14 Dias — Open-Meteo)")
    labels = [f"{v:+.0f} mm ({lvl})" for v, lvl in zip(alerts["balanco_total_mm"], alerts["nivel_alerta"])]
    ax.bar_label(bars, labels=labels, padding=4, fontsize=8.5)
    xmin = min(alerts["balanco_total_mm"].min() * 1.35, -60)
    xmax = max(alerts["balanco_total_mm"].max() * 1.35, 60)
    plt.xlim(xmin, xmax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ibge_productivity(df_prod: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico de rendimento médio de soja (kg/ha) nos últimos 3 anos disponíveis."""
    if df_prod.empty or df_prod["rendimento_kg_ha"].dropna().empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    name_map = {m.codigo_ibge: f"{m.nome}/{m.uf}" for m in POLOS_AGRO}
    df_valid = df_prod.dropna(subset=["rendimento_kg_ha"]).copy()
    recent_years = sorted(df_valid["ano"].unique())[-3:]
    df_valid = df_valid[df_valid["ano"].isin(recent_years)]
    df_valid["polo"] = df_valid["codigo_ibge"].map(name_map)
    df_valid = df_valid.dropna(subset=["polo"])
    pivot = df_valid.pivot(index="polo", columns="ano", values="rendimento_kg_ha")

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    pivot.plot(kind="bar", ax=ax, colormap="Greens", edgecolor="#18181b", linewidth=0.5)
    ax.set_ylabel("Rendimento Médio (kg/ha)")
    ax.set_xlabel("")
    ax.set_title(f"Produtividade Municipal de Soja (IBGE PAM {recent_years[0]}–{recent_years[-1]})")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_pipeline(
    start_date: str,
    end_date: str,
    output_dir: str | Path = "outputs",
    database_url: str | None = None,
    skip_ibge: bool = False,
    skip_forecast: bool = False,
    use_cached_db: bool = False,
) -> Dict[str, object]:
    """Executa ETL histórico, previsão 14d, IBGE 10 anos, ML OOT e cenários P10/P50/P90."""
    load_dotenv()
    engine = get_engine(database_url)
    init_schema(engine)
    out_path = Path(output_dir)

    n_mun = upsert_municipios(engine, POLOS_AGRO)
    df_mun = pd.DataFrame([m.__dict__ for m in POLOS_AGRO])

    # 1. Histórico Climático (Open-Meteo Archive ou cache no banco)
    if use_cached_db:
        df_clima = pd.read_sql("SELECT * FROM fact_clima_diario", engine)
        n_clima = len(df_clima)
    else:
        clima_frames = []
        for mun in POLOS_AGRO:
            raw_df = fetch_open_meteo_daily(mun, start_date=start_date, end_date=end_date)
            if not raw_df.empty:
                clima_frames.append(raw_df)
        df_clima = compute_agro_indicators(
            pd.concat(clima_frames, ignore_index=True) if clima_frames else pd.DataFrame()
        )
        n_clima = upsert_clima(engine, df_clima)
    plot_water_balance(df_clima, out_path / "balanco_hidrico_polos.png")

    # 2. Previsão Climática 14 dias (Open-Meteo Forecast ou cache no banco)
    n_forecast = 0
    df_fc = pd.DataFrame()
    if not skip_forecast:
        if use_cached_db:
            df_fc = pd.read_sql("SELECT * FROM fact_previsao_14d", engine)
            n_forecast = len(df_fc)
        else:
            fc_frames = []
            for mun in POLOS_AGRO:
                raw_fc = fetch_open_meteo_forecast_14d(mun, forecast_days=14)
                if not raw_fc.empty:
                    fc_frames.append(raw_fc)
            df_fc = compute_agro_indicators(
                pd.concat(fc_frames, ignore_index=True) if fc_frames else pd.DataFrame()
            )
            n_forecast = upsert_previsao_14d(engine, df_fc)
        plot_forecast_14d_alerts(df_fc, out_path / "previsao_14d_alertas.png")

    # 3. Produtividade IBGE PAM (10 anos) + ML de Safra + Cenários P10/P50/P90
    n_prod = 0
    n_ml_preds = 0
    n_cenarios = 0
    ml_metrics: Dict[str, object] = {}
    if not skip_ibge:
        if use_cached_db:
            df_prod = pd.read_sql("SELECT * FROM fact_producao_agricola", engine)
            n_prod = len(df_prod)
        else:
            df_prod = fetch_ibge_pam_soja(POLOS_AGRO, anos=list(range(2014, 2024)))
            n_prod = upsert_producao(engine, df_prod)
        plot_ibge_productivity(df_prod, out_path / "produtividade_ibge_polos.png")

        df_safra = build_safra_features(df_clima, df_prod, df_mun)
        if len(df_safra) >= 12:
            ml_metrics, df_preds, best_model = train_and_evaluate_yield_model(
                df_safra,
                oot_cutoff_year=2021,
                output_path=out_path / "ml_produtividade_oot.png",
                return_model=True,
            )
            n_ml_preds = upsert_previsao_safra(engine, df_preds)

            df_cenarios = simulate_safra_scenarios(
                model=best_model,
                model_name=str(ml_metrics["best_model"]),
                df_safra_hist=df_safra,
                df_clima=df_clima,
                df_forecast_14d=df_fc,
                df_municipios=df_mun,
                output_path=out_path / "cenarios_safra_p10_p50_p90.png",
            )
            n_cenarios = upsert_cenarios_safra(engine, df_cenarios)

    with engine.connect() as conn:
        view_rows = conn.execute(text("SELECT COUNT(*) FROM vw_resumo_hidrico_mensal")).scalar_one()
        alert_rows = conn.execute(text("SELECT COUNT(*) FROM vw_alertas_deficit_14d")).scalar_one()

    print(
        f"[Pipeline OK] backend={engine.dialect.name} | municipios={n_mun} | "
        f"clima={n_clima} | previsao_14d={n_forecast} | producao_ibge={n_prod} | "
        f"ml_preds={n_ml_preds} | cenarios_p10_p90={n_cenarios} | alertas_14d={alert_rows} | ml={ml_metrics}"
    )
    return {
        "municipios": n_mun,
        "clima_upserts": n_clima,
        "forecast_14d_upserts": n_forecast,
        "producao_upserts": n_prod,
        "ml_preds": n_ml_preds,
        "cenarios_safra": n_cenarios,
        "view_rows": int(view_rows),
        "alert_rows": int(alert_rows),
        "ml_metrics": ml_metrics,
    }


def main() -> None:
    args = parse_args()
    run_pipeline(
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=args.output_dir,
        skip_ibge=args.skip_ibge,
        skip_forecast=args.skip_forecast,
        use_cached_db=args.use_cached_db,
    )


if __name__ == "__main__":
    main()
