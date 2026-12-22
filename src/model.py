"""Modelagem preditiva de produtividade da soja (kg/ha) com validação Out-of-Time (OOT)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS: List[str] = [
    "chuva_safra_mm",
    "et0_safra_mm",
    "balanco_hidrico_safra_mm",
    "deficit_acumulado_mm",
    "dias_secos_safra",
    "dias_calor_extremo",
    "gdd_safra",
    "temp_media_safra",
    "latitude",
]


def train_and_evaluate_yield_model(
    df_safra: pd.DataFrame,
    oot_cutoff_year: int = 2021,
    output_path: Path | None = None,
    return_model: bool = False,
):
    """Treina Ridge vs LightGBM em split temporal OOT (<= cutoff vs > cutoff) sem leakage."""
    if df_safra.empty or len(df_safra) < 12:
        raise ValueError("Dados insuficientes para modelagem de safra (mínimo 12 observações).")

    df = df_safra.dropna(subset=FEATURE_COLS + ["rendimento_kg_ha"]).copy()
    train_df = df[df["ano"] <= oot_cutoff_year].copy()
    test_df = df[df["ano"] > oot_cutoff_year].copy()

    if train_df.empty or test_df.empty:
        # Fallback determinístico caso a janela temporal seja menor
        split_idx = max(int(len(df) * 0.8), 1)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["rendimento_kg_ha"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["rendimento_kg_ha"]

    candidates = {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0, random_state=42)),
            ]
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        ),
    }

    best_name = ""
    best_model = None
    best_mae = float("inf")
    best_metrics: Dict[str, float | str] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds_test = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds_test))
        rmse = float(root_mean_squared_error(y_test, preds_test))
        mape = float(mean_absolute_percentage_error(y_test, preds_test) * 100.0)
        r2 = float(r2_score(y_test, preds_test)) if len(y_test) > 1 else 0.0

        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_model = model
            best_metrics = {
                "best_model": name,
                "oot_mae_kg_ha": round(mae, 1),
                "oot_rmse_kg_ha": round(rmse, 1),
                "oot_mape_pct": round(mape, 2),
                "oot_r2": round(r2, 3),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
            }

    assert best_model is not None
    train_df["rendimento_previsto_kg_ha"] = np.round(best_model.predict(X_train), 1)
    train_df["conjunto"] = "train"
    test_df["rendimento_previsto_kg_ha"] = np.round(best_model.predict(X_test), 1)
    test_df["conjunto"] = "oot_test"

    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined["modelo"] = best_name
    combined["rendimento_real_kg_ha"] = combined["rendimento_kg_ha"].round(1)
    combined["erro_absoluto_kg_ha"] = (
        (combined["rendimento_real_kg_ha"] - combined["rendimento_previsto_kg_ha"]).abs().round(1)
    )

    if output_path is not None:
        _plot_yield_oot(combined, best_model, best_name, best_metrics, output_path)

    pred_cols = [
        "codigo_ibge",
        "ano",
        "modelo",
        "rendimento_real_kg_ha",
        "rendimento_previsto_kg_ha",
        "erro_absoluto_kg_ha",
        "conjunto",
    ]
    if return_model:
        return best_metrics, combined[pred_cols], best_model
    return best_metrics, combined[pred_cols]


def simulate_safra_scenarios(
    model,
    model_name: str,
    df_safra_hist: pd.DataFrame,
    df_clima: pd.DataFrame,
    df_forecast_14d: pd.DataFrame,
    df_municipios: pd.DataFrame,
    ano_safra_alvo: int | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Mescla observado + previsão 14d + percentis históricos (P10/P50/P90) para simular a safra."""
    if df_safra_hist.empty or df_municipios.empty:
        return pd.DataFrame()

    if ano_safra_alvo is None:
        ref_dates = pd.to_datetime(
            df_forecast_14d["data"] if not df_forecast_14d.empty else df_clima["data"]
        )
        max_dt = ref_dates.max()
        ano_safra_alvo = int(max_dt.year + 1 if max_dt.month >= 10 else max_dt.year)

    total_window_days = 182
    clima_dt = pd.to_datetime(df_clima["data"]) if not df_clima.empty else pd.Series(dtype="datetime64[ns]")
    fc_dt = pd.to_datetime(df_forecast_14d["data"]) if not df_forecast_14d.empty else pd.Series(dtype="datetime64[ns]")

    safra_start = pd.Timestamp(year=ano_safra_alvo - 1, month=10, day=1)
    safra_end = pd.Timestamp(year=ano_safra_alvo, month=3, day=31)

    rows = []
    for _, mun in df_municipios.iterrows():
        cod = mun["codigo_ibge"]
        hist_m = df_safra_hist[df_safra_hist["codigo_ibge"] == cod]
        if hist_m.empty:
            continue

        obs_m = pd.DataFrame()
        if not df_clima.empty:
            mask_obs = (df_clima["codigo_ibge"] == cod) & (clima_dt >= safra_start) & (clima_dt <= safra_end)
            obs_m = df_clima[mask_obs].copy()

        fc_m = pd.DataFrame()
        if not df_forecast_14d.empty:
            mask_fc = (df_forecast_14d["codigo_ibge"] == cod) & (fc_dt >= safra_start) & (fc_dt <= safra_end)
            fc_m = df_forecast_14d[mask_fc].copy()

        known = pd.concat([obs_m, fc_m], ignore_index=True)
        if not known.empty:
            known = known.drop_duplicates(subset=["data"], keep="first")

        n_obs = int(len(obs_m))
        n_fc = int(len(fc_m))
        n_known = min(int(len(known)), total_window_days)
        n_sim = max(total_window_days - n_known, 0)
        frac_sim = n_sim / float(total_window_days)

        if not known.empty:
            k_chuva = float(known["precipitacao_mm"].sum())
            k_et0 = float(known["et0_mm"].sum())
            k_bal = float(known["balanco_hidrico_mm"].sum())
            k_def = float(np.minimum(known["balanco_hidrico_mm"], 0.0).abs().sum())
            k_secos = float((known["precipitacao_mm"] < 1.0).sum())
            k_calor = float((known["temp_max_c"] >= 32.0).sum())
            k_gdd = float(known["gdd_base10"].sum())
            k_temp = float(known["temp_media_c"].mean())
        else:
            k_chuva = k_et0 = k_bal = k_def = k_secos = k_calor = k_gdd = 0.0
            k_temp = float(hist_m["temp_media_safra"].median())

        scenario_specs = {
            "p10_seco": (0.10, 0.90),
            "p50_base": (0.50, 0.50),
            "p90_chuvoso": (0.90, 0.10),
        }
        preds_map: Dict[str, float] = {}
        for scen_key, (q_rain, q_stress) in scenario_specs.items():
            feat = {
                "chuva_safra_mm": k_chuva + frac_sim * float(hist_m["chuva_safra_mm"].quantile(q_rain)),
                "et0_safra_mm": k_et0 + frac_sim * float(hist_m["et0_safra_mm"].quantile(q_stress)),
                "balanco_hidrico_safra_mm": k_bal + frac_sim * float(hist_m["balanco_hidrico_safra_mm"].quantile(q_rain)),
                "deficit_acumulado_mm": k_def + frac_sim * float(hist_m["deficit_acumulado_mm"].quantile(q_stress)),
                "dias_secos_safra": k_secos + frac_sim * float(hist_m["dias_secos_safra"].quantile(q_stress)),
                "dias_calor_extremo": k_calor + frac_sim * float(hist_m["dias_calor_extremo"].quantile(q_stress)),
                "gdd_safra": k_gdd + frac_sim * float(hist_m["gdd_safra"].quantile(0.50)),
                "temp_media_safra": (1.0 - frac_sim) * k_temp + frac_sim * float(hist_m["temp_media_safra"].quantile(q_stress)),
                "latitude": float(mun["latitude"]),
            }
            X_scen = pd.DataFrame([feat])[FEATURE_COLS]
            preds_map[scen_key] = float(model.predict(X_scen)[0])

        vals = sorted([preds_map["p10_seco"], preds_map["p50_base"], preds_map["p90_chuvoso"]])
        rows.append(
            {
                "codigo_ibge": cod,
                "ano_safra": ano_safra_alvo,
                "modelo": model_name,
                "p10_seco_kg_ha": round(vals[0], 1),
                "p50_base_kg_ha": round(vals[1], 1),
                "p90_chuvoso_kg_ha": round(vals[2], 1),
                "amplitude_risco_kg_ha": round(vals[2] - vals[0], 1),
                "dias_observados": n_obs,
                "dias_previsao_14d": n_fc,
                "dias_simulados": n_sim,
            }
        )

    df_cenarios = pd.DataFrame(rows)
    if output_path is not None and not df_cenarios.empty:
        _plot_safra_scenarios(df_cenarios, df_municipios, output_path)
    return df_cenarios


def _plot_safra_scenarios(
    df_cenarios: pd.DataFrame,
    df_municipios: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plota gráfico de faixa (dumbbell P10-P50-P90) de produtividade projetada por polo."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name_map = {r["codigo_ibge"]: f"{r['nome']}/{r['uf']}" for _, r in df_municipios.iterrows()}
    df = df_cenarios.copy()
    df["polo"] = df["codigo_ibge"].map(name_map)
    df = df.sort_values("p50_base_kg_ha")

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    y_pos = np.arange(len(df))
    ax.hlines(y=y_pos, xmin=df["p10_seco_kg_ha"], xmax=df["p90_chuvoso_kg_ha"], color="#94a3b8", linewidth=3)
    ax.scatter(df["p10_seco_kg_ha"], y_pos, color="#b91c1c", s=65, zorder=3, label="P10 (Cenário Seco)")
    ax.scatter(df["p50_base_kg_ha"], y_pos, color="#0f766e", s=75, zorder=4, label="P50 (Cenário Base)")
    ax.scatter(df["p90_chuvoso_kg_ha"], y_pos, color="#15803d", s=65, zorder=3, label="P90 (Cenário Chuvoso)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["polo"])
    ax.set_xlabel("Rendimento Projetado de Soja (kg/ha)")
    ano_s = int(df["ano_safra"].iloc[0])
    ax.set_title(f"Simulação de Cenários da Safra {ano_s - 1}/{str(ano_s)[-2:]} (Observado + 14d + Histórico)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_yield_oot(
    combined: pd.DataFrame,
    model,
    model_name: str,
    metrics: Dict[str, float | str],
    output_path: Path,
) -> None:
    """Salva figura com Real vs Previsto (OOT) e impacto das variáveis climáticas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Painel 1: Real vs Previsto
    tr = combined[combined["conjunto"] == "train"]
    te = combined[combined["conjunto"] == "oot_test"]
    axes[0].scatter(tr["rendimento_real_kg_ha"], tr["rendimento_previsto_kg_ha"], alpha=0.45, color="#64748b", label="Treino")
    axes[0].scatter(te["rendimento_real_kg_ha"], te["rendimento_previsto_kg_ha"], alpha=0.9, color="#15803d", s=55, label="Teste OOT")
    lims = [
        min(combined["rendimento_real_kg_ha"].min(), combined["rendimento_previsto_kg_ha"].min()) - 150,
        max(combined["rendimento_real_kg_ha"].max(), combined["rendimento_previsto_kg_ha"].max()) + 150,
    ]
    axes[0].plot(lims, lims, "--", color="#18181b", linewidth=1)
    axes[0].set_xlabel("Rendimento Real IBGE (kg/ha)")
    axes[0].set_ylabel("Rendimento Previsto (kg/ha)")
    axes[0].set_title(
        f"{model_name} (OOT) | MAE: {metrics['oot_mae_kg_ha']} kg/ha | MAPE: {metrics['oot_mape_pct']}%"
    )
    axes[0].legend()

    # Painel 2: Importância / Coeficientes padronizados
    if model_name == "LightGBM":
        imp = np.asarray(model.feature_importances_, dtype=float)
        xlabel = "Importância (Splits LightGBM)"
    else:
        imp = np.abs(model.named_steps["reg"].coef_)
        xlabel = "|Coeficiente Padronizado| (Ridge)"

    order = np.argsort(imp)
    axes[1].barh([FEATURE_COLS[i] for i in order], imp[order], color="#0f766e")
    axes[1].set_xlabel(xlabel)
    axes[1].set_title("Impacto das Variáveis Climáticas na Soja")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
