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
) -> Tuple[Dict[str, float | str], pd.DataFrame]:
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
    return best_metrics, combined[pred_cols]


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
