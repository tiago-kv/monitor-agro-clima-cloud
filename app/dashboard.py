"""Dashboard interativo em Streamlit: Alertas 14d, Histórico Hídrico e ML de Safra."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.db import get_engine

load_dotenv()

st.set_page_config(
    page_title="Monitor Climático-Agrícola & ML",
    layout="wide",
)

st.title("Monitor Climático-Agrícola & Previsão de Safra")
st.caption(
    "Open-Meteo (Histórico + Previsão 14 dias) + IBGE PAM (10 anos) + ML de Produtividade (Soja) em PostgreSQL / SQLite."
)

engine = get_engine()

try:
    df_alertas = pd.read_sql("SELECT * FROM vw_alertas_deficit_14d ORDER BY balanco_14d_mm ASC", engine)
    df_mensal = pd.read_sql("SELECT * FROM vw_resumo_hidrico_mensal ORDER BY ano_mes", engine)
    df_ml = pd.read_sql(
        """
        SELECT m.nome || '/' || m.uf AS polo, p.ano, p.modelo, p.conjunto,
               p.rendimento_real_kg_ha, p.rendimento_previsto_kg_ha, p.erro_absoluto_kg_ha
        FROM fact_previsao_safra p
        JOIN dim_municipios m ON m.codigo_ibge = p.codigo_ibge
        ORDER BY p.ano DESC, polo
        """,
        engine,
    )
    df_cenarios = pd.read_sql(
        """
        SELECT m.nome || '/' || m.uf AS polo, c.ano_safra, c.modelo,
               c.p10_seco_kg_ha, c.p50_base_kg_ha, c.p90_chuvoso_kg_ha,
               c.amplitude_risco_kg_ha, c.dias_observados, c.dias_previsao_14d, c.dias_simulados
        FROM fact_cenarios_safra c
        JOIN dim_municipios m ON m.codigo_ibge = c.codigo_ibge
        ORDER BY c.p50_base_kg_ha DESC
        """,
        engine,
    )
except Exception as exc:
    st.error(f"Banco ainda não inicializado. Execute `python src/pipeline.py` primeiro. Detalhe: {exc}")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Alertas 14 Dias (Curto Prazo)",
        "Cenários da Safra (P10/P50/P90)",
        "Previsão de Safra (ML OOT)",
        "Histórico Hídrico (SQL)",
    ]
)

with tab1:
    st.subheader("Projeção Climática e Risco de Déficit Hídrico — Próximos 14 Dias")
    if df_alertas.empty:
        st.info("Sem previsão de 14 dias carregada. Rode `python src/pipeline.py`.")
    else:
        n_alto = int((df_alertas["nivel_alerta"] == "ALTO").sum())
        n_mod = int((df_alertas["nivel_alerta"] == "MODERADO").sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Polos Monitorados", len(df_alertas))
        c2.metric("Alerta ALTO (<= -30 mm)", n_alto)
        c3.metric("Alerta MODERADO (< 0 mm)", n_mod)
        c4.metric("Chuva Média 14d", f"{df_alertas['chuva_14d_mm'].mean():.1f} mm")

        st.dataframe(df_alertas, use_container_width=True)
        img_14d = PROJECT_ROOT / "outputs" / "previsao_14d_alertas.png"
        if img_14d.exists():
            st.image(str(img_14d), caption="Balanço hídrico projetado para os próximos 14 dias")

with tab2:
    st.subheader("Simulação de Cenários da Safra (Observado + 14d + Percentis Históricos)")
    if df_cenarios.empty:
        st.info("Cenários ainda não gerados. Rode `python src/pipeline.py --use-cached-db`.")
    else:
        s1, s2, s3 = st.columns(3)
        s1.metric("P10 Médio (Cenário Seco)", f"{df_cenarios['p10_seco_kg_ha'].mean():,.0f} kg/ha")
        s2.metric("P50 Médio (Cenário Base)", f"{df_cenarios['p50_base_kg_ha'].mean():,.0f} kg/ha")
        s3.metric("P90 Médio (Cenário Chuvoso)", f"{df_cenarios['p90_chuvoso_kg_ha'].mean():,.0f} kg/ha")

        img_scen = PROJECT_ROOT / "outputs" / "cenarios_safra_p10_p50_p90.png"
        if img_scen.exists():
            st.image(str(img_scen), caption="Faixa de produtividade projetada (P10 / P50 / P90)")
        st.dataframe(df_cenarios, use_container_width=True)

with tab3:
    st.subheader("Estimativa de Rendimento de Soja (kg/ha) — Validação Out-of-Time")
    if df_ml.empty:
        st.info("Modelo ainda não treinado. Rode `python src/pipeline.py` com histórico IBGE.")
    else:
        oot = df_ml[df_ml["conjunto"] == "oot_test"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Modelo Selecionado", str(df_ml["modelo"].iloc[0]))
        m2.metric("MAE Out-of-Time", f"{oot['erro_absoluto_kg_ha'].mean():.1f} kg/ha")
        m3.metric("Observações OOT", len(oot))

        img_ml = PROJECT_ROOT / "outputs" / "ml_produtividade_oot.png"
        if img_ml.exists():
            st.image(str(img_ml), caption="Real vs Previsto (OOT) e impacto das variáveis climáticas")
        st.dataframe(df_ml, use_container_width=True)

with tab4:
    st.subheader("Resumo Hídrico Mensal (View SQL)")
    if not df_mensal.empty:
        df_view = df_mensal.copy()
        df_view["polo"] = df_view["municipio"] + "/" + df_view["uf"]
        polos = sorted(df_view["polo"].unique().tolist())
        selecionado = st.selectbox("Filtrar Polo Agrícola", ["Todos"] + polos)
        if selecionado != "Todos":
            df_view = df_view[df_view["polo"] == selecionado]

        k1, k2, k3 = st.columns(3)
        k1.metric("Chuva Acumulada", f"{df_view['chuva_acumulada_mm'].sum():,.0f} mm")
        k2.metric("ET0 Acumulada", f"{df_view['et0_acumulada_mm'].sum():,.0f} mm")
        k3.metric("Balanço Hídrico", f"{df_view['balanco_hidrico_mm'].sum():,.0f} mm")
        st.dataframe(df_view.tail(60), use_container_width=True)
