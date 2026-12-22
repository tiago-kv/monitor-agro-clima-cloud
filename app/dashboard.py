"""Dashboard interativo em Streamlit para monitoramento climático-agrícola."""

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
    page_title="Monitor Climático-Agrícola",
    layout="wide",
)

st.title("Monitor Climático-Agrícola & Pipeline Cloud")
st.caption("Séries diárias (Open-Meteo) + Produtividade Municipal (IBGE PAM) persistidas em PostgreSQL / SQLite.")

engine = get_engine()

try:
    df_mensal = pd.read_sql("SELECT * FROM vw_resumo_hidrico_mensal ORDER BY ano_mes", engine)
    df_prod = pd.read_sql(
        """
        SELECT m.nome || '/' || m.uf AS polo, p.ano, p.produto, p.quantidade_toneladas, p.rendimento_kg_ha
        FROM fact_producao_agricola p
        JOIN dim_municipios m ON m.codigo_ibge = p.codigo_ibge
        ORDER BY p.ano, polo
        """,
        engine,
    )
except Exception as exc:
    st.error(f"Banco ainda não inicializado. Execute `python src/pipeline.py` primeiro. Detalhe: {exc}")
    st.stop()

if df_mensal.empty:
    st.warning("Sem dados carregados. Rode `python src/pipeline.py` para popular o banco.")
    st.stop()

polos = sorted((df_mensal["municipio"] + "/" + df_mensal["uf"]).unique().tolist())
selecionado = st.selectbox("Selecione o Polo Agrícola", ["Todos"] + polos)

df_view = df_mensal.copy()
df_view["polo"] = df_view["municipio"] + "/" + df_view["uf"]
if selecionado != "Todos":
    df_view = df_view[df_view["polo"] == selecionado]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Chuva Acumulada", f"{df_view['chuva_acumulada_mm'].sum():,.0f} mm")
col2.metric("Evapotranspiração (ET0)", f"{df_view['et0_acumulada_mm'].sum():,.0f} mm")
col3.metric("Balanço Hídrico", f"{df_view['balanco_hidrico_mm'].sum():,.0f} mm")
col4.metric("GDD Acumulado (Base 10°C)", f"{df_view['gdd_acumulado'].sum():,.0f}")

st.subheader("Resumo Hídrico Mensal (SQL View)")
st.dataframe(df_view, use_container_width=True)

if not df_prod.empty:
    st.subheader("Produtividade Municipal de Soja (IBGE PAM)")
    st.dataframe(df_prod, use_container_width=True)
