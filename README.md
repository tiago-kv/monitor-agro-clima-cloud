# Monitor Climático-Agrícola, Alertas 14 Dias & Previsão de Safra (ML)

[![CI](https://github.com/tiago-kv/monitor-agro-clima-cloud/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/monitor-agro-clima-cloud/actions/workflows/ci.yml)
[![DataOps Semanal](https://github.com/tiago-kv/monitor-agro-clima-cloud/actions/workflows/update_pipeline.yml/badge.svg)](https://github.com/tiago-kv/monitor-agro-clima-cloud/actions/workflows/update_pipeline.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PostgreSQL & Supabase](https://img.shields.io/badge/Cloud%20SQL-PostgreSQL%20%7C%20Supabase-336791)
![LightGBM & Streamlit](https://img.shields.io/badge/ML%20%26%20App-LightGBM%20%7C%20Streamlit-15803D)

Pipeline de Engenharia de Dados, Analytics e Machine Learning para monitoramento de **12 polos agrícolas brasileiros** (PR, MT, GO, MS, BA, RS e MA), integrando:
1. **Histórico Climático (Open-Meteo Archive):** `51.492` registros diários (2013–2025) com Balanço Hídrico (`Chuva − ET0`) e Graus-Dia (`GDD base 10°C`).
2. **Previsão Climática 14 Dias (Open-Meteo Forecast):** projeção diária de chuva e ET0 com geração automática de **alertas de déficit hídrico (`ALTO`, `MODERADO`, `BAIXO`)** em SQL (`vw_alertas_deficit_14d`).
3. **Produtividade Municipal (IBGE PAM — 10 anos) + ML (LightGBM vs Ridge):** `120` observações município-safra (2014–2023) com validação temporal **Out-of-Time (OOT)** (`treino <= 2021`, `teste 2022–2023`).
4. **Persistência Idempotente & DataOps:** Star Schema em **PostgreSQL / Supabase** (`UPSERT` via `ON CONFLICT`) com fallback SQLite local, dashboard **Streamlit** em 3 abas e cron semanal no **GitHub Actions**.

---

## Resultados Reais Verificados
* **Ingestão:** `12` municípios · `51.492` registros climáticos · `168` previsões diárias (14d) · `120` safras IBGE (2014–2023).
* **Modelo de Produtividade de Soja (OOT 2022–2023, `N = 24`):**
  * **Modelo vencedor:** `LightGBM`
  * **MAE Out-of-Time:** `501,2 kg/ha` · **MAPE:** `15,79%` · **RMSE:** `597,2 kg/ha`

---

## Evidências Visuais (`outputs/`)

### Alertas de Déficit Hídrico — Próximos 14 Dias
![Alertas de Déficit Hídrico 14 Dias](outputs/previsao_14d_alertas.png)

### Simulação de Cenários da Safra (`P10 / P50 / P90`)
![Cenários de Safra P10 P50 P90](outputs/cenarios_safra_p10_p50_p90.png)

### Previsão de Produtividade da Soja (ML — Validação Out-of-Time)
![ML Produtividade Soja OOT](outputs/ml_produtividade_oot.png)

### Balanço Hídrico Acumulado (Últimos 180 Dias)
![Balanço Hídrico Polos](outputs/balanco_hidrico_polos.png)

### Produtividade Municipal de Soja (IBGE PAM)
![Produtividade IBGE Polos](outputs/produtividade_ibge_polos.png)

---

## Arquitetura do Projeto

```text
02-monitor-agro-clima/
├── .github/workflows/
│   ├── ci.yml                  # Testes automatizados (pytest)
│   └── update_pipeline.yml     # Cron semanal DataOps
├── app/
│   └── dashboard.py            # Dashboard Streamlit (Alertas 14d, Histórico e ML)
├── outputs/                    # Gráficos gerados pelo pipeline
├── sql/
│   └── schema.sql              # Star Schema + vw_resumo_hidrico_mensal + vw_alertas_deficit_14d
├── src/
│   ├── extract.py              # Open-Meteo (Archive + Forecast 14d) + IBGE PAM (10 anos)
│   ├── transform.py            # Balanço hídrico, GDD, alertas 14d e features de safra
│   ├── model.py                # Ridge vs LightGBM em split temporal OOT
│   ├── db.py                   # UPSERT idempotente (PostgreSQL/Supabase ou SQLite)
│   └── pipeline.py             # Orquestrador CLI completo
├── tests/
│   └── test_pipeline.py        # Testes de cálculo, idempotência, alertas 14d e ML OOT
├── DECISOES.md
└── requirements.txt
```

---

## Como Executar

```powershell
# 1. Testes unitários e de idempotência
pytest -v

# 2. Pipeline completo (Histórico + Previsão 14d + IBGE 10 anos + ML)
python src/pipeline.py --start-date 2013-10-01 --end-date 2025-06-30

# 3. Dashboard interativo em Streamlit
streamlit run app/dashboard.py
```
