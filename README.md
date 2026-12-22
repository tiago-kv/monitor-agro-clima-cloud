# Monitor Climático-Agrícola & Pipeline Cloud

Pipeline de Engenharia de Dados e Analytics para monitoramento agrometeorológico de **5 polos agrícolas brasileiros** (Cascavel/PR, Sorriso/MT, Rio Verde/GO, Ribeirão Preto/SP e Barreiras/BA), integrando séries diárias da **Open-Meteo** e produtividade municipal da **PAM/IBGE SIDRA** com persistência idempotente em **PostgreSQL / Supabase** e automação via **GitHub Actions**.

---

## Arquitetura do Projeto

```text
02-monitor-agro-clima/
├── .github/workflows/
│   ├── ci.yml                  # Testes automatizados (pytest)
│   └── update_pipeline.yml     # Cron semanal DataOps para carga incremental
├── app/
│   └── dashboard.py            # Dashboard interativo em Streamlit
├── outputs/                    # Gráficos gerados pelo pipeline
├── sql/
│   └── schema.sql              # DDL Star Schema + View vw_resumo_hidrico_mensal
├── src/
│   ├── extract.py              # Ingestão resiliente (Open-Meteo + IBGE SIDRA)
│   ├── transform.py            # Balanço hídrico (Chuva - ET0) e Graus-Dia (GDD)
│   ├── db.py                   # UPSERT idempotente (PostgreSQL/Supabase ou SQLite)
│   └── pipeline.py             # Orquestrador CLI e geração de figuras
├── tests/
│   └── test_pipeline.py        # Testes de cálculo e idempotência
├── DECISOES.md
└── requirements.txt
```

---

## Evidências Visuais (`outputs/`)

### Balanço Hídrico Acumulado nos Polos Agrícolas (Jan–Jun 2025)
![Balanço Hídrico Polos](outputs/balanco_hidrico_polos.png)

### Produtividade Municipal de Soja (IBGE PAM 2021–2023)
![Produtividade IBGE Polos](outputs/produtividade_ibge_polos.png)

---

## Como Executar

### 1. Configurar Banco (Opcional: Supabase/PostgreSQL)
Copie `.env.example` para `.env` e informe sua `DATABASE_URL` do Supabase/PostgreSQL (se omitido, o projeto usa SQLite local em `data/agro_monitor.db`).

### 2. Rodar Testes e Pipeline Real
```powershell
pytest -v
python src/pipeline.py --start-date 2025-01-01 --end-date 2025-06-30
```

### 3. Abrir Dashboard Streamlit
```powershell
streamlit run app/dashboard.py
```
