# Decisões Técnicas (`02-monitor-agro-clima`)

## 1. Persistência Idempotente (PostgreSQL / Supabase + Fallback SQLite)
- **Decisão:** Modelagem estrela (`dim_municipios`, `fact_clima_diario`, `fact_producao_agricola`) com chaves primárias compostas e carga via `UPSERT` (`ON CONFLICT ... DO UPDATE`).
- **Justificativa:** Permite reprocessar janelas históricas ou rodar o cron semanal no GitHub Actions sem jamais duplicar registros. Quando `DATABASE_URL` não está configurada, o pipeline usa SQLite local para facilitar testes e execução offline.

## 2. Indicadores Agrometeorológicos
- **Decisão:** Calcular **Balanço Hídrico** (`precipitacao_mm - et0_mm`) e **Graus-Dia Acumulados** (`GDD base 10°C`) na camada de transformação antes da carga.
- **Justificativa:** Chuva isolada sem evapotranspiração de referência (`ET0`) não mede estresse hídrico real da lavoura.

## 3. Camada Analítica em SQL (`vw_resumo_hidrico_mensal`)
- **Decisão:** Expor agregações mensais diretamente via *View* SQL no banco relacional.
- **Justificativa:** Desacopla o dashboard Streamlit e consultas ad-hoc da lógica de ingestão em Python.
