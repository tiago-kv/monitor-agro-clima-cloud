-- Schema Relacional PostgreSQL / Supabase — Monitor Climático-Agrícola

CREATE TABLE IF NOT EXISTS dim_municipios (
    codigo_ibge VARCHAR(7) PRIMARY KEY,
    nome VARCHAR(120) NOT NULL,
    uf VARCHAR(2) NOT NULL,
    cultura_foco VARCHAR(60) NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    atualizado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fact_clima_diario (
    codigo_ibge VARCHAR(7) NOT NULL REFERENCES dim_municipios(codigo_ibge),
    data DATE NOT NULL,
    temp_max_c DOUBLE PRECISION,
    temp_min_c DOUBLE PRECISION,
    temp_media_c DOUBLE PRECISION,
    precipitacao_mm DOUBLE PRECISION,
    et0_mm DOUBLE PRECISION,
    balanco_hidrico_mm DOUBLE PRECISION,
    gdd_base10 DOUBLE PRECISION,
    PRIMARY KEY (codigo_ibge, data)
);

CREATE TABLE IF NOT EXISTS fact_producao_agricola (
    codigo_ibge VARCHAR(7) NOT NULL REFERENCES dim_municipios(codigo_ibge),
    ano INTEGER NOT NULL,
    produto VARCHAR(80) NOT NULL,
    quantidade_toneladas DOUBLE PRECISION,
    rendimento_kg_ha DOUBLE PRECISION,
    PRIMARY KEY (codigo_ibge, ano, produto)
);

CREATE OR REPLACE VIEW vw_resumo_hidrico_mensal AS
SELECT
    m.codigo_ibge,
    m.nome AS municipio,
    m.uf,
    m.cultura_foco,
    SUBSTR(CAST(c.data AS VARCHAR), 1, 7) AS ano_mes,
    ROUND(CAST(SUM(c.precipitacao_mm) AS NUMERIC), 2) AS chuva_acumulada_mm,
    ROUND(CAST(SUM(c.et0_mm) AS NUMERIC), 2) AS et0_acumulada_mm,
    ROUND(CAST(SUM(c.balanco_hidrico_mm) AS NUMERIC), 2) AS balanco_hidrico_mm,
    ROUND(CAST(AVG(c.temp_media_c) AS NUMERIC), 2) AS temp_media_c,
    ROUND(CAST(SUM(c.gdd_base10) AS NUMERIC), 1) AS gdd_acumulado
FROM fact_clima_diario c
JOIN dim_municipios m ON m.codigo_ibge = c.codigo_ibge
GROUP BY m.codigo_ibge, m.nome, m.uf, m.cultura_foco, SUBSTR(CAST(c.data AS VARCHAR), 1, 7);
