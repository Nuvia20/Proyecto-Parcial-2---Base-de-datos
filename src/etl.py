"""FASE 1 - ETL. Extrae de SQLite, limpia, une y deriva variables. Guarda data/processed/*.parquet.

Problemas de calidad detectados en reporte_esquema.txt y tratados aquí:
  * Filas duplicadas (filas > ids distintos) -> se conserva la primera por llave.
  * Centinelas numéricos (-999, -50, 999999.9) -> NaN.
  * Categorías sucias ('  masivo ' vs 'Masivo') -> strip + lower + snake_case.
  * voltaje_v almacenado como TEXT con sufijo ' V' -> float.
  * Nulos en categóricas -> categoría explícita 'desconocido'; en numéricas se imputan en el pipeline (solo con train).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import (SEED, add_feature_noise, clean_numeric, log_etl, norm_cat, read_table, save_df)

FX_MXN = {"mxn": 1.0, "usd": 18.0, "eur": 20.0}   # SUPUESTO: tipo de cambio fijo (documentar en el informe)
REF_YEAR = 2025


def _dedup(df: pd.DataFrame, key: str, log: dict, name: str) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    log[f"{name}_filas_in"] = n0
    log[f"{name}_duplicados_eliminados"] = n0 - len(df)
    return df


# ============================================================================ FRAUDE
def etl_fintech(db_dir: Path, noise: float = 0.0) -> pd.DataFrame:
    p = Path(db_dir) / "fintech_fraud.db"
    log: dict = {}
    # ---- clientes
    cl = _dedup(read_table(p, "clientes"), "client_id", log, "clientes")
    cl["segmento"] = norm_cat(cl["segmento"])
    for col, lo, hi in [("edad", 18, 100), ("ingreso_anual", 0, None), ("score_buro", 0, 1000)]:
        clean_numeric(cl, col, lo, hi, log)
    # ---- comercios
    co = _dedup(read_table(p, "comercios"), "merchant_id", log, "comercios")
    co["categoria_mcc"] = norm_cat(co["categoria_mcc"])
    co["pais"] = norm_cat(co["pais"])
    clean_numeric(co, "riesgo_historico", 0, None, log)
    # ---- transacciones
    tx = _dedup(read_table(p, "transacciones"), "tx_id", log, "transacciones")
    tx["moneda"] = norm_cat(tx["moneda"])
    tx["dispositivo"] = norm_cat(tx["dispositivo"])
    clean_numeric(tx, "monto", 0.01, None, log)
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce")
    log["timestamps_invalidos"] = int(tx["timestamp"].isna().sum())

    df = tx.merge(cl, on="client_id", how="left").merge(co, on="merchant_id", how="left")
    # ---- variables derivadas
    df["hora"] = df["timestamp"].dt.hour
    df["dia_semana"] = df["timestamp"].dt.dayofweek
    df["es_madrugada"] = (df["hora"] < 6).astype("int8")
    df["es_fin_semana"] = (df["dia_semana"] >= 5).astype("int8")
    fx = df["moneda"].map(FX_MXN)
    df["monto_mxn"] = df["monto"] * fx
    df["log_monto_mxn"] = np.log1p(df["monto_mxn"])
    df["ratio_monto_ingreso"] = df["monto_mxn"] / (df["ingreso_anual"] / 12.0)
    df["ratio_monto_ingreso"] = df["ratio_monto_ingreso"].replace([np.inf, -np.inf], np.nan)
    df["monto_vs_cliente"] = df["monto_mxn"] / df.groupby("client_id")["monto_mxn"].transform("mean")
    for c in ["moneda", "dispositivo", "categoria_mcc", "pais", "segmento"]:
        df[c] = df[c].fillna("desconocido")
    df = df.drop(columns=["timestamp"])
    if noise > 0:
        df = add_feature_noise(df, ["monto_mxn", "ingreso_anual", "score_buro", "riesgo_historico"], noise)
        log["ruido_agregado_frac"] = noise
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    log["filas_finales"] = len(df)
    log["tasa_fraude"] = float(df["is_fraud"].mean())
    log_etl("fintech_fraud", log)
    save_df(df, "fraud")
    return df


# ============================================================================ ENERGÍA
def etl_energy(db_dir: Path, q_elevada: float = 0.75, q_critica: float = 0.95,
               label_mode: str = "consumo", noise: float = 0.0) -> pd.DataFrame:
    """La BD no trae etiqueta de estabilidad: se DERIVA clase_carga (0 nominal, 1 elevada, 2 crítica)
    por cuantiles de consumo_kwh (o de consumo_kwh/capacidad_mw si label_mode='carga_rel').
    consumo_kwh NO se usa como predictor (define el objetivo)."""
    p = Path(db_dir) / "smart_grid_energy.db"
    log: dict = {}
    sub = _dedup(read_table(p, "subestaciones"), "substation_id", log, "subestaciones")
    sub["zona"] = norm_cat(sub["zona"])

    cl = read_table(p, "telemetria_clima")
    cl = _dedup(cl, "clima_id", log, "clima")
    cl["zona"] = norm_cat(cl["zona"])
    for c in ["temperatura_c", "humedad_pct"]:
        clean_numeric(cl, c, None, None, log)
    cl.loc[cl["humedad_pct"] > 100, "humedad_pct"] = np.nan
    cl.loc[cl["humedad_pct"] < 0, "humedad_pct"] = np.nan
    log["clima_filas_sin_zona_descartadas"] = int(cl["zona"].isna().sum())
    cl = (cl.dropna(subset=["zona"]).groupby(["zona", "hora_idx"], as_index=False)
            [["temperatura_c", "humedad_pct", "velocidad_viento"]].mean())  # varias filas por (zona, hora)

    le = _dedup(read_table(p, "lecturas_medidores"), "lectura_id", log, "lecturas")
    le["zona"] = norm_cat(le["zona"])
    le["voltaje_v"] = (le["voltaje_v"].astype("object").astype(str)
                       .str.replace("V", "", regex=False).str.strip())
    clean_numeric(le, "voltaje_v", 0.0, None, log)
    clean_numeric(le, "corriente_a", 0.0, None, log)
    clean_numeric(le, "factor_potencia", 0.0, 1.0, log)
    # recuperar zona nula desde la subestación
    zmap = sub.set_index("substation_id")["zona"]
    zona_sub = le["substation_id"].map(zmap)
    log["zona_recuperada_desde_subestacion"] = int(le["zona"].isna().sum())
    log["zona_inconsistente_con_subestacion"] = int((le["zona"].notna() & (le["zona"] != zona_sub)).sum())
    le["zona"] = le["zona"].fillna(zona_sub)

    df = (le.merge(cl, on=["zona", "hora_idx"], how="left")
            .merge(sub[["substation_id", "capacidad_mw", "anio_instalacion"]], on="substation_id", how="left"))
    df["hora_dia"] = df["hora_idx"] % 24
    df["antiguedad_sub"] = REF_YEAR - df["anio_instalacion"]
    df["es_antigua"] = (df["anio_instalacion"] < 2005).astype("int8")
    df["potencia_aparente_kva"] = df["voltaje_v"] * df["corriente_a"] / 1000.0
    df["potencia_activa_kw"] = df["potencia_aparente_kva"] * df["factor_potencia"]

    base = df["consumo_kwh"] if label_mode == "consumo" else df["consumo_kwh"] / df["capacidad_mw"]
    t1, t2 = float(base.quantile(q_elevada)), float(base.quantile(q_critica))
    df["clase_carga"] = np.select([base >= t2, base >= t1], [2, 1], default=0).astype("int8")
    log["etiqueta"] = {"modo": label_mode, "q_elevada": q_elevada, "q_critica": q_critica,
                       "umbral_elevada": t1, "umbral_critica": t2,
                       "distribucion": df["clase_carga"].value_counts().sort_index().to_dict()}
    df["zona"] = df["zona"].fillna("desconocido")
    if noise > 0:
        df = add_feature_noise(df, ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"], noise)
        log["ruido_agregado_frac"] = noise
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    log["filas_finales"] = len(df)
    log_etl("smart_grid_energy", log)
    save_df(df, "energy")
    return df


# ============================================================================ E-COMMERCE
def etl_ecommerce(db_dir: Path, noise: float = 0.0) -> pd.DataFrame:
    p = Path(db_dir) / "ecommerce_churn_ltv.db"
    log: dict = {}
    us = _dedup(read_table(p, "usuarios"), "user_id", log, "usuarios")
    us["canal_adquisicion"] = norm_cat(us["canal_adquisicion"]).fillna("desconocido")
    clean_numeric(us, "edad", 18, 100, log)

    se = _dedup(read_table(p, "sesiones_web"), "session_id", log, "sesiones")
    se["dispositivo_os"] = norm_cat(se["dispositivo_os"])
    clean_numeric(se, "duracion_seg", 0.0, None, log)
    clean_numeric(se, "paginas_vistas", 0.0, None, log)
    se["movil"] = se["dispositivo_os"].isin(["android", "ios"]).astype(float).where(se["dispositivo_os"].notna())
    ag_s = se.groupby("user_id").agg(
        n_sesiones=("session_id", "count"),
        tasa_rebote=("rebote", "mean"),
        duracion_promedio_sesion=("duracion_seg", "mean"),
        paginas_promedio=("paginas_vistas", "mean"),
        pct_movil=("movil", "mean")).reset_index()

    oc = _dedup(read_table(p, "ordenes_compra"), "order_id", log, "ordenes")
    clean_numeric(oc, "total_pagado", 0.01, None, log)
    clean_numeric(oc, "calificacion_estrellas", 1, 5, log)
    ag_o = oc.groupby("user_id").agg(
        n_ordenes=("order_id", "count"),
        gasto_total=("total_pagado", "sum"),            # proxy de LTV
        ticket_promedio=("total_pagado", "mean"),
        dias_envio_prom=("dias_envio", "mean"),
        tasa_devoluciones=("devuelto", "mean"),
        calificacion_prom=("calificacion_estrellas", "mean")).reset_index()

    df = us.merge(ag_s, on="user_id", how="left").merge(ag_o, on="user_id", how="left")
    df["n_sesiones"] = df["n_sesiones"].fillna(0)
    df["n_ordenes"] = df["n_ordenes"].fillna(0)
    df["gasto_total"] = df["gasto_total"].fillna(0)
    if noise > 0:
        df = add_feature_noise(df, ["tasa_rebote", "duracion_promedio_sesion", "dias_envio_prom",
                                    "tasa_devoluciones", "gasto_total"], noise)
        log["ruido_agregado_frac"] = noise
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    log["filas_finales"] = len(df)
    log["distribucion_riesgo"] = df["riesgo_abandono"].value_counts().sort_index().to_dict()
    log_etl("ecommerce_churn_ltv", log)
    save_df(df, "churn")
    return df
