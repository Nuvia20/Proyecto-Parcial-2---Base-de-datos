"""Utilidades compartidas: rutas, numeración de figuras/tablas, limpieza, splits y métricas."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG_DIR = OUT / "figuras"
TAB_DIR = OUT / "tablas"
PROC_DIR = ROOT / "data" / "processed"
for _d in (FIG_DIR, TAB_DIR, PROC_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Valores centinela detectados en el reporte de esquema (min/max de las columnas numéricas)
SENTINELS = (-999.0, -50.0, 999999.9)
REGISTRY = OUT / "registro.json"
ETL_LOG = OUT / "etl_log.json"


# --------------------------------------------------------------------------- numeración
def _load_reg() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {"figuras": [], "tablas": []}


def reset_registry() -> None:
    REGISTRY.write_text(json.dumps({"figuras": [], "tablas": []}), encoding="utf-8")


def _number(kind: str, key: str, caption: str) -> int:
    """Número consecutivo; si la clave ya existe conserva su número (re-ejecución idempotente)."""
    reg = _load_reg()
    for e in reg[kind]:
        if e["key"] == key:
            e["caption"] = caption
            REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
            return e["n"]
    n = len(reg[kind]) + 1
    reg[kind].append({"n": n, "key": key, "caption": caption})
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    return n


def save_fig(fig, key: str, caption: str) -> int:
    n = _number("figuras", key, caption)
    fig.text(0.5, -0.01, f"Figura {n}. {caption}", ha="center", va="top", fontsize=10, style="italic")
    fig.savefig(FIG_DIR / f"figura_{n:02d}_{key}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Figura {n}] {caption}")
    return n


def save_table(df: pd.DataFrame, key: str, caption: str, index: bool = True) -> int:
    n = _number("tablas", key, caption)
    df.to_csv(TAB_DIR / f"tabla_{n:02d}_{key}.csv", index=index, encoding="utf-8-sig")
    print(f"\n[Tabla {n}] {caption}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.round(4).head(25).to_string())
    return n


# --------------------------------------------------------------------------- E/S de datos
def read_table(db_path: Path, table: str) -> pd.DataFrame:
    con = sqlite3.connect(str(db_path))
    try:
        return pd.read_sql_query(f"SELECT * FROM {table}", con)
    finally:
        con.close()


def save_df(df: pd.DataFrame, name: str) -> None:
    try:
        df.to_parquet(PROC_DIR / f"{name}.parquet", index=False)
    except ImportError:  # sin pyarrow
        df.to_pickle(PROC_DIR / f"{name}.pkl")


def load_df(name: str) -> pd.DataFrame:
    p = PROC_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_pickle(PROC_DIR / f"{name}.pkl")


def log_etl(dataset: str, info: dict) -> None:
    log = json.loads(ETL_LOG.read_text(encoding="utf-8")) if ETL_LOG.exists() else {}
    log[dataset] = info
    ETL_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- limpieza
def norm_cat(s: pd.Series) -> pd.Series:
    """'  Banca_Privada ' / 'banca_privada' -> 'banca_privada'; vacío -> NaN."""
    o = s.astype("object")
    m = o.notna()
    o[m] = o[m].astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    o[o == ""] = np.nan
    return o


def clean_numeric(df: pd.DataFrame, col: str, lo=None, hi=None, log: dict | None = None) -> None:
    """Convierte a numérico, centinelas -> NaN y valores fuera de rango [lo, hi] -> NaN."""
    s = pd.to_numeric(df[col], errors="coerce")
    nulos_ini = int(s.isna().sum())
    n_sent = int(s.isin(SENTINELS).sum())
    s = s.mask(s.isin(SENTINELS))
    bad = pd.Series(False, index=s.index)
    if lo is not None:
        bad |= s < lo
    if hi is not None:
        bad |= s > hi
    n_rng = int(bad.sum())
    s = s.mask(bad)
    df[col] = s
    if log is not None:
        log[col] = {"nulos_originales": nulos_ini, "centinelas_a_NaN": n_sent,
                    "fuera_de_rango_a_NaN": n_rng, "nulos_finales": int(s.isna().sum())}


def add_feature_noise(df: pd.DataFrame, cols, frac: float, sigma: float = 0.05, seed: int = SEED) -> pd.DataFrame:
    """Ruido gaussiano aditivo (sigma * std de la columna) sobre una fracción `frac` de filas."""
    rng = np.random.default_rng(seed)
    for c in cols:
        m = (rng.random(len(df)) < frac) & df[c].notna().to_numpy()
        sd = float(df[c].std())
        df.loc[m, c] = df.loc[m, c] + rng.normal(0, sigma * sd, int(m.sum()))
    return df


# --------------------------------------------------------------------------- splits / métricas
def sample_df(df: pd.DataFrame, strat_col: str, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.reset_index(drop=True)
    return df.groupby(strat_col, group_keys=False).sample(frac=n / len(df), random_state=SEED).reset_index(drop=True)


def split3(y, val: float = 0.15, test: float = 0.15, seed: int = SEED):
    """Índices train/val/test estratificados (70/15/15)."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=val + test, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=test / (val + test), stratify=y[tmp], random_state=seed)
    return tr, va, te


def metrics_at(y, p, thr: float) -> dict:
    y = np.asarray(y)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(umbral=thr, recall=rec, fpr=fpr, precision=prec, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def pick_threshold(y, p, min_recall: float = 0.80, max_fpr: float = 0.015) -> dict:
    """Busca umbrales con recall >= min_recall y FPR <= max_fpr (en validación)."""
    y = np.asarray(y)
    fpr, tpr, thr = roc_curve(y, p)
    P, N = (y == 1).sum(), (y == 0).sum()
    tp, fp = tpr * P, fpr * N
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    f1 = 2 * prec * tpr / np.maximum(prec + tpr, 1e-12)
    ok = (tpr >= min_recall) & (fpr <= max_fpr)
    out: dict = {"factible": bool(ok.any())}
    if ok.any():
        idx = np.where(ok)[0]
        best = idx[np.argmax(f1[idx])]
        out.update(umbral=float(thr[best]), umbral_max=float(thr[idx[0]]), umbral_min=float(thr[idx[-1]]))
    else:
        out["fpr_con_recall_min"] = float(fpr[tpr >= min_recall].min())
        out["recall_con_fpr_max"] = float(tpr[fpr <= max_fpr].max())
        out["umbral"] = float(thr[np.argmax(tpr - fpr)])  # compromiso (Youden)
    return out
