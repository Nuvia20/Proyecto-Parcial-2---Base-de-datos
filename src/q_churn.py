"""FASE 3 + Preguntas B (Abandono de clientes). Objetivo multiclase: 0 Bajo, 1 Medio, 2 Alto."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import sample_df, save_fig, save_table, split3
from .models import (MLPTrainer, make_prep, perm_importance_auc, prep_splits, train_logreg, train_xgb)

NUM = ["edad", "suscripcion_prime", "n_sesiones", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio",
       "pct_movil", "n_ordenes", "gasto_total", "ticket_promedio", "dias_envio_prom", "tasa_devoluciones",
       "calificacion_prom"]
CAT = ["canal_adquisicion"]
TARGET = "riesgo_abandono"
KEY = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio_prom", "tasa_devoluciones"]
LBL = {0: "Bajo", 1: "Medio", 2: "Alto"}


def _macro(y, pred):
    return f1_score(y, pred, average="macro")


def run(df: pd.DataFrame, epochs: int = 60, sample: int = 500_000, n_estimators: int = 1000) -> dict:
    print("\n=== FASE 3 · Abandono: entrenamiento ===")
    d = sample_df(df, TARGET, sample)
    y = d[TARGET].to_numpy().astype(int)
    tr, va, te = split3(y)
    X = d[NUM + CAT]
    XLtr, XLva, XLte, nL = prep_splits(make_prep(NUM, CAT, "linear"), X, tr, va, te)
    XTtr, XTva, XTte, nT = prep_splits(make_prep(NUM, CAT, "tree"), X, tr, va, te)

    lr = train_logreg(XLtr, y[tr], 300, balanced=True)
    xg = train_xgb(XTtr, y[tr], XTva, y[va], 3, n_estimators, 0.05, balanced=True)
    nn = MLPTrainer().fit(XLtr, y[tr], XLva, y[va], epochs=epochs, balance=True)
    pred = {"Regresión Logística": lr.predict_proba(XLte).argmax(1),
            "XGBoost": xg.predict_proba(XTte).argmax(1),
            "Red Neuronal": nn.predict_proba(XLte).argmax(1)}
    yte = y[te]

    # ---- resumen general
    rows = []
    for m, p in pred.items():
        pr, rc, f1, _ = precision_recall_fscore_support(yte, p, labels=[0, 1, 2], zero_division=0)
        rows.append({"modelo": m, "macro_F1": _macro(yte, p), "accuracy": float((p == yte).mean()),
                     **{f"recall_{LBL[i]}": rc[i] for i in range(3)},
                     "precision_Medio": pr[1], "F1_Medio": f1[1]})
    save_table(pd.DataFrame(rows).set_index("modelo"), "churn_resumen_modelos",
               "Desempeño en test de los tres modelos (abandono, 3 clases)")

    # ---------------------------------------------------------------- B1
    dd = d.copy()
    rows = []
    for c in NUM:
        s = dd[[c, TARGET]].dropna()
        def auc(a, b):
            m = s[TARGET].isin([a, b]); return roc_auc_score(s.loc[m, TARGET] == a, s.loc[m, c])
        rows.append({"variable": c, "AUC_Medio_vs_Bajo": auc(1, 0), "AUC_Medio_vs_Alto": auc(1, 2),
                     "AUC_Medio_vs_resto": roc_auc_score(s[TARGET] == 1, s[c]),
                     "poder_discr_Medio_vs_Alto": 2 * abs(auc(1, 2) - 0.5),
                     "media_Bajo": s.loc[s[TARGET] == 0, c].mean(), "media_Medio": s.loc[s[TARGET] == 1, c].mean(),
                     "media_Alto": s.loc[s[TARGET] == 2, c].mean()})
    uni = pd.DataFrame(rows).set_index("variable").sort_values("poder_discr_Medio_vs_Alto", ascending=False)
    uni["variable_clave_enunciado"] = uni.index.isin(KEY)
    save_table(uni, "churn_b1_univariado", "B1 · Poder discriminante univariado de la clase Medio (AUC; 0.5 = sin poder)")

    base, perm = perm_importance_auc(xg.predict_proba, XTte, (yte == 1).astype(int), nT, cls=1)
    gain = pd.Series(xg.feature_importances_, index=nT)
    imp = pd.DataFrame({"caida_AUC_permutacion": perm, "importancia_XGB": gain.reindex(perm.index)})
    imp.attrs["AUC_base_Medio_OvR"] = base
    save_table(imp.head(15), "churn_b1_importancia",
               f"B1 · Importancia por permutación para detectar clase Medio (AUC base uno-contra-resto={base:.3f})")
    top = imp["caida_AUC_permutacion"].head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.index, top.values, color=["#e67e22" if i in KEY else "#4f81bd" for i in top.index])
    ax.set_xlabel("Caída de AUC al permutar (clase Medio)")
    ax.set_title("Variables que mejor detectan Riesgo Medio (naranja = variables del enunciado)")
    save_fig(fig, "churn_b1_importancia_fig", "Importancia por permutación para la clase Riesgo Medio (abandono)")

    # ---------------------------------------------------------------- B2: PCA
    pca_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(random_state=42))])
    Ztr = pca_pipe.fit_transform(X.iloc[tr][NUM]); Zva = pca_pipe.transform(X.iloc[va][NUM]); Zte = pca_pipe.transform(X.iloc[te][NUM])
    ev = pca_pipe.named_steps["pca"].explained_variance_ratio_
    var_tab = pd.DataFrame({"varianza_explicada": ev, "acumulada": np.cumsum(ev)},
                           index=[f"PC{i + 1}" for i in range(len(ev))])
    save_table(var_tab, "churn_b2_varianza", f"B2 · Varianza explicada por componente principal (primeros 5 PCs: {ev[:5].sum():.1%})")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(range(1, len(ev) + 1), ev, label="individual"); ax.plot(range(1, len(ev) + 1), np.cumsum(ev), "o-", c="r", label="acumulada")
    ax.axvline(5.5, ls="--", c="gray"); ax.set_xlabel("Componente"); ax.set_ylabel("Varianza explicada"); ax.legend()
    save_fig(fig, "churn_b2_scree", "Scree plot y varianza acumulada del PCA (abandono)")

    K = 5
    lr5 = train_logreg(Ztr[:, :K], y[tr], 300, balanced=True)
    xg5 = train_xgb(Ztr[:, :K], y[tr], Zva[:, :K], y[va], 3, n_estimators, 0.05, balanced=True)
    f_lr_full, f_xg_full = _macro(yte, pred["Regresión Logística"]), _macro(yte, pred["XGBoost"])
    f_lr_5, f_xg_5 = _macro(yte, lr5.predict(Zte[:, :K])), _macro(yte, xg5.predict_proba(Zte[:, :K]).argmax(1))
    cmp = pd.DataFrame({"macro_F1_completo": [f_lr_full, f_xg_full], "macro_F1_5PCs": [f_lr_5, f_xg_5]},
                       index=["Regresión Logística", "XGBoost"])
    cmp["degradacion_abs"] = cmp["macro_F1_completo"] - cmp["macro_F1_5PCs"]
    cmp["degradacion_rel_%"] = 100 * cmp["degradacion_abs"] / cmp["macro_F1_completo"]
    cmp["brecha_XGB_menos_LR"] = [np.nan, 0.0]
    cmp.loc["Regresión Logística", "brecha_XGB_menos_LR"] = f_xg_full - f_lr_full
    cmp.loc["XGBoost", "brecha_XGB_menos_LR"] = f_xg_5 - f_lr_5
    cmp = cmp.rename(columns={"brecha_XGB_menos_LR": "brecha_XGB-LR (fila LR: completo; fila XGB: 5PCs)"})
    save_table(cmp, "churn_b2_degradacion", "B2 · Macro F1 con todas las variables vs solo 5 componentes principales")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    cmp[["macro_F1_completo", "macro_F1_5PCs"]].plot(kind="bar", ax=ax, rot=0); ax.set_ylabel("Macro F1")
    save_fig(fig, "churn_b2_f1", "Macro F1 de Regresión Logística y XGBoost: variables completas vs 5 PCs (abandono)")

    # ---------------------------------------------------------------- B3: FN por canal
    dte = d.iloc[te].reset_index(drop=True)
    out = []
    for m in ("XGBoost", "Regresión Logística"):
        p = pred[m]
        for canal, g in dte.groupby("canal_adquisicion"):
            ix = g.index.to_numpy(); real2 = yte[ix] == 2
            n2 = int(real2.sum()); fn = int((real2 & (p[ix] != 2)).sum())
            out.append({"modelo": m, "canal": canal, "n_reales_Alto": n2, "falsos_negativos": fn,
                        "tasa_FN": fn / n2 if n2 else np.nan})
    fnt = pd.DataFrame(out)
    fnt["pvalor_chi2_canal"] = np.nan
    for m in fnt["modelo"].unique():
        sub = fnt[fnt["modelo"] == m]
        tab = np.c_[sub["falsos_negativos"], sub["n_reales_Alto"] - sub["falsos_negativos"]]
        tab = tab[tab.sum(1) > 0]
        if len(tab) > 1:
            fnt.loc[sub.index, "pvalor_chi2_canal"] = chi2_contingency(tab)[1]
    save_table(fnt.set_index(["modelo", "canal"]), "churn_b3_fn_canal",
               "B3 · Falsos negativos de abandono Alto por canal de adquisición (test)", index=True)
    piv = fnt[fnt["modelo"] == "XGBoost"].set_index("canal")["tasa_FN"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(piv.index, piv.values, color=["#c0504d" if i == piv.index[0] else "#4f81bd" for i in piv.index])
    ax.set_ylabel("Tasa de falsos negativos (clase Alto)"); ax.tick_params(axis="x", rotation=30)
    save_fig(fig, "churn_b3_fn_canal_fig", "Tasa de falsos negativos de abandono Alto por canal, XGBoost (rojo = canal más alto)")
    return {"top_canal_FN": piv.index[0], "pca5_var": float(ev[:5].sum()), "nn_best_epoch": nn.best_epoch}
