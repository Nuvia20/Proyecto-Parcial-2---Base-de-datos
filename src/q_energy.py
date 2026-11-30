"""FASE 3 + Preguntas C (Estabilidad de red eléctrica). Objetivo derivado: 0 Nominal, 1 Elevada, 2 Sobrecarga Crítica."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import sample_df, save_fig, save_table, split3
from .models import MLPTrainer, make_prep, prep_splits, train_logreg, train_xgb

NUM = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento",
       "capacidad_mw", "antiguedad_sub", "hora_dia", "potencia_aparente_kva", "potencia_activa_kw"]
CAT = ["zona"]
TARGET = "clase_carga"
PHYS = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
INDUSTRIAL = ["norte_industrial", "bajio_manufactura"]   # SUPUESTO: zonas "industriales"
EXTRA_CORR = ["consumo_kwh"]


def _rp(y, p, cls=2):
    pr, rc, _, _ = precision_recall_fscore_support(y, p, labels=[cls], zero_division=0)
    return float(rc[0]), float(pr[0])


def run(df: pd.DataFrame, epochs: int = 120, sample: int = 500_000, n_estimators: int = 1000) -> dict:
    print("\n=== FASE 3 · Energía: entrenamiento ===")
    d = sample_df(df, TARGET, sample)
    y = d[TARGET].to_numpy().astype(int)
    tr, va, te = split3(y)
    X = d[NUM + CAT]
    XLtr, XLva, XLte, nL = prep_splits(make_prep(NUM, CAT, "linear"), X, tr, va, te)
    XTtr, XTva, XTte, nT = prep_splits(make_prep(NUM, CAT, "tree"), X, tr, va, te)
    lr = train_logreg(XLtr, y[tr], 300, balanced=True)
    xg = train_xgb(XTtr, y[tr], XTva, y[va], 3, n_estimators, 0.05, balanced=True)
    nn = MLPTrainer().fit(XLtr, y[tr], XLva, y[va], epochs=epochs, balance=True)
    pred = {"Regresión Logística": lr.predict_proba(XLte).argmax(1), "XGBoost": xg.predict_proba(XTte).argmax(1),
            "Red Neuronal": nn.predict_proba(XLte).argmax(1)}
    yte = y[te]
    dte = d.iloc[te].reset_index(drop=True)

    rows = []
    for m, p in pred.items():
        rc, pr = _rp(yte, p)
        rows.append({"modelo": m, "macro_F1": f1_score(yte, p, average="macro"), "accuracy": float((p == yte).mean()),
                     "recall_critica": rc, "precision_critica": pr})
    save_table(pd.DataFrame(rows).set_index("modelo"), "energia_resumen_modelos",
               "Desempeño en test (red eléctrica, 3 clases)")
    h = nn.history
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(h["epoca"], h["train_loss"], label="train_loss"); ax.plot(h["epoca"], h["val_loss"], label="val_loss")
    ax.axvline(nn.best_epoch, ls="--", c="green", label=f"óptimo (época {nn.best_epoch})")
    ax.set_xlabel("Época"); ax.set_ylabel("Log-loss"); ax.legend()
    save_fig(fig, "energia_nn_loss", "Curvas train_loss vs val_loss de la Red Neuronal (red eléctrica)")
    save_table(h.set_index("epoca"), "energia_nn_historial", "Historial por época de la Red Neuronal (red eléctrica)")

    # ---------------------------------------------------------------- C1
    mask = (dte["temperatura_c"] > 30) & dte["zona"].isin(INDUSTRIAL)
    rows = []
    for m, p in pred.items():
        r_sub, p_sub = _rp(yte[mask.to_numpy()], p[mask.to_numpy()]) if mask.sum() else (np.nan, np.nan)
        r_all, p_all = _rp(yte, p)
        rows.append({"modelo": m, "n_filtro": int(mask.sum()), "n_criticos_en_filtro": int((yte[mask.to_numpy()] == 2).sum()),
                     "recall_critica_T>30C_industrial": r_sub, "precision_critica_T>30C_industrial": p_sub,
                     "recall_critica_global": r_all, "precision_critica_global": p_all})
    save_table(pd.DataFrame(rows).set_index("modelo"), "energia_c1",
               f"C1 · Recall y precisión de Sobrecarga Crítica con T>30 °C en zonas {INDUSTRIAL} (test)")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    t = pd.DataFrame(rows).set_index("modelo")[["recall_critica_T>30C_industrial", "precision_critica_T>30C_industrial"]]
    t.columns = ["Recall", "Precisión"]; t.plot(kind="bar", ax=ax, rot=15); ax.set_ylim(0, 1)
    save_fig(fig, "energia_c1_fig", "Recall y precisión de la clase Sobrecarga Crítica con T>30 °C en zonas industriales")

    # ---------------------------------------------------------------- C2: PCA físico
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(random_state=42))])
    Z = pipe.fit_transform(d[PHYS])
    pca = pipe.named_steps["pca"]
    load = pd.DataFrame(pca.components_.T, index=PHYS, columns=[f"PC{i + 1}" for i in range(len(PHYS))])
    save_table(load, "energia_c2_loadings", "C2 · Cargas (loadings) del PCA sobre voltaje, corriente, factor de potencia y temperatura")
    aucs = {}
    for i in range(Z.shape[1]):
        m = d[TARGET].isin([0, 1]).to_numpy()
        aucs[f"PC{i + 1}"] = {"var_explicada": pca.explained_variance_ratio_[i],
                              "AUC_nominal_vs_elevada": roc_auc_score(d.loc[m, TARGET] == 1, Z[m, i]),
                              "AUC_nominal_vs_(elevada+critica)": roc_auc_score(d[TARGET] > 0, Z[:, i])}
    sep = pd.DataFrame(aucs).T
    sep["poder_sep"] = 2 * (sep["AUC_nominal_vs_(elevada+critica)"] - 0.5).abs()
    save_table(sep, "energia_c2_separacion", "C2 · Varianza explicada y capacidad de cada PC para separar carga nominal de elevada")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.heatmap(load, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    save_fig(fig, "energia_c2_loadings_fig", "Mapa de calor de cargas del PCA (variables físicas, red eléctrica)")
    pcs = sep["poder_sep"].idxmax(); ix = int(pcs[2:]) - 1
    s2 = d.sample(min(len(d), 20000), random_state=1).index
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sc = ax.scatter(Z[s2, 0], Z[s2, 1], c=d.loc[s2, TARGET], cmap="viridis", s=4, alpha=.5)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); plt.colorbar(sc, ax=ax, label="clase_carga")
    save_fig(fig, "energia_c2_scatter", f"Proyección PC1-PC2 coloreada por clase de carga (PC con mayor separación: {pcs})")
    corr = d[PHYS + ["potencia_activa_kw", "consumo_kwh"]].corr(method="spearman")["consumo_kwh"].drop("consumo_kwh")
    save_table(corr.to_frame("spearman_con_consumo_kwh"), "energia_c2_fisica",
               "C2 · Correlación de las variables físicas y la potencia activa (V·I·FP) con el consumo")

    # ---------------------------------------------------------------- C3: infraestructura
    dte["error"] = (pred["Red Neuronal"] != yte).astype(int)
    dte["clase_real"] = yte
    dte["pred_nn"] = pred["Red Neuronal"]
    grp = dte.groupby("es_antigua").apply(lambda g: pd.Series({
        "n_test": len(g), "tasa_error_NN": g["error"].mean(),
        "recall_critica_NN": _rp(g["clase_real"].to_numpy(), g["pred_nn"].to_numpy())[0]}), include_groups=False)
    full = d.groupby("es_antigua")[TARGET].agg(freq_critica=lambda s: (s == 2).mean(), n="count")
    t = grp.join(full)
    t.index = ["Moderna (≥2005)" if i == 0 else "Antigua (<2005)" for i in t.index]
    ctab = pd.crosstab(dte["es_antigua"], dte["error"])
    p_err = chi2_contingency(ctab)[1] if ctab.shape == (2, 2) else np.nan
    ctab2 = pd.crosstab(d["es_antigua"], d[TARGET] == 2)
    p_crit = chi2_contingency(ctab2)[1] if ctab2.shape == (2, 2) else np.nan
    by_sub = d.groupby(["substation_id", "es_antigua"])[TARGET].apply(lambda s: (s == 2).mean()).reset_index()
    a = by_sub.loc[by_sub["es_antigua"] == 1, TARGET]; b = by_sub.loc[by_sub["es_antigua"] == 0, TARGET]
    p_mw = mannwhitneyu(a, b)[1] if len(a) > 1 and len(b) > 1 else np.nan
    t["p_chi2_error"] = p_err; t["p_chi2_freq_critica"] = p_crit; t["p_MannWhitney_subestaciones"] = p_mw
    save_table(t, "energia_c3", "C3 · Subestaciones instaladas antes de 2005 vs modernas: error de clasificación y frecuencia de eventos críticos")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    t["tasa_error_NN"].plot(kind="bar", ax=axes[0], rot=0, color="#c0504d"); axes[0].set_title("Tasa de error (NN)")
    t["freq_critica"].plot(kind="bar", ax=axes[1], rot=0, color="#4f81bd"); axes[1].set_title("Frecuencia de Sobrecarga Crítica")
    fig.tight_layout()
    save_fig(fig, "energia_c3_fig", "Error de clasificación y frecuencia de eventos críticos según antigüedad de la subestación")
    return {"nn_best_epoch": nn.best_epoch, "pc_sep": pcs, "p_error": float(p_err), "p_crit": float(p_crit)}
