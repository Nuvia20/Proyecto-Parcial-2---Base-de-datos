"""FASE 3 + Preguntas A (Detección de Fraude)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .common import (SEED, metrics_at, pick_threshold, sample_df, save_fig, save_table, split3)
from .models import (MLPTrainer, make_prep, prep_splits, train_logreg, train_xgb, xgb_curve)

NUM = ["edad", "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico", "monto_mxn",
       "log_monto_mxn", "intentos_pin", "hora", "dia_semana", "es_madrugada", "es_fin_semana",
       "ratio_monto_ingreso", "monto_vs_cliente"]
CAT = ["moneda", "dispositivo", "categoria_mcc", "pais", "segmento"]
TARGET = "is_fraud"
NAMES = {"lr": "Regresión Logística", "xgb": "XGBoost", "nn": "Red Neuronal"}


def _boot_delta(y, pa, pb, n=100, seed=SEED):
    """IC 95% bootstrap de PR-AUC(pa) - PR-AUC(pb)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        if y[ix].sum() == 0:
            continue
        d.append(average_precision_score(y[ix], pa[ix]) - average_precision_score(y[ix], pb[ix]))
    return np.percentile(d, [2.5, 97.5])


def _xgb_interactions(model, X, names, k=10, n=3000):
    import xgboost as xgb
    ix = np.random.default_rng(SEED).choice(len(X), min(n, len(X)), replace=False)
    dm = xgb.DMatrix(X[ix], feature_names=names)
    kw = {}
    if getattr(model, "best_iteration", None) is not None:
        kw["iteration_range"] = (0, int(model.best_iteration) + 1)
    inter = model.get_booster().predict(dm, pred_interactions=True, **kw)   # (n, F+1, F+1)
    A = 2 * np.abs(inter[:, :-1, :-1]).mean(0)
    iu = np.triu_indices(A.shape[0], k=1)
    s = pd.Series(A[iu], index=[f"{names[i]} × {names[j]}" for i, j in zip(*iu)])
    return s.sort_values(ascending=False).head(k)


def run(df: pd.DataFrame, epochs: int = 100, sample: int = 500_000, n_estimators: int = 1000) -> dict:
    print("\n=== FASE 3 · Fraude: entrenamiento ===")
    d = sample_df(df, TARGET, sample)
    y = d[TARGET].to_numpy().astype(int)
    tr, va, te = split3(y)
    X = d[NUM + CAT]
    XLtr, XLva, XLte, nL = prep_splits(make_prep(NUM, CAT, "linear"), X, tr, va, te)
    XTtr, XTva, XTte, nT = prep_splits(make_prep(NUM, CAT, "tree"), X, tr, va, te)

    print("  Regresión Logística (max_iter=300)…")
    lr = train_logreg(XLtr, y[tr], max_iter=300)
    print(f"  XGBoost (techo {n_estimators} árboles, lr=0.05)…")
    xg = train_xgb(XTtr, y[tr], XTva, y[va], 2, n_estimators, 0.05)
    print(f"  Red Neuronal ({epochs} épocas)…")
    nn = MLPTrainer().fit(XLtr, y[tr], XLva, y[va], epochs=epochs)

    P = {"lr": (lr.predict_proba(XLva)[:, 1], lr.predict_proba(XLte)[:, 1]),
         "xgb": (xg.predict_proba(XTva)[:, 1], xg.predict_proba(XTte)[:, 1]),
         "nn": (nn.predict_proba(XLva)[:, 1], nn.predict_proba(XLte)[:, 1])}
    yva, yte = y[va], y[te]

    # ---------------------------------------------------------------- A2: PR-AUC
    rows = []
    for k, (_, pte) in P.items():
        rows.append({"modelo": NAMES[k], "PR_AUC": average_precision_score(yte, pte),
                     "ROC_AUC": roc_auc_score(yte, pte)})
    t = pd.DataFrame(rows).set_index("modelo")
    base = t.loc[NAMES["lr"], "PR_AUC"]
    t["Δ_PR_AUC_vs_LR"] = t["PR_AUC"] - base
    t["mejora_relativa_%"] = 100 * t["Δ_PR_AUC_vs_LR"] / base
    ci = {k: _boot_delta(yte, P[k][1], P["lr"][1]) for k in ("xgb", "nn")}
    t["IC95_Δ_inf"] = [np.nan if k == "lr" else ci[k][0] for k in P]
    t["IC95_Δ_sup"] = [np.nan if k == "lr" else ci[k][1] for k in P]
    t.attrs["prevalencia"] = float(yte.mean())
    save_table(t, "fraude_prauc", f"A2 · PR-AUC en test por modelo y mejora frente a Regresión Logística (prevalencia={yte.mean():.3f})")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, (_, pte) in P.items():
        pr, rc, _ = precision_recall_curve(yte, pte)
        ax.plot(rc, pr, label=f"{NAMES[k]} (AP={average_precision_score(yte, pte):.3f})")
    ax.axhline(yte.mean(), ls="--", c="gray", label="Azar (prevalencia)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precisión"); ax.legend(); ax.set_title("Curvas Precision-Recall (test)")
    save_fig(fig, "fraude_pr_curves", "Curvas Precision-Recall de los tres modelos en el conjunto de prueba (fraude)")

    # interacciones: segmentación observada
    dd = d.copy()
    p90 = dd["monto_mxn"].quantile(0.90)
    g = dd.groupby("categoria_mcc")[TARGET].agg(["mean", "count"])
    risk_mcc = g[g["count"] >= 200].sort_values("mean", ascending=False).head(3).index.tolist()
    dd["monto_alto"] = (dd["monto_mxn"] >= p90).astype(int)
    dd["madrugada"] = dd["es_madrugada"].astype(int)
    dd["mcc_riesgo"] = dd["categoria_mcc"].isin(risk_mcc).astype(int)
    base_rate = dd[TARGET].mean()
    seg = dd.groupby(["monto_alto", "madrugada", "mcc_riesgo"])[TARGET].agg(tasa_fraude="mean", n="count")
    marg = {c: dd.groupby(c)[TARGET].mean() / base_rate for c in ["monto_alto", "madrugada", "mcc_riesgo"]}
    seg["lift_observado"] = seg["tasa_fraude"] / base_rate
    seg["lift_si_independientes"] = [marg["monto_alto"][a] * marg["madrugada"][b] * marg["mcc_riesgo"][c]
                                     for a, b, c in seg.index]
    seg["sinergia"] = seg["lift_observado"] / seg["lift_si_independientes"]
    seg.attrs["mcc_riesgo"] = risk_mcc
    save_table(seg, "fraude_segmentos",
               f"A2 · Tasa de fraude por combinación monto alto (≥P90) × madrugada (0-5h) × MCC de alto riesgo {risk_mcc}")

    try:
        top = _xgb_interactions(xg, XTte, nT)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(top.index[::-1], top.values[::-1], color="#9b59b6")
        ax.set_xlabel("|interacción| media (contribuciones SHAP-like de XGBoost)")
        ax.set_title("Principales interacciones aprendidas por XGBoost")
        save_fig(fig, "fraude_interacciones", "Top-10 interacciones entre variables aprendidas por XGBoost (fraude)")
        save_table(top.to_frame("interaccion_media_abs"), "fraude_interacciones_tab", "A2 · Top-10 interacciones de XGBoost")
    except Exception as e:  # noqa: BLE001
        print(f"  (!) No se pudieron calcular interacciones de XGBoost: {e}")

    # ---------------------------------------------------------------- A1: umbral operativo
    rows = []
    for k, (pva, pte) in P.items():
        sel = pick_threshold(yva, pva, 0.80, 0.015)
        m = metrics_at(yte, pte, sel["umbral"])
        row = {"modelo": NAMES[k], "factible_en_val": sel["factible"], "umbral_recomendado": sel["umbral"],
               "rango_umbral_factible": (f"[{sel['umbral_min']:.3f}, {sel['umbral_max']:.3f}]" if sel["factible"] else "—"),
               "recall_test": m["recall"], "FPR_test": m["fpr"], "precision_test": m["precision"],
               "cumple_en_test": bool(m["recall"] >= 0.80 and m["fpr"] <= 0.015)}
        if not sel["factible"]:
            row["recall_max_con_FPR<=1.5%"] = sel["recall_con_fpr_max"]
            row["FPR_min_con_recall>=80%"] = sel["fpr_con_recall_min"]
        for thr in (0.65, 0.82):
            mm = metrics_at(yte, pte, thr)
            row[f"recall@{thr}"] = mm["recall"]; row[f"FPR@{thr}"] = mm["fpr"]
        rows.append(row)
    save_table(pd.DataFrame(rows).set_index("modelo"), "fraude_umbral",
               "A1 · Umbral operativo (recall ≥ 80 % y FPR ≤ 1.5 %), elegido en validación y verificado en test; incluye 0.65 y 0.82")

    best = max(P, key=lambda k: average_precision_score(yva, P[k][0]))
    grid = np.linspace(0.01, 0.99, 99)
    sw = pd.DataFrame([metrics_at(yte, P[best][1], t_) for t_ in grid])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(sw["umbral"], sw["recall"], label="Recall"); ax.plot(sw["umbral"], sw["fpr"], label="FPR")
    ax.plot(sw["umbral"], sw["precision"], label="Precisión", alpha=.7)
    ax.axhline(0.80, ls="--", c="green", lw=1); ax.axhline(0.015, ls="--", c="red", lw=1)
    for thr in (0.65, 0.82):
        ax.axvline(thr, ls=":", c="k", lw=1); ax.text(thr, 0.5, f" {thr}", fontsize=8)
    ax.set_xlabel("Umbral de probabilidad"); ax.set_title(f"Barrido de umbral · {NAMES[best]} (test)"); ax.legend()
    save_fig(fig, "fraude_barrido_umbral", f"Barrido de umbral de {NAMES[best]}: recall objetivo 80 % y FPR máximo 1.5 % (líneas punteadas)")

    # ---------------------------------------------------------------- A3: ruido de etiqueta
    h = nn.history
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(h["epoca"], h["train_loss"], label="train_loss"); ax.plot(h["epoca"], h["val_loss"], label="val_loss")
    ax.axvline(nn.best_epoch, ls="--", c="green", label=f"mínimo val_loss (época {nn.best_epoch})")
    if nn.divergence_epoch:
        ax.axvline(nn.divergence_epoch, ls="--", c="red", label=f"divergencia (época {nn.divergence_epoch})")
    ax.set_xlabel("Época"); ax.set_ylabel("Log-loss"); ax.legend(); ax.set_title("Red Neuronal · pérdida por época")
    save_fig(fig, "fraude_nn_loss", "Curvas train_loss vs val_loss de la Red Neuronal; ruido de etiqueta ≈1.5 % (fraude)")
    h2 = h.assign(brecha=h["val_loss"] - h["train_loss"])
    save_table(h2.set_index("epoca"), "fraude_nn_historial", "A3 · Historial por época de la Red Neuronal (fraude)")
    save_table(pd.DataFrame({"mejor_epoca_val_loss": [nn.best_epoch], "epoca_divergencia": [nn.divergence_epoch],
                             "epocas_entrenadas": [len(h)]}), "fraude_nn_resumen",
               "A3 · Época óptima y época de inicio de sobreajuste (criterio: val_loss sube 3 épocas seguidas mientras train_loss baja)", index=False)

    c = xgb_curve(xg)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(c["arbol"], c["train_loss"], label="train"); ax.plot(c["arbol"], c["val_loss"], label="validación")
    ax.set_xlabel("Número de árboles"); ax.set_ylabel("Log-loss"); ax.legend()
    ax.set_title(f"XGBoost · mejor iteración: {getattr(xg, 'best_iteration', len(c))}")
    save_fig(fig, "fraude_xgb_curva", "Curva de aprendizaje de XGBoost (learning_rate=0.05) para fraude")
    return {"lr_n_iter": int(np.max(lr.n_iter_)), "xgb_best_iter": getattr(xg, "best_iteration", None),
            "nn_best_epoch": nn.best_epoch, "nn_divergence": nn.divergence_epoch}
