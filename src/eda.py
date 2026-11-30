"""FASE 2 - Caracterización de variables: perfil, descriptivos, distribuciones, correlaciones y relación con el objetivo."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .common import SEED, save_fig, save_table

sns.set_theme(style="whitegrid", context="notebook")


def characterize(df: pd.DataFrame, name: str, title: str, target: str, num: list[str], cat: list[str],
                 sample: int = 200_000, extra_corr: list[str] | None = None) -> None:
    print(f"\n=== FASE 2 · Caracterización · {title} ===")
    d = df.sample(min(len(df), sample), random_state=SEED)
    cols = num + cat + [target]

    # ---- Tabla: perfil de variables (tipo, % nulos, distintos)
    prof = pd.DataFrame({"tipo": df[cols].dtypes.astype(str),
                         "nulos_pct": df[cols].isna().mean() * 100,
                         "distintos": df[cols].nunique()})
    prof["rol"] = ["numérica"] * len(num) + ["categórica"] * len(cat) + ["objetivo"]
    save_table(prof, f"{name}_perfil", f"Perfil de variables ({title})")

    # ---- Tabla: estadística descriptiva numérica
    desc = df[num].describe(percentiles=[.01, .25, .5, .75, .99]).T
    desc["asimetria"] = df[num].skew()
    save_table(desc, f"{name}_descriptiva", f"Estadística descriptiva de variables numéricas ({title})")

    # ---- Figura: distribución del objetivo
    fig, ax = plt.subplots(figsize=(5.5, 4))
    vc = df[target].value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values, color=sns.color_palette("deep", len(vc)))
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v / len(df):.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel(target); ax.set_ylabel("registros"); ax.set_title("Distribución de la variable objetivo")
    save_fig(fig, f"{name}_objetivo", f"Distribución de la variable objetivo `{target}` ({title})")

    # ---- Figura: porcentaje de nulos
    miss = (df[num + cat].isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(miss) + 1)))
        ax.barh(miss.index[::-1], miss.values[::-1], color="#c0504d")
        ax.set_xlabel("% de nulos tras ETL (centinelas ya convertidos a NaN)")
        save_fig(fig, f"{name}_nulos", f"Porcentaje de valores nulos por variable ({title})")

    # ---- Figura: histogramas (recortados p1-p99 para no aplastar por outliers)
    n = len(num); nc = 4; nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.8 * nr))
    for ax, c in zip(np.ravel(axes), num):
        s = d[c].dropna()
        if len(s):
            lo, hi = s.quantile([.01, .99])
            ax.hist(s.clip(lo, hi), bins=40, color="#4f81bd")
        ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, f"{name}_histogramas", f"Histogramas de variables numéricas, recortados a p1-p99 ({title})")

    # ---- Figura: matriz de correlación (Spearman)
    cc = num + (extra_corr or []) + [target]
    corr = d[cc].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.55 * len(cc) + 4, 0.5 * len(cc) + 3))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(cc) <= 14, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlación de Spearman")
    save_fig(fig, f"{name}_correlacion", f"Matriz de correlación de Spearman ({title})")

    # ---- Figura: boxplots de las 8 numéricas más correlacionadas con el objetivo, por clase
    top = corr[target].drop(target).abs().sort_values(ascending=False).index[:8]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, c in zip(np.ravel(axes), top):
        sns.boxplot(data=d, x=target, y=c, showfliers=False, ax=ax, hue=target, legend=False, palette="deep")
        ax.set_title(c, fontsize=9)
    fig.tight_layout()
    save_fig(fig, f"{name}_boxplots", f"Variables más asociadas al objetivo, por clase ({title})")

    # ---- Figura: categóricas vs objetivo (proporción de clases por categoría)
    for c in cat:
        ct = pd.crosstab(d[c], d[target], normalize="index")
        fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(ct) + 1.5)))
        ct.plot(kind="barh", stacked=True, ax=ax, colormap="viridis")
        ax.set_xlabel("proporción"); ax.set_ylabel(c); ax.legend(title=target, bbox_to_anchor=(1.01, 1))
        save_fig(fig, f"{name}_cat_{c}", f"Proporción de `{target}` por `{c}` ({title})")
