"""Modelos del proyecto: Regresión Logística, XGBoost y Red Neuronal (backpropagation, historial por época)."""
from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .common import SEED


# --------------------------------------------------------------------------- preprocesamiento
def clean_names(names) -> list[str]:
    return [re.sub(r"[\[\]<>]", "_", str(n)) for n in names]


def make_prep(num: list[str], cat: list[str], kind: str = "linear") -> ColumnTransformer:
    """linear: imputación mediana + indicadores de nulo + estandarización + OHE (LR, Red Neuronal, PCA).
    tree: numéricas sin tocar (XGBoost maneja NaN) + OHE."""
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "linear":
        numt = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("sc", StandardScaler())])
    else:
        numt = "passthrough"
    return ColumnTransformer([("num", numt, num), ("cat", ohe, cat)], verbose_feature_names_out=False)


def prep_splits(prep, X: pd.DataFrame, tr, va, te):
    """Ajusta SOLO con train (sin fuga de datos) y transforma val/test."""
    Xtr = prep.fit_transform(X.iloc[tr]).astype(np.float32)
    Xva = prep.transform(X.iloc[va]).astype(np.float32)
    Xte = prep.transform(X.iloc[te]).astype(np.float32)
    return Xtr, Xva, Xte, clean_names(prep.get_feature_names_out())


# --------------------------------------------------------------------------- regresión logística
def train_logreg(X, y, max_iter: int = 300, balanced: bool = False) -> LogisticRegression:
    """max_iter en el rango exigido (150-300). lbfgs, multinomial automático si hay >2 clases."""
    m = LogisticRegression(max_iter=max_iter, solver="lbfgs", class_weight="balanced" if balanced else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(X, y)
    return m


# --------------------------------------------------------------------------- XGBoost
def train_xgb(Xtr, ytr, Xva, yva, n_classes: int = 2, n_estimators: int = 1000, learning_rate: float = 0.05,
              balanced: bool = False, early_stopping_rounds: int = 50, max_depth: int = 6):
    """Techo de 800-1000 árboles con learning_rate=0.05; early stopping sobre validación."""
    from xgboost import XGBClassifier
    params = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                  random_state=SEED, early_stopping_rounds=early_stopping_rounds)
    if n_classes > 2:
        params.update(objective="multi:softprob", eval_metric="mlogloss")
    else:
        params.update(eval_metric=["logloss", "aucpr"])   # early stopping usa la última (aucpr)
    m = XGBClassifier(**params)
    sw = compute_sample_weight("balanced", ytr) if balanced else None
    m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    return m


def xgb_curve(m) -> pd.DataFrame:
    """Curva de aprendizaje (logloss por árbol) de train y validación."""
    ev = m.evals_result()
    key = "logloss" if "logloss" in ev["validation_0"] else "mlogloss"
    return pd.DataFrame({"arbol": np.arange(1, len(ev["validation_0"][key]) + 1),
                         "train_loss": ev["validation_0"][key], "val_loss": ev["validation_1"][key]})


# --------------------------------------------------------------------------- red neuronal
def rebalance_idx(y, ratio: float = 0.5, seed: int = SEED) -> np.ndarray:
    """Sobremuestrea clases minoritarias hasta `ratio` * tamaño de la clase mayoritaria."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max() * ratio)
    parts = []
    for c, n in zip(classes, counts):
        idx = np.where(y == c)[0]
        parts.append(idx if n >= target else np.concatenate([idx, rng.choice(idx, target - n, replace=True)]))
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def overfit_onset(train_loss, val_loss, k: int = 3):
    """Primera época desde la que val_loss SUBE k épocas seguidas mientras train_loss BAJA (divergencia)."""
    tr, va = np.asarray(train_loss), np.asarray(val_loss)
    for i in range(int(np.argmin(va)), len(va) - k):
        if all(va[i + j + 1] > va[i + j] for j in range(k)) and all(tr[i + j + 1] < tr[i + j] for j in range(k)):
            return i + 2          # epochs 1-indexados: la 1ª época con val_loss mayor que el mínimo
    return None


class MLPTrainer:
    """MLP entrenado con backpropagation (Adam). Una llamada a partial_fit = 1 época completa;
    se registran train_loss / val_loss (log-loss) por época y se restauran los pesos de la mejor época."""

    def __init__(self, hidden=(128, 64, 32), lr: float = 1e-3, alpha: float = 1e-4, batch_size: int = 1024):
        self.net = MLPClassifier(hidden_layer_sizes=hidden, solver="adam", learning_rate_init=lr, alpha=alpha,
                                 batch_size=batch_size, random_state=SEED)
        self.history = pd.DataFrame()
        self.best_epoch = None

    def fit(self, Xtr, ytr, Xva, yva, epochs: int = 100, balance: bool = False, verbose: int = 10):
        ytr, yva = np.asarray(ytr), np.asarray(yva)
        classes = np.unique(ytr)
        Xfit, yfit = (Xtr, ytr) if not balance else (lambda ix: (Xtr[ix], ytr[ix]))(rebalance_idx(ytr))
        rng = np.random.default_rng(SEED)
        ev = rng.choice(len(Xtr), min(100_000, len(Xtr)), replace=False)   # submuestra de train para medir loss
        rows, best, best_w = [], None, None
        for ep in range(1, epochs + 1):
            self.net.partial_fit(Xfit, yfit, classes=classes)
            ptr = self.net.predict_proba(Xtr[ev]); pva = self.net.predict_proba(Xva)
            tl = log_loss(ytr[ev], ptr, labels=classes); vl = log_loss(yva, pva, labels=classes)
            if len(classes) == 2:
                vm = average_precision_score(yva, pva[:, 1])
            else:
                vm = f1_score(yva, classes[pva.argmax(1)], average="macro")
            rows.append(dict(epoca=ep, train_loss=tl, val_loss=vl, val_metrica=vm))
            if best is None or vl < best:
                best = vl; self.best_epoch = ep
                best_w = (copy.deepcopy(self.net.coefs_), copy.deepcopy(self.net.intercepts_))
            if verbose and (ep % verbose == 0 or ep == 1):
                print(f"    época {ep:3d}  train_loss={tl:.4f}  val_loss={vl:.4f}")
        self.net.coefs_, self.net.intercepts_ = best_w       # pesos de la época óptima
        self.history = pd.DataFrame(rows)
        self.divergence_epoch = overfit_onset(self.history["train_loss"], self.history["val_loss"])
        return self

    def predict_proba(self, X):
        return self.net.predict_proba(X)


# --------------------------------------------------------------------------- utilidades de evaluación
def perm_importance_auc(predict_proba, X, y_bin, names, cls: int, n_rep: int = 3, n: int = 30000, seed: int = SEED):
    """Caída del ROC-AUC (uno-contra-resto de la clase `cls`) al permutar cada columna."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ys = X[ix], y_bin[ix]
    base = roc_auc_score(ys, predict_proba(Xs)[:, cls])
    res = {}
    for j, nm in enumerate(names):
        drops = []
        for _ in range(n_rep):
            Xp = Xs.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(ys, predict_proba(Xp)[:, cls]))
        res[nm] = float(np.mean(drops))
    return base, pd.Series(res).sort_values(ascending=False)
