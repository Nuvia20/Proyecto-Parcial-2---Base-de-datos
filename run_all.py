"""Orquestador: ETL -> Caracterización -> Entrenamiento y preguntas analíticas.

Ejemplos:
    python run_all.py --db-dir data/raw                  # todo, con parámetros de la rúbrica
    python run_all.py --db-dir data/raw --only fraud     # solo una BD
    python run_all.py --db-dir data/raw --skip-etl       # reutiliza data/processed
    python run_all.py --db-dir tests/synth --fast        # prueba rápida con datos sintéticos
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import eda, etl, q_churn, q_energy, q_fraud
from src.common import OUT, load_df, reset_registry

SPECS = {
    "fraud": dict(mod=q_fraud, etl=lambda a: etl.etl_fintech(a.db_dir, a.add_noise), file="fraud",
                  title="Fraude financiero", extra=[], epochs=100),
    "churn": dict(mod=q_churn, etl=lambda a: etl.etl_ecommerce(a.db_dir, a.add_noise), file="churn",
                  title="Abandono e-commerce", extra=[], epochs=60),
    "energy": dict(mod=q_energy, etl=lambda a: etl.etl_energy(a.db_dir, a.q_elevada, a.q_critica, a.label_mode, a.add_noise),
                   file="energy", title="Red eléctrica", extra=["consumo_kwh"], epochs=120),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default="data/raw", help="carpeta con los 3 archivos .db")
    ap.add_argument("--only", choices=list(SPECS), nargs="*")
    ap.add_argument("--skip-etl", action="store_true")
    ap.add_argument("--sample", type=int, default=500_000, help="filas estratificadas usadas para entrenar")
    ap.add_argument("--epochs", type=int, default=None, help="épocas de la red neuronal (mínimo exigido: 50)")
    ap.add_argument("--n-estimators", type=int, default=1000, help="techo de árboles XGBoost (800-1000)")
    ap.add_argument("--add-noise", type=float, default=0.0, help="fracción de filas con ruido gaussiano extra (Fase 1)")
    ap.add_argument("--q-elevada", type=float, default=0.75)
    ap.add_argument("--q-critica", type=float, default=0.95)
    ap.add_argument("--label-mode", choices=["consumo", "carga_rel"], default="consumo")
    ap.add_argument("--fast", action="store_true", help="prueba de humo (pocas filas/épocas); NO usar para resultados finales")
    a = ap.parse_args()

    if a.fast:
        a.sample, a.n_estimators = 20_000, 60
    names = a.only or list(SPECS)
    if not a.only:
        reset_registry()                     # numeración de figuras/tablas desde 1
    summary = {}
    for nm in names:
        sp = SPECS[nm]; t0 = time.time()
        print(f"\n{'#' * 70}\n# {sp['title'].upper()}\n{'#' * 70}")
        if not a.skip_etl:
            print("FASE 1 · ETL …")
            sp["etl"](a)
        df = load_df(sp["file"])
        eda.characterize(df, nm, sp["title"], sp["mod"].TARGET, sp["mod"].NUM, sp["mod"].CAT, extra_corr=sp["extra"])
        epochs = a.epochs or (6 if a.fast else sp["epochs"])
        if epochs < 50 and not a.fast:
            print("(!) La rúbrica exige >= 50 épocas")
        summary[nm] = sp["mod"].run(df, epochs=epochs, sample=a.sample, n_estimators=a.n_estimators)
        summary[nm]["segundos"] = round(time.time() - t0)
    (OUT / "resumen_ejecucion.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nListo. Resultados en outputs/ (figuras, tablas, registro.json, etl_log.json)")


if __name__ == "__main__":
    main()
