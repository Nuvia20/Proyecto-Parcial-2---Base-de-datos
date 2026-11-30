"""Genera 3 BDs SQLite sintéticas con el MISMO esquema y las mismas suciedades que las reales (para probar el pipeline)."""
import sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/synth"); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
SENT = [-999.0, -50.0, 999999.9]

def dirty_num(s, frac=0.03):
    s = s.astype(float).copy(); m = rng.random(len(s)) < frac
    s[m] = np.nan
    m2 = rng.random(len(s)) < frac; s[m2] = rng.choice(SENT, m2.sum())
    return s

def dirty_cat(s, frac=0.05):
    s = pd.Series(s, dtype=object).copy(); m = rng.random(len(s)) < frac
    s[m] = ["  " + str(v).lower() + " " for v in s[m]]
    s[rng.random(len(s)) < frac] = None
    return s

def dup(df, k=0.01): return pd.concat([df, df.sample(frac=k, random_state=1)], ignore_index=True)

# ---------------- fintech
nc, nm = N // 8, N // 40
cl = pd.DataFrame({"client_id": np.arange(1, nc + 1), "edad": rng.integers(18, 82, nc),
                   "ingreso_anual": rng.lognormal(12, .5, nc), "score_buro": rng.normal(650, 80, nc).clip(300, 850),
                   "antiguedad_meses": rng.integers(1, 180, nc),
                   "segmento": rng.choice(["Masivo", "Preferente", "Banca_Privada"], nc, p=[.65, .25, .10])})
cl["ingreso_anual"] = dirty_num(cl["ingreso_anual"]); cl["score_buro"] = dirty_num(cl["score_buro"]); cl["segmento"] = dirty_cat(cl["segmento"])
mccs = ["Viajes", "Cripto", "Retail", "Comida", "Salud", "Juegos"]
co = pd.DataFrame({"merchant_id": np.arange(1, nm + 1), "categoria_mcc": rng.choice(mccs, nm),
                   "pais": rng.choice(["MX", "US", "BR", "ES"], nm), "riesgo_historico": rng.beta(2, 8, nm)})
co["categoria_mcc"] = dirty_cat(co["categoria_mcc"]); co["pais"] = dirty_cat(co["pais"]); co["riesgo_historico"] = dirty_num(co["riesgo_historico"])
cid = rng.integers(1, nc + 1, N); mid = rng.integers(1, nm + 1, N)
ts = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, N), unit="m")
monto = rng.lognormal(6, 1.2, N); hora = ts.hour
mc = co.set_index("merchant_id").loc[mid]
logit = -5 + 0.0007 * monto + 1.5 * (hora < 6) + 0.4 * (monto > 1500) * (hora < 6) * 2 + 1.0 * np.isin(mc["categoria_mcc"].astype(str).str.strip().str.lower(), ["cripto", "juegos"]) + 3 * mc["riesgo_historico"].fillna(.2).clip(0, 1).to_numpy()
fraud = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)
flip = rng.random(N) < 0.015; fraud[flip] = 1 - fraud[flip]
tx = pd.DataFrame({"tx_id": np.arange(1, N + 1), "client_id": cid, "merchant_id": mid,
                   "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"), "monto": dirty_num(pd.Series(monto)),
                   "moneda": dirty_cat(rng.choice(["MXN", "USD", "EUR"], N, p=[.75, .17, .08])),
                   "dispositivo": dirty_cat(rng.choice(["Android", "iOS", "Web", "POS_Fisico"], N)),
                   "intentos_pin": rng.choice([0, 1, 2, 3, 4], N, p=[.88, .07, .03, .015, .005]), "is_fraud": fraud})
with sqlite3.connect(out / "fintech_fraud.db") as c:
    dup(cl).to_sql("clientes", c, index=False, if_exists="replace"); co.to_sql("comercios", c, index=False, if_exists="replace")
    dup(tx).to_sql("transacciones", c, index=False, if_exists="replace")

# ---------------- smart grid
zonas = ["Bajio_Manufactura", "Centro_Urbano", "Costa_Turistica", "Norte_Industrial", "Sur_Residencial"]
ns, H = 60, 24 * 60
sub = pd.DataFrame({"substation_id": np.arange(1, ns + 1), "zona": rng.choice(zonas, ns), "capacidad_mw": rng.choice([25., 50., 100., 150.], ns),
                    "anio_instalacion": rng.integers(1995, 2025, ns)})
nclim = N
clima = pd.DataFrame({"clima_id": np.arange(1, nclim + 1), "zona": rng.choice(zonas, nclim), "hora_idx": rng.integers(0, H, nclim),
                      "temperatura_c": rng.normal(26, 7, nclim), "humedad_pct": rng.uniform(20, 95, nclim), "velocidad_viento": rng.gamma(2, 3, nclim)})
clima["zona"] = dirty_cat(clima["zona"]); clima["temperatura_c"] = dirty_num(clima["temperatura_c"]); clima["humedad_pct"] = dirty_num(clima["humedad_pct"])
sid = rng.integers(1, ns + 1, N); hid = rng.integers(0, H, N)
V = rng.normal(127, 5, N); I = rng.gamma(4, 20, N); PF = rng.beta(18, 2, N)
cons = (V * I * PF / 1000 * 8 + rng.normal(0, 5, N)).clip(2)
le = pd.DataFrame({"lectura_id": np.arange(1, N + 1), "substation_id": sid, "zona": dirty_cat(sub.set_index("substation_id").loc[sid, "zona"].to_numpy()),
                   "hora_idx": hid, "voltaje_v": [None if np.isnan(v) else f"{v:.2f} V" for v in dirty_num(pd.Series(V))],
                   "corriente_a": dirty_num(pd.Series(I)), "factor_potencia": dirty_num(pd.Series(PF)), "consumo_kwh": cons})
with sqlite3.connect(out / "smart_grid_energy.db") as c:
    sub.to_sql("subestaciones", c, index=False, if_exists="replace"); dup(clima).to_sql("telemetria_clima", c, index=False, if_exists="replace")
    dup(le).to_sql("lecturas_medidores", c, index=False, if_exists="replace")

# ---------------- e-commerce
nu = N // 4
risk = rng.choice([0, 1, 2], nu, p=[.48, .33, .19])
us = pd.DataFrame({"user_id": np.arange(1, nu + 1), "edad": dirty_num(pd.Series(rng.integers(18, 70, nu))),
                   "canal_adquisicion": dirty_cat(rng.choice(["Email", "Organico", "Paid_Search", "Referido", "Social_Ads"], nu)),
                   "suscripcion_prime": rng.integers(0, 2, nu), "riesgo_abandono": risk})
ns_, no = N, N // 2
su = rng.integers(1, nu + 1, ns_); rs = risk[su - 1]
se = pd.DataFrame({"session_id": np.arange(1, ns_ + 1), "user_id": su, "duracion_seg": dirty_num(pd.Series(rng.gamma(3, 100, ns_) / (1 + .4 * rs))),
                   "paginas_vistas": dirty_num(pd.Series(rng.poisson(6, ns_) / (1 + .3 * rs))),
                   "dispositivo_os": dirty_cat(rng.choice(["Android", "Windows", "iOS", "macOS"], ns_)),
                   "rebote": (rng.random(ns_) < .2 + .15 * rs).astype(int)})
ou = rng.integers(1, nu + 1, no); ro = risk[ou - 1]
oc = pd.DataFrame({"order_id": np.arange(1, no + 1), "user_id": ou, "total_pagado": dirty_num(pd.Series(rng.lognormal(5, .8, no))),
                   "dias_envio": rng.integers(1, 21, no) if False else np.clip(rng.poisson(5 + 2 * ro), 1, 20),
                   "devuelto": (rng.random(no) < .05 + .06 * ro).astype(int),
                   "calificacion_estrellas": dirty_num(pd.Series(rng.choice([1., 2., 3., 4., 5.], no)))})
with sqlite3.connect(out / "ecommerce_churn_ltv.db") as c:
    dup(us).to_sql("usuarios", c, index=False, if_exists="replace"); dup(se).to_sql("sesiones_web", c, index=False, if_exists="replace")
    dup(oc).to_sql("ordenes_compra", c, index=False, if_exists="replace")
print("BDs sintéticas en", out)
