Proyecto Parcial 2 · Extracción de conocimiento en bases de datos

¿Qué hace el proyecto?

Un solo comando ejecuta todo el flujo en orden:

Fase 1 · ETL: limpia los datos (duplicados, valores centinela, categorías).
Fase 2 · Caracterización: perfil de variables, estadística descriptiva, nulos, correlaciones y gráficas.
Fase 3 · Entrenamiento: entrena los 3 modelos y guarda el historial por época de la red neuronal.
Preguntas analíticas: responde A1–A3, B1–B3 y C1–C3 con tablas y figuras numeradas.
Requisitos
Python 3.10 o superior
Los 3 archivos .db (no vienen en el repositorio)
Cómo ejecutarlo
bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Copiar los 3 archivos .db a la carpeta data/raw/

# 3. Corrida completa (la que se usa para el reporte)
python run_all.py --db-dir data/raw

Otras opciones:

Comando	Para qué sirve
python run_all.py --db-dir data/raw --only fraud	Ejecuta una sola base (fraud, churn o energy)
python run_all.py --db-dir data/raw --skip-etl	Reutiliza los datos ya procesados en data/processed
python tests/make_synthetic_db.py tests/synth && python run_all.py --db-dir tests/synth --fast	Prueba rápida con bases sintéticas

Importante: para los resultados finales usa la corrida completa sin --only. Así las figuras y tablas quedan numeradas de corrido (Figura 1 a 36, Tabla 1 a 25). Con --only la numeración puede cambiar.

Estructura del proyecto
run_all.py                  Orquestador: ETL -> Fase 2 -> Fase 3 -> preguntas
src/
  common.py                 Rutas, numeración de figuras/tablas, limpieza, métricas, umbrales
  etl.py                    Fase 1 (ETL) de las 3 bases
  eda.py                    Fase 2 (caracterización de variables)
  models.py                 Regresión Logística, XGBoost y Red Neuronal
  q_fraud.py                Preguntas A1-A3
  q_churn.py                Preguntas B1-B3
  q_energy.py               Preguntas C1-C3
tests/make_synthetic_db.py  Genera bases sintéticas con el mismo esquema
outputs/
  figuras/                  Gráficas numeradas (Figura N)
  tablas/                   Tablas en CSV numeradas (Tabla N)
  registro.json             Índice de figuras y tablas
  etl_log.json              Resumen del ETL (duplicados, nulos, centinelas)
Configuración de los modelos
Requisito del proyecto	Cómo se cumple
Red Neuronal, mínimo 50 épocas	100 (fraude), 60 (abandono), 120 (energía); se guarda la mejor época según val_loss
Regresión Logística, 150–300 iteraciones	max_iter=300
XGBoost, 800–1,000 árboles, learning_rate=0.05	n_estimators=1000, learning_rate=0.05, parada temprana de 50 rondas
Gráficas enumeradas	Cada imagen lleva su "Figura N" en el pie
Fase 1 con ruido	Opción --add-noise en src/etl.py; ver outputs/etl_log.json
Decisiones y supuestos

Puntos que conviene confirmar con el docente:

Limpieza: los valores centinela -999, -50 y 999999.9 se convierten a nulo; las categorías se normalizan (sin espacios y en minúsculas); los duplicados se eliminan por llave.
Sin fuga de datos: la imputación (mediana más un indicador de nulo) y el escalado se ajustan solo con el conjunto de entrenamiento. XGBoost recibe los nulos directamente.
Particiones: división estratificada 70 % entrenamiento, 15 % validación, 15 % prueba. Los umbrales y la época óptima se eligen en validación; las métricas finales se calculan en prueba.
Energía: la base no trae etiqueta, así que clase_carga se deriva de consumo_kwh (cuantil 75 % = Elevada, 95 % = Crítica). Los parámetros son --q-elevada, --q-critica y --label-mode carga_rel. consumo_kwh no se usa como variable predictora.
Zonas y antigüedad: en C1 las zonas industriales son norte_industrial y bajio_manufactura. En C3, una subestación es antigua si anio_instalacion < 2005.
Fraude: los montos se convierten a MXN con tipo de cambio fijo (USD = 18, EUR = 20). Se puede editar FX_MXN en src/etl.py.
Sobreajuste (A3): se toma como inicio la primera época desde la cual val_loss sube 3 épocas seguidas mientras train_loss baja.
Clases desbalanceadas (abandono y energía): la red neuronal usa sobremuestreo de las clases minoritarias en entrenamiento.