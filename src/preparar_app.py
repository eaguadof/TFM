"""
preparar_app.py · Genera los ficheros pequeños que lee la app de Streamlit.

Se ejecuta desde la carpeta del TFM (en Anaconda Prompt):
    cd C:\\Users\\Elvira\\Documents\\TFM
    python src/preparar_app.py

Lee las tablas del notebook 02, los modelos explicativos fuera de muestra del notebook 04
(modelo_A_<carburante>_oof.joblib) y los modelos predictivos del notebook 06 (modelo_B_<carburante>.joblib),
y escribe en app/datos/:
    - gasolineras.parquet           : una fila por gasolinera con precio actual, si está cara "para lo que es"
                                      y precio previsto a 7 días con su consejo
    - historico_90d.parquet         : precio diario de cada gasolinera en los últimos 90 días
    - mercado.parquet               : precio medio nacional y Brent desde 2021
    - historial_predicciones.parquet: todas las previsiones hechas (para comprobar su error cuando llega el día)
    - monitorizacion.parquet        : error real de esas previsiones frente a "igual que hoy" (cuando ya hay precio)
    - modelos.parquet               : registro de los modelos en uso (versión, datos de entrenamiento, error)
    - actualizaciones.csv           : últimas ejecuciones de actualizar.py
    - resumen.json                  : fecha de los datos, cifras clave, control de actualización y calendario fiscal
La app nunca lee los 69 millones de registros: solo estos ficheros.
"""
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from prediccion import prever   # src/prediccion.py: previsión a 7 días (modelo del notebook 06)
from calidad import calendario_fiscal, control_actualizacion, monitorizacion, registro_modelos   # src/calidad.py

# Rutas (relativas a la carpeta del TFM, que es la carpeta padre de src/)
BASE = Path(__file__).resolve().parents[1]
DIARIO_LIMPIO = BASE / "datos" / "limpios" / "precios_diarios"
FICHERO_EST = BASE / "datos" / "limpios" / "estaciones.parquet"
CARPETA_MOD = BASE / "datos" / "modelado"
CARPETA_MODELOS = BASE / "modelos"
SALIDA = BASE / "app" / "datos"
SALIDA.mkdir(parents=True, exist_ok=True)

# Parámetros
DIAS_HISTORICO = 90      # días de histórico por gasolinera que verá la app
DIAS_PRECIO_VIGENTE = 7  # un precio se considera "actual" si se publicó en los últimos 7 días
DIAS_DIFERENCIAL = 30    # el diferencial frente a la provincia se promedia en los últimos 30 días
UMBRAL_CARA = 3.0        # céntimos/l: ±3 (≈ error del modelo explicativo) para decir que está cara o barata
CARBURANTES = ["gasoleo", "gasolina"]
TIPOS_MODELO = ["Gran operador", "Otras redes", "Independiente", "Supermercado", "Low cost"]
# Acierto de cada consejo en 2026 (notebook 06, paso 10): se muestra en la app
ACIERTO_CONSEJO = {"gasoleo": {"Reposta hoy": 67, "Espera": 59}, "gasolina": {"Reposta hoy": 73, "Espera": 74}}


def ruta(p):
    return Path(p).as_posix()


# 1. Estaciones -------------------------------------------------------------------------------
est = pd.read_parquet(FICHERO_EST)
est = est[est["venta_publica"] & est["coord_valida"]].copy()
print(f"Estaciones de venta al público con coordenadas válidas: {len(est):,}")

# 2. Precios de los últimos días (solo los ficheros de los dos últimos años) -----------------
con = duckdb.connect()
ficheros = sorted(DIARIO_LIMPIO.glob("precios_*.parquet"))[-2:]
lista = "[" + ", ".join(f"'{ruta(f)}'" for f in ficheros) + "]"
ultimo_dia = pd.Timestamp(con.sql(f"SELECT MAX(fecha) AS f FROM read_parquet({lista})").df().iloc[0, 0])
desde = ultimo_dia - pd.Timedelta(days=DIAS_HISTORICO - 1)

hist = con.sql(f"""
    SELECT fecha, ideess, idprovincia,
           CAST(gasoleo AS FLOAT) AS gasoleo, CAST(gasolina AS FLOAT) AS gasolina
    FROM read_parquet({lista})
    WHERE fecha >= DATE '{desde:%Y-%m-%d}'
""").df()
# Diferencial diario frente a la media de la provincia (con todas las gasolineras, como en la tabla A)
for c in CARBURANTES:
    hist[f"{c}_dif"] = hist[c] - hist.groupby(["fecha", "idprovincia"])[c].transform("mean")

hist = hist[hist["ideess"].isin(est["ideess"])]
print(f"Histórico: {len(hist):,} filas del {desde:%d-%m-%Y} al {ultimo_dia:%d-%m-%Y}")

# 3. Precio actual y diferencial medio de cada gasolinera ------------------------------------
recientes = hist[hist["fecha"] > ultimo_dia - pd.Timedelta(days=DIAS_PRECIO_VIGENTE)]
filas = []
for c in CARBURANTES:
    ult = (recientes.dropna(subset=[c]).sort_values("fecha")
           .groupby("ideess").tail(1)[["ideess", "fecha", c]]
           .rename(columns={c: f"precio_{c}", "fecha": f"fecha_{c}"}))
    filas.append(ult.set_index("ideess"))
    dif = (hist[hist["fecha"] > ultimo_dia - pd.Timedelta(days=DIAS_DIFERENCIAL)]
           .groupby("ideess")[f"{c}_dif"].mean().mul(100).rename(f"dif_prov_{c}"))
    filas.append(dif.to_frame())
actual = pd.concat(filas, axis=1).reset_index()

gas = est.merge(actual, on="ideess", how="inner")
gas = gas[gas[["precio_gasoleo", "precio_gasolina"]].notna().any(axis=1)].copy()
print(f"Gasolineras con precio en los últimos {DIAS_PRECIO_VIGENTE} días: {len(gas):,}")

# 4. Competencia del último año calculado ----------------------------------------------------
comp = pd.read_parquet(CARPETA_MOD / "competencia_anual.parquet")
anio_comp = comp["anio"].max()
gas = gas.merge(comp[comp["anio"] == anio_comp].drop(columns="anio"), on="ideess", how="left")

# 5. Precio esperado según el modelo explicativo (notebook 04) -------------------------------
#    El modelo predice el diferencial frente a la media provincial que "le corresponde" a una
#    gasolinera por su marca, ubicación y competencia. Sobreprecio = diferencial real - esperado.
#    IMPORTANTE: cada gasolinera se predice con un modelo que NO la ha visto (modelo_A_<c>_oof.joblib,
#    sección 6.1 del notebook 04). Con el modelo final, que se ha aprendido el precio de cada gasolinera,
#    las caras parecerían "normales". Las gasolineras nuevas (no estaban en 2021-2025) se predicen con la
#    media de los 5 modelos: ninguno las ha visto.
metricas = {}
for c in CARBURANTES:
    f_oof = CARPETA_MODELOS / f"modelo_A_{c}_oof.joblib"
    f_info = CARPETA_MODELOS / f"modelo_A_{c}.json"
    if not f_oof.exists():
        print(f"No hay modelos fuera de muestra para {c} (ejecuta la sección 6.1 del notebook 04): "
              "se omite 'cara para lo que es'")
        continue
    oof = joblib.load(f_oof)
    # El .json se guardaba con la codificación de Windows (cp1252); desde el arreglo del 04, en UTF-8
    try:
        info = json.loads(f_info.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        info = json.loads(f_info.read_text(encoding="cp1252"))
    metricas[c] = info.get("metricas_prueba", {})

    apto = (gas["territorio"] == "Península y Baleares") & gas["tipo_marca"].isin(TIPOS_MODELO) \
        & gas["competidores_3km"].notna()
    X = gas.loc[apto].copy()
    X["marca_top"] = np.where(X["marca"].isin(info["marcas_top"]), X["marca"], "OTRA")
    X["margen"] = X["margen"].fillna("N")
    X["es_24h"] = X["es_24h"].astype(int)
    # Los árboles no extrapolan en el tiempo: se usa el último año con el que se entrenó
    X["anio"] = max(info["anios"])
    X["dist_barata_km"] = X["dist_barata_km"].fillna(comp["dist_barata_km"].max())
    for cat in info["categoricas"]:
        X[cat] = pd.Categorical(X[cat].astype(str), categories=info["categorias"][cat])

    # Predicción de los 5 modelos y, para cada gasolinera, la del modelo que no la vio
    preds = np.column_stack([m.predict(X[info["variables"]]) for m in oof["modelos"]])
    grupo = X["ideess"].map(oof["grupo_de_gasolinera"])            # vacío = gasolinera nueva
    esperado = preds.mean(axis=1)
    conocida = grupo.notna().to_numpy()
    esperado[conocida] = preds[conocida, grupo[conocida].astype(int).to_numpy()]
    gas.loc[apto, f"esperado_{c}"] = esperado

    gas[f"sobreprecio_{c}"] = gas[f"dif_prov_{c}"] - gas[f"esperado_{c}"]
    gas[f"valoracion_{c}"] = pd.cut(gas[f"sobreprecio_{c}"], [-np.inf, -UMBRAL_CARA, UMBRAL_CARA, np.inf],
                                    labels=["Barata para lo que es", "En su precio", "Cara para lo que es"])
    print(f"{c}: precio esperado para {apto.sum():,} gasolineras ({conocida.sum():,} con el modelo que no las vio, "
          f"{(~conocida).sum():,} nuevas con la media de los 5)")
    print(f"   valoración: {gas[f'valoracion_{c}'].value_counts().to_dict()}")

# 6. Previsión a 7 días con el modelo predictivo (notebook 06) -------------------------------
#    src/prediccion.py calcula las variables del último día de la tabla B y aplica modelo_B_<c>.joblib.
#    Precio previsto en surtidor = (precio sin impuestos hoy + cambio previsto + IEH dentro de 7 días)
#                                  × (1 + IVA dentro de 7 días), con los impuestos del calendario fiscal.
prevision, historial_nuevo = {}, []
for c in CARBURANTES:
    if not (CARPETA_MODELOS / f"modelo_B_{c}.joblib").exists():
        print(f"No hay modelo predictivo para {c} (paso 11 del notebook 06): se omite la previsión")
        continue
    prev, info_b = prever(c, BASE)
    fecha_base = prev["fecha"].max()
    gas = gas.merge(prev[["ideess", "precio_previsto", "cambio_previsto_cent", "consejo", "cambio_fiscal"]]
                    .rename(columns={"precio_previsto": f"prev_precio_{c}", "cambio_previsto_cent": f"prev_neto_{c}",
                                     "consejo": f"prev_consejo_{c}", "cambio_fiscal": f"prev_fiscal_{c}"}),
                    on="ideess", how="left")
    # Cambio previsto en el surtidor, frente al precio de ese mismo día (céntimos/l)
    gas = gas.merge(prev[["ideess", "precio_hoy"]].rename(columns={"precio_hoy": "_hoy"}), on="ideess", how="left")
    gas[f"prev_cambio_{c}"] = 100 * (gas[f"prev_precio_{c}"] - gas["_hoy"])
    gas = gas.drop(columns="_hoy")

    principal = info_b["modelo_principal"]
    m26 = info_b.get("metricas_2026", {})
    consejos = prev["consejo"].value_counts(normalize=True).mul(100).round(1).to_dict()
    prevision[c] = {
        "fecha_base": f"{fecha_base:%Y-%m-%d}",
        "fecha_objetivo": f"{fecha_base + pd.Timedelta(days=7):%Y-%m-%d}",
        "gasolineras": int(len(prev)),
        "cambio_medio_neto_cent": round(float(prev["cambio_previsto_cent"].mean()), 2),
        "pct_consejo": consejos,
        "hay_cambio_fiscal": bool(prev["cambio_fiscal"].any()),
        "modelo_principal": principal,
        "entrenado_con_datos_hasta": info_b.get("entrenado_con_datos_hasta"),
        "version_modelo": info_b.get("version"),
        "umbral_reposta_cent": info_b["consejo"]["reposta_si_sube_mas_de_cent"],
        "umbral_espera_cent": info_b["consejo"]["espera_si_baja_mas_de_cent"],
        "mae_2026_modelo": m26.get(principal, {}).get("MAE (cént./l)"),
        "mae_2026_ingenua": m26.get("Referencia ingenua", {}).get("MAE (cént./l)"),
        "mejora_2026": m26.get(principal, {}).get("mejora vs ingenua"),
        "acierto_consejo_2026": ACIERTO_CONSEJO[c],
    }
    historial_nuevo.append(prev[["fecha", "ideess", "neto_hoy_cent", "cambio_modelo_cent", "cambio_previsto_cent",
                                 "consejo"]].assign(carburante=c))
    print(f"{c}: previsión para {len(prev):,} gasolineras (datos del {fecha_base:%d-%m-%Y}); "
          f"cambio medio previsto sin impuestos {prevision[c]['cambio_medio_neto_cent']:+.2f} cént.; consejos {consejos}")

# 7. Guardar ---------------------------------------------------------------------------------
columnas = ["ideess", "rótulo", "marca", "tipo_marca", "provincia", "municipio", "latitud", "longitud_wgs84",
            "es_24h", "horario", "competidores_3km", "baratas_3km"]
columnas += [col for col in gas.columns
             if col.split("_")[0] in ("precio", "fecha", "dif", "esperado", "sobreprecio", "valoracion", "prev")]
gas = gas[columnas].rename(columns={"rótulo": "rotulo", "longitud_wgs84": "longitud"})
gas.to_parquet(SALIDA / "gasolineras.parquet", index=False)

hist[["fecha", "ideess", "gasoleo", "gasolina"]].to_parquet(SALIDA / "historico_90d.parquet", index=False)

nacional = pd.read_parquet(CARPETA_MOD / "tabla_brent_nacional.parquet")
nacional = nacional[nacional["fecha"] >= "2021-01-01"][["fecha", "gasoleo_medio", "gasolina_medio", "brent_eur_litro"]]
nacional.to_parquet(SALIDA / "mercado.parquet", index=False)

# Historial de previsiones: se añaden las de hoy (si se repite el mismo día, se sustituyen)
f_hist = SALIDA / "historial_predicciones.parquet"
historial = pd.read_parquet(f_hist) if f_hist.exists() else None
if historial_nuevo:
    historial = pd.concat(([historial] if historial is not None else []) + historial_nuevo, ignore_index=True)
    historial = historial.drop_duplicates(["fecha", "ideess", "carburante"], keep="last")
    historial.to_parquet(f_hist, index=False)
    print(f"Historial de previsiones: {len(historial):,} filas de {historial['fecha'].nunique()} día(s)")

# 8. Gobierno del dato y de los modelos (src/calidad.py) ---------------------------------------
control = control_actualizacion(BASE)
print("\nControl de actualización:")
print(control.to_string(index=False))

modelos = registro_modelos(BASE)
modelos.to_parquet(SALIDA / "modelos.parquet", index=False)

monit = monitorizacion(BASE, historial)
monit.to_parquet(SALIDA / "monitorizacion.parquet", index=False)
if not monit.empty:
    evaluadas = int(monit["evaluadas"].sum())
    print(f"Monitorización: {evaluadas:,} previsiones evaluadas de {int(monit['previsiones'].sum()):,} guardadas"
          + ("" if evaluadas else " (aún no hay precios de los días objetivo)"))

f_log = BASE / "registros" / "actualizaciones.csv"
if f_log.exists():
    pd.read_csv(f_log).tail(30).to_csv(SALIDA / "actualizaciones.csv", index=False)

resumen = {
    "fecha_datos": f"{ultimo_dia:%Y-%m-%d}",
    "gasolineras": int(len(gas)),
    "umbral_cara_cent": UMBRAL_CARA,
    "anio_competencia": int(anio_comp),
    "metricas_modelo_explicativo": metricas,
    "prevision": prevision,
    "control_actualizacion": control.to_dict(orient="records"),
    "calendario_fiscal": calendario_fiscal(BASE),
    "generado": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
}
(SALIDA / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

print("\nFicheros generados en app/datos/:")
for f in sorted(SALIDA.iterdir()):
    print(f"  {f.name:<32} {f.stat().st_size / 1e6:6.1f} MB")
