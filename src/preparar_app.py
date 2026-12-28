"""
preparar_app.py · Genera los ficheros pequeños que lee la app.

    python src/preparar_app.py

La app nunca lee los 69 millones de precios: solo lo que este programa deja en app/datos/.
    gasolineras.parquet             una fila por gasolinera: precio actual, si está cara para lo que es y previsión a 7 días
    historico_90d.parquet           precio diario de los últimos 90 días
    historial_predicciones.parquet  todas las previsiones hechas, para comprobarlas cuando llega el día
    monitorizacion.parquet          error real de esas previsiones
    modelos.parquet                 registro de los modelos en uso
    actualizaciones.csv             últimas ejecuciones de actualizar.py
    resumen.json                    fecha de los datos, cifras clave, control de actualización y calendario fiscal
"""
import json

import joblib
import numpy as np
import pandas as pd

from calidad import calendario_vigente, control_actualizacion, monitorizacion, registro_modelos
from comun import CARBURANTES, DATOS, MODELOS, ORDEN_MARCA, PENINSULA, RAIZ, conectar, impuestos, ruta
from variables_modelo import HORIZONTE, Datos, prever

SALIDA = RAIZ / "app" / "datos"
DIAS_HISTORICO = 90          # días de histórico que enseña la app
DIAS_VIGENTE = 7             # un precio es "actual" si tiene como mucho 7 días
DIAS_DIFERENCIAL = 30        # la diferencia con la provincia se promedia en 30 días
DIAS_MODELO = 500            # días que necesita el modelo predictivo para calcular sus variables
UMBRAL_CARA = 3.0            # céntimos/l: es el error medio del modelo explicativo


def leer_historico():
    """Precios de los últimos 90 días y diferencia de cada gasolinera con la media de su provincia."""
    ficheros = [ruta(f) for f in sorted((DATOS / "limpios" / "precios_diarios").glob("precios_*.parquet"))[-2:]]
    hist = conectar().sql(f"""
        SELECT fecha, ideess, gasoleo::FLOAT AS gasoleo, gasolina::FLOAT AS gasolina,
               100 * (gasoleo - AVG(gasoleo) OVER p) AS dif_gasoleo, 100 * (gasolina - AVG(gasolina) OVER p) AS dif_gasolina
        FROM read_parquet({ficheros})
        WHERE fecha > (SELECT MAX(fecha) FROM read_parquet({ficheros})) - INTERVAL {DIAS_HISTORICO} DAY
        WINDOW p AS (PARTITION BY fecha, idprovincia)""").df()
    return hist


def situacion_actual(hist):
    """Una fila por gasolinera con su último precio, su diferencia con la provincia y su competencia."""
    est = pd.read_parquet(DATOS / "limpios" / "estaciones.parquet")
    est = est[est["venta_publica"] & est["coord_valida"]]
    ultimo = hist["fecha"].max()
    columnas = {}
    for c in CARBURANTES:
        reciente = hist[hist["fecha"] > ultimo - pd.Timedelta(days=DIAS_VIGENTE)].dropna(subset=[c]).sort_values("fecha")
        columnas[f"precio_{c}"] = reciente.groupby("ideess")[c].last()
        columnas[f"fecha_{c}"] = reciente.groupby("ideess")["fecha"].last()
        mes = hist[hist["fecha"] > ultimo - pd.Timedelta(days=DIAS_DIFERENCIAL)]
        columnas[f"dif_prov_{c}"] = mes.groupby("ideess")[f"dif_{c}"].mean()
    gas = est.merge(pd.DataFrame(columnas).rename_axis("ideess").reset_index(), on="ideess")
    gas = gas[gas[["precio_gasoleo", "precio_gasolina"]].notna().any(axis=1)]
    competencia = pd.read_parquet(DATOS / "modelado" / "competencia_anual.parquet")
    competencia = competencia[competencia["anio"] == competencia["anio"].max()].drop(columns="anio")
    return gas.merge(competencia, on="ideess", how="left")


def cara_para_lo_que_es(gas, c):
    """Compara la diferencia real de cada gasolinera con la que le correspondería por su marca, ubicación y competencia.
    Cada una se predice con el modelo que no la ha visto; las nuevas, con la media de los 5 modelos (notebook 04, apartado 6)."""
    info = json.loads((MODELOS / f"modelo_A_{c}.json").read_text(encoding="utf-8"))
    guardado = joblib.load(MODELOS / f"modelo_A_{c}_oof.joblib")
    apta = (gas["territorio"] == PENINSULA) & gas["tipo_marca"].isin(ORDEN_MARCA) & gas["competidores_3km"].notna()

    x = gas[apta].copy()
    x["marca_top"] = np.where(x["marca"].isin(info["marcas_top"]), x["marca"], "OTRA")
    x["margen"] = x["margen"].fillna("N")
    x["es_24h"] = x["es_24h"].astype(int)
    x["anio"] = max(info["anios"])                       # el modelo solo conoce los años con los que se entrenó
    x["dist_barata_km"] = x["dist_barata_km"].fillna(gas["dist_barata_km"].max())
    for v in info["categoricas"]:
        x[v] = pd.Categorical(x[v].astype(str), categories=info["categorias"][v])

    previsto = np.column_stack([m.predict(x[info["variables"]]) for m in guardado["modelos"]])
    grupo = x["ideess"].map(guardado["grupo_de_gasolinera"])
    conocida = grupo.notna().to_numpy()
    esperado = previsto.mean(axis=1)
    esperado[conocida] = previsto[conocida, grupo[conocida].astype(int)]

    gas.loc[apta, f"esperado_{c}"] = esperado
    gas[f"sobreprecio_{c}"] = gas[f"dif_prov_{c}"] - gas[f"esperado_{c}"]
    gas[f"valoracion_{c}"] = pd.cut(gas[f"sobreprecio_{c}"], [-np.inf, -UMBRAL_CARA, UMBRAL_CARA, np.inf],
                                    labels=["Barata para lo que es", "En su precio", "Cara para lo que es"])
    print(f"{c}: {gas[f'valoracion_{c}'].value_counts().to_dict()}")
    return info["metricas_prueba"]


def prevision(gas, c):
    """Precio en el surtidor dentro de 7 días, con los impuestos que habrá ese día, y consejo (notebook 06).
    Devuelve la tabla de gasolineras ampliada, las previsiones para el historial y un resumen."""
    info = json.loads((MODELOS / f"modelo_B_{c}.json").read_text(encoding="utf-8"))
    inicio = pd.Timestamp.now().normalize() - pd.Timedelta(days=DIAS_MODELO)
    d = Datos(c, desde=inicio)
    p, cambio_mercado = prever(d, joblib.load(MODELOS / f"modelo_B_{c}.joblib"))
    hoy = d.dias[-1]
    objetivo = hoy + pd.Timedelta(days=HORIZONTE)

    iva, ieh = impuestos([hoy, objetivo], c)
    peninsula = p["ideess"].isin(gas.loc[gas["territorio"] == PENINSULA, "ideess"])
    neto = p["neto_hoy_cent"] + p["cambio_previsto_cent"]
    p[f"prev_precio_{c}"] = np.where(peninsula, (neto / 100 + ieh[1]) * (1 + iva[1]), neto / 100)
    p[f"prev_cambio_{c}"] = 100 * p[f"prev_precio_{c}"] - p["surtidor_hoy_cent"]
    umbral = info["umbral_consejo_cent_surtidor"]
    p["consejo"] = np.select([p[f"prev_cambio_{c}"] > umbral, p[f"prev_cambio_{c}"] < -umbral], ["Reposta hoy", "Espera"], "Sin consejo claro")
    p[f"prev_consejo_{c}"] = p["consejo"]

    cambia_impuesto = bool(iva[0] != iva[1] or ieh[0] != ieh[1])
    resumen = {"fecha_base": f"{hoy:%Y-%m-%d}", "fecha_objetivo": f"{objetivo:%Y-%m-%d}", "gasolineras": len(p),
               "cambio_mercado_neto_cent": round(float(cambio_mercado), 2), "hay_cambio_fiscal": cambia_impuesto, "umbral_cent": umbral,
               "pct_consejo": p["consejo"].value_counts(normalize=True).mul(100).round(1).to_dict(),
               **{k: info[k] for k in ("entrenado_con_datos_hasta", "error_2026", "error_igual_que_hoy_2026", "mejora_2026", "acierto_consejo_2026")}}
    print(f"{c}: previsión para {len(p):,} gasolineras, mercado {cambio_mercado:+.2f} céntimos, consejos {resumen['pct_consejo']}")
    gas = gas.merge(p[["ideess", f"prev_precio_{c}", f"prev_cambio_{c}", f"prev_consejo_{c}"]], on="ideess", how="left")
    historial = p[["fecha", "ideess", "neto_hoy_cent", "cambio_previsto_cent", "consejo"]].assign(carburante=c, modelo="dos pasos")
    return gas, historial, resumen


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    hist = leer_historico()
    gas = situacion_actual(hist)
    ultimo = hist["fecha"].max()
    print(f"{len(gas):,} gasolineras con precio reciente; datos hasta el {ultimo:%d-%m-%Y}")

    metricas, resumenes, nuevas = {}, {}, []
    for c in CARBURANTES:
        metricas[c] = cara_para_lo_que_es(gas, c)
        gas, previsiones, resumenes[c] = prevision(gas, c)
        nuevas.append(previsiones)

    # Historial de previsiones: si se repite un día, valen las últimas
    f_historial = SALIDA / "historial_predicciones.parquet"
    anteriores = [pd.read_parquet(f_historial)] if f_historial.exists() else []
    historial = pd.concat(anteriores + nuevas, ignore_index=True)
    historial["modelo"] = historial["modelo"].fillna("anterior")          # previsiones hechas con el primer modelo
    historial["fecha"] = pd.to_datetime(historial["fecha"])
    historial = historial.drop_duplicates(["fecha", "ideess", "carburante"], keep="last")[nuevas[0].columns]

    prefijos = ("precio_", "fecha_", "dif_prov_", "esperado_", "sobreprecio_", "valoracion_", "prev_")
    columnas = ["ideess", "rótulo", "marca", "tipo_marca", "provincia", "municipio", "latitud", "longitud_wgs84", "es_24h",
                "horario", "competidores_3km", "baratas_3km"] + [c for c in gas.columns if c.startswith(prefijos)]
    gas = gas[columnas].rename(columns={"rótulo": "rotulo", "longitud_wgs84": "longitud"})

    control = control_actualizacion()
    print(control.to_string(index=False))
    gas.to_parquet(SALIDA / "gasolineras.parquet", index=False)
    hist.loc[hist["ideess"].isin(gas["ideess"]), ["fecha", "ideess", "gasoleo", "gasolina"]].to_parquet(SALIDA / "historico_90d.parquet", index=False)
    historial.to_parquet(f_historial, index=False)
    monitorizacion(historial).to_parquet(SALIDA / "monitorizacion.parquet", index=False)
    registro_modelos().to_parquet(SALIDA / "modelos.parquet", index=False)
    registro = RAIZ / "registros" / "actualizaciones.csv"
    if registro.exists():
        pd.read_csv(registro).tail(30).to_csv(SALIDA / "actualizaciones.csv", index=False)
    resumen = {"fecha_datos": f"{ultimo:%Y-%m-%d}", "gasolineras": len(gas), "umbral_cara_cent": UMBRAL_CARA,
               "metricas_modelo_explicativo": metricas, "prevision": resumenes,
               "control_actualizacion": control.to_dict(orient="records"), "calendario_fiscal": calendario_vigente(),
               "generado": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}"}
    (SALIDA / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Datos de la app guardados en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
