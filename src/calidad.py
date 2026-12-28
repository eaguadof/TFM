"""
calidad.py · Gobierno del dato y de los modelos. Lo usan el notebook 02 y preparar_app.py.

    control_actualizacion()   hasta qué día llega cada fuente y si está al día
    calendario_vigente()      impuestos en vigor y próximo cambio
    registro_modelos()        qué modelos usa la app, con qué datos se entrenaron y cuánto aciertan
    monitorizacion(hist)      error real de las previsiones ya hechas, frente a "igual que hoy"
"""
import json
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from comun import CARBURANTES, DATOS, MODELOS, PENINSULA, impuestos, leer_calendario, ruta

# Fuente -> (fichero, columna que tiene que tener dato, retraso admitido en días)
FUENTES = {
    "Precios del Ministerio": ("limpios/precios_diarios/*.parquet", "gasoleo", 2),
    "Refinado (EIA)": ("externos/refinados.parquet", "refinado_gasoleo_usd_galon", 5),
    "Tipo de cambio (BCE)": ("externos/brent_eurusd.parquet", "usd_por_eur", 7),
    "Brent (EIA)": ("externos/brent_eurusd.parquet", "brent_usd_barril", 10),
}


def control_actualizacion(hoy=None):
    """Último día de cada fuente, su retraso y su estado (OK / REVISAR)."""
    hoy, filas = hoy or date.today(), []
    for fuente, (fichero, columna, admitido) in FUENTES.items():
        try:
            valor = duckdb.sql(f"SELECT MAX(fecha) AS f FROM '{ruta(DATOS / fichero)}' WHERE {columna} IS NOT NULL").df().iloc[0, 0]
            ultimo = pd.Timestamp(valor).date()
            retraso = (hoy - ultimo).days
        except (duckdb.Error, ValueError):                 # el fichero no existe o está vacío
            ultimo, retraso = None, None
        filas.append({"fuente": fuente, "ultimo_dia": ultimo, "retraso_dias": retraso, "retraso_maximo": admitido,
                      "estado": "OK" if retraso is not None and retraso <= admitido else "REVISAR"})
    return pd.DataFrame(filas)


def calendario_vigente(hoy=None):
    """Impuestos en vigor hoy y próximo cambio del calendario fiscal."""
    hoy, cal = pd.Timestamp(hoy or date.today()), leer_calendario()
    vigente, proximos = cal[cal["desde"] <= hoy].iloc[-1], cal[cal["desde"] > hoy]
    return {"vigente_desde": f"{vigente['desde']:%Y-%m-%d}", "norma": str(vigente["norma"]), "iva": float(vigente["iva"]),
            "ieh_gasoleo": float(vigente["ieh_gasoleo"]), "ieh_gasolina": float(vigente["ieh_gasolina"]),
            "proximo_cambio": None if proximos.empty else f"{proximos.iloc[0]['desde']:%Y-%m-%d}",
            "proximo_norma": None if proximos.empty else str(proximos.iloc[0]["norma"])}


def registro_modelos():
    """Una fila por modelo guardado: para qué se usa, con qué datos se entrenó y cómo se evaluó."""
    filas = []
    for f in sorted(MODELOS.glob("modelo_*.json")):
        info = json.loads(f.read_text(encoding="utf-8"))
        fila = {"modelo": f.stem, "carburante": info["carburante"], "guardado": f"{datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d}"}
        if "metricas_prueba" in info:                                   # notebook 04
            fila.update({"uso en la app": "Cara para lo que es", "tipo": "Explicativo (LightGBM)",
                         "datos hasta": f"{max(info['anios'])}-12-31", "validación": "20 % de gasolineras no vistas",
                         "error (cént./l)": info["metricas_prueba"]["MAE"], "referencia (cént./l)": None, "R²": info["metricas_prueba"]["R2"]})
        else:                                                           # notebook 06
            fila.update({"uso en la app": "Previsión a 7 días y consejo", "tipo": "Predictivo (dos pasos: mercado y gasolinera)",
                         "datos hasta": info["entrenado_con_datos_hasta"], "validación": "Prueba a ciegas, 2026",
                         "error (cént./l)": info["error_2026"], "referencia (cént./l)": info["error_igual_que_hoy_2026"], "R²": None})
        filas.append(fila)
    return pd.DataFrame(filas)


def precio_neto_real(dias):
    """Precio sin impuestos (céntimos/l) de cada gasolinera en los días pedidos."""
    lista = ", ".join(f"DATE '{d:%Y-%m-%d}'" for d in dias)
    real = duckdb.sql(f"""SELECT fecha, ideess, gasoleo, gasolina, territorio = '{PENINSULA}' AS peninsula
                          FROM '{ruta(DATOS / "limpios/precios_diarios/*.parquet")}'
                          JOIN '{ruta(DATOS / "limpios/estaciones.parquet")}' USING (ideess) WHERE fecha IN ({lista})""").df()
    trozos = []
    for c in CARBURANTES:
        iva, ieh = impuestos(real["fecha"], c)
        neto = 100 * np.where(real["peninsula"], real[c] / (1 + iva) - ieh, real[c])
        trozos.append(real[["fecha", "ideess", "peninsula"]].assign(carburante=c, neto_real_cent=neto, surtidor_real_cent=100 * real[c]))
    return pd.concat(trozos, ignore_index=True).dropna()


def surtidor_del_dia(d):
    """Precio en el surtidor (céntimos/l) del día de la previsión, a partir del precio sin impuestos guardado."""
    precio = d["neto_hoy_cent"].copy()
    for c in CARBURANTES:
        iva, ieh = impuestos(d["fecha"], c)
        con_impuestos = (d["carburante"] == c) & d["peninsula"].astype(bool)
        precio = precio.mask(con_impuestos, (d["neto_hoy_cent"] + 100 * ieh) * (1 + iva))
    return precio


def monitorizacion(historial):
    """Compara cada previsión guardada con lo que pasó 7 días después. El error se mide sin impuestos; el acierto del
    consejo, con el precio del surtidor, que es lo que paga el conductor. Una fila por día, carburante y modelo.
    Las previsiones cuyo día objetivo aún no tiene precio quedan con 0 evaluadas."""
    h = historial.assign(fecha=pd.to_datetime(historial["fecha"]))
    h["objetivo"] = h["fecha"] + pd.Timedelta(days=7)
    clave = ["fecha", "carburante", "modelo"]
    resumen = h.groupby(clave).size().rename("previsiones").reset_index()

    real = precio_neto_real(h["objetivo"].drop_duplicates()).rename(columns={"fecha": "objetivo"})
    d = h.merge(real, on=["objetivo", "ideess", "carburante"])
    d["cambio_real"] = d["neto_real_cent"] - d["neto_hoy_cent"]
    d["error_modelo"] = (d["cambio_real"] - d["cambio_previsto_cent"]).abs()
    d["error_ingenua"] = d["cambio_real"].abs()
    cambio_surtidor = (d["surtidor_real_cent"] - surtidor_del_dia(d)).round(3)      # sin restos de decimales
    d["sube"] = (cambio_surtidor > 0).where(d["consejo"] == "Reposta hoy").astype(float)
    d["baja"] = (cambio_surtidor < 0).where(d["consejo"] == "Espera").astype(float)
    evaluado = d.groupby(clave).agg(evaluadas=("error_modelo", "size"), cambio_real_medio=("cambio_real", "mean"),
                                    mae_modelo=("error_modelo", "mean"), mae_ingenua=("error_ingenua", "mean"),
                                    acierto_reposta=("sube", "mean"), acierto_espera=("baja", "mean")).reset_index()
    evaluado["mejora"] = 1 - evaluado["mae_modelo"] / evaluado["mae_ingenua"]
    return resumen.merge(evaluado, on=clave, how="left").fillna({"evaluadas": 0})
