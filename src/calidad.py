"""
calidad.py · Gobierno del dato y de los modelos para la app. Lo usa preparar_app.py.

Tres funciones:
    control_actualizacion(base)   ¿hasta qué día llega cada fuente? ¿está al día o hay que revisarla?
    registro_modelos(base)        qué modelos están en uso, con qué datos se entrenaron y cuánto aciertan
    monitorizacion(base, hist)    error REAL de las previsiones ya hechas, cuando llega el precio de 7 días después,
                                  frente a la referencia "igual que hoy"
"""
import json
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# Retraso máximo admitido (días): los precios deberían llegar hasta ayer; el Brent y los refinados se publican tarde
MAX_RETRASO = {"Precios del Ministerio": 2, "Tabla B (modelo predictivo)": 2, "Brent (EIA)": 10,
               "Tipo de cambio (BCE)": 10, "Refinados (FRED)": 10}
PENINSULA = "Península y Baleares"


def _ultima_fecha(fichero, columna_no_vacia=None):
    """Último día con dato de un Parquet (o de una carpeta de Parquet)."""
    f = Path(fichero)
    if not f.exists():
        return None
    patron = (f / "*.parquet").as_posix() if f.is_dir() else f.as_posix()
    filtro = f"WHERE {columna_no_vacia} IS NOT NULL" if columna_no_vacia else ""
    valor = duckdb.sql(f"SELECT MAX(fecha) AS f FROM '{patron}' {filtro}").df().iloc[0, 0]
    return None if pd.isna(valor) else pd.Timestamp(valor).date()


def control_actualizacion(base, hoy=None):
    """Tabla con el último día de cada fuente, su retraso y su estado (OK / REVISAR).
    Es la misma comprobación que la sección 8 del notebook 02, para enseñarla en la app."""
    base = Path(base)
    hoy = hoy or date.today()
    fuentes = {
        "Precios del Ministerio": _ultima_fecha(base / "datos" / "limpios" / "precios_diarios"),
        "Tabla B (modelo predictivo)": _ultima_fecha(base / "datos" / "modelado" / "tabla_B_diaria.parquet"),
        "Brent (EIA)": _ultima_fecha(base / "datos" / "externos" / "brent_eurusd.parquet", "brent_usd_barril"),
        "Tipo de cambio (BCE)": _ultima_fecha(base / "datos" / "externos" / "brent_eurusd.parquet", "usd_por_eur"),
        "Refinados (FRED)": _ultima_fecha(base / "datos" / "externos" / "refinados.parquet",
                                          "refinado_gasoleo_usd_galon"),
    }
    filas = []
    for fuente, ultimo in fuentes.items():
        retraso = (hoy - ultimo).days if ultimo else None
        filas.append({"fuente": fuente, "ultimo_dia": ultimo, "retraso_dias": retraso,
                      "retraso_maximo": MAX_RETRASO[fuente],
                      "estado": "OK" if retraso is not None and retraso <= MAX_RETRASO[fuente] else "REVISAR"})
    return pd.DataFrame(filas)


def calendario_fiscal(base, hoy=None):
    """Impuestos vigentes hoy y próximo cambio previsto en el calendario fiscal (dato de referencia a mano)."""
    hoy = pd.Timestamp(hoy or date.today())
    cal = pd.read_csv(Path(base) / "datos" / "referencia" / "calendario_fiscal.csv", parse_dates=["desde"])
    cal = cal.sort_values("desde")
    vigente = cal[cal["desde"] <= hoy].iloc[-1]
    proximos = cal[cal["desde"] > hoy]
    return {
        "vigente_desde": f"{vigente['desde']:%Y-%m-%d}", "iva": float(vigente["iva"]),
        "ieh_gasoleo": float(vigente["ieh_gasoleo"]), "ieh_gasolina": float(vigente["ieh_gasolina"]),
        "norma": str(vigente.get("norma", "")),
        "proximo_cambio": None if proximos.empty else f"{proximos.iloc[0]['desde']:%Y-%m-%d}",
        "proximo_norma": None if proximos.empty else str(proximos.iloc[0].get("norma", "")),
        "filas": int(len(cal)),
    }


def registro_modelos(base):
    """Una fila por modelo guardado en modelos/: qué es, con qué datos se entrenó y cómo se evaluó."""
    carpeta = Path(base) / "modelos"
    filas = []
    for f in sorted(carpeta.glob("modelo_*.json")):
        try:
            info = json.loads(f.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            info = json.loads(f.read_text(encoding="cp1252"))
        fichero_modelo = f.with_suffix(".joblib")
        if f.stem.startswith("modelo_A"):
            m = info.get("metricas_prueba", {})
            filas.append({
                "modelo": f.stem, "uso en la app": "Cara para lo que es (5 modelos fuera de muestra)",
                "tipo": "Explicativo (LightGBM)", "carburante": info.get("carburante"),
                "version": f"años {min(info['anios'])}-{max(info['anios'])}" if info.get("anios") else "",
                "datos hasta": f"{max(info['anios'])}-12-31" if info.get("anios") else "",
                "validación": "20 % de gasolineras no vistas",
                "error (cént./l)": m.get("MAE"), "referencia (cént./l)": None, "R²": m.get("R2"),
                "guardado": datetime.fromtimestamp(fichero_modelo.stat().st_mtime).strftime("%Y-%m-%d")
                if fichero_modelo.exists() else "",
            })
        else:
            m = info.get("metricas_2026", {})
            principal = info.get("modelo_principal", "")
            # La app aplica siempre el modelo prudente (umbral y factor del json). En la gasolina el prudente y el
            # reentrenado empatan en 2026 (2,60) y el notebook guardó el otro nombre: se muestra el que se usa.
            if "Modelo prudente" in m:
                principal = "Modelo prudente"
            filas.append({
                "modelo": f.stem, "uso en la app": "Previsión a 7 días y consejo",
                "tipo": f"Predictivo (LightGBM, {principal.lower()})", "carburante": info.get("carburante"),
                "version": info.get("version", ""), "datos hasta": info.get("entrenado_con_datos_hasta", ""),
                "validación": info.get("validacion", "reentrenamiento mensual, prueba 2026"),
                "error (cént./l)": m.get(principal, {}).get("MAE (cént./l)"),
                "referencia (cént./l)": m.get("Referencia ingenua", {}).get("MAE (cént./l)"), "R²": None,
                "guardado": datetime.fromtimestamp(fichero_modelo.stat().st_mtime).strftime("%Y-%m-%d")
                if fichero_modelo.exists() else "",
            })
    return pd.DataFrame(filas)


def monitorizacion(base, historial):
    """Compara cada previsión guardada con lo que pasó de verdad 7 días después (precio sin impuestos).
    Devuelve una fila por día de previsión y carburante: previsiones evaluables, error del modelo, error de
    "igual que hoy" y acierto de los consejos. Las previsiones cuyo día objetivo aún no tiene precio quedan pendientes."""
    base = Path(base)
    if historial is None or historial.empty:
        return pd.DataFrame()
    h = historial.copy()
    h["fecha"] = pd.to_datetime(h["fecha"])
    h["fecha_objetivo"] = h["fecha"] + pd.Timedelta(days=7)

    # Precio real de cada gasolinera el día objetivo (solo los días que ya existen en los datos limpios)
    objetivos = sorted(h["fecha_objetivo"].dt.date.unique())
    lista = ", ".join(f"DATE '{d:%Y-%m-%d}'" for d in objetivos)
    precios = (base / "datos" / "limpios" / "precios_diarios" / "*.parquet").as_posix()
    real = duckdb.sql(f"SELECT fecha, ideess, gasoleo, gasolina FROM '{precios}' WHERE fecha IN ({lista})").df()
    resumen_pendientes = (h.groupby(["fecha", "carburante"]).size().rename("previsiones").reset_index())
    if real.empty:
        resumen_pendientes["evaluadas"] = 0
        return resumen_pendientes

    real = real.melt(id_vars=["fecha", "ideess"], var_name="carburante", value_name="precio_real").dropna()
    real["fecha_objetivo"] = pd.to_datetime(real["fecha"])
    real = real.drop(columns="fecha")

    # Precio sin impuestos del día objetivo, con los impuestos de ese día (solo en la Península y Baleares)
    est = pd.read_parquet(base / "datos" / "limpios" / "estaciones.parquet", columns=["ideess", "territorio"])
    real = real.merge(est, on="ideess", how="left")
    cal = pd.read_csv(base / "datos" / "referencia" / "calendario_fiscal.csv", parse_dates=["desde"]).sort_values("desde")
    for c in ["gasoleo", "gasolina"]:
        sel = real["carburante"] == c
        t = cal.set_index("desde")[["iva", f"ieh_{c}"]].reindex(real.loc[sel, "fecha_objetivo"], method="ffill")
        pen = (real.loc[sel, "territorio"] == PENINSULA).to_numpy()
        real.loc[sel, "neto_real_cent"] = 100 * np.where(
            pen, real.loc[sel, "precio_real"].to_numpy() / (1 + t["iva"].to_numpy()) - t[f"ieh_{c}"].to_numpy(),
            real.loc[sel, "precio_real"].to_numpy())

    d = h.merge(real[["fecha_objetivo", "ideess", "carburante", "neto_real_cent"]],
                on=["fecha_objetivo", "ideess", "carburante"], how="inner")
    d["cambio_real"] = d["neto_real_cent"] - d["neto_hoy_cent"]
    d["err_modelo"] = (d["cambio_real"] - d["cambio_previsto_cent"]).abs()
    d["err_ingenua"] = d["cambio_real"].abs()
    d["acierta_reposta"] = np.where(d["consejo"] == "Reposta hoy", d["cambio_real"] > 0, np.nan)
    d["acierta_espera"] = np.where(d["consejo"] == "Espera", d["cambio_real"] < 0, np.nan)

    ev = d.groupby(["fecha", "carburante"]).agg(
        evaluadas=("err_modelo", "size"), cambio_real_medio=("cambio_real", "mean"),
        mae_modelo=("err_modelo", "mean"), mae_ingenua=("err_ingenua", "mean"),
        acierto_reposta=("acierta_reposta", "mean"), acierto_espera=("acierta_espera", "mean")).reset_index()
    ev["mejora"] = np.where(ev["mae_ingenua"] > 0, 1 - ev["mae_modelo"] / ev["mae_ingenua"].where(ev["mae_ingenua"] > 0), np.nan)
    return resumen_pendientes.merge(ev, on=["fecha", "carburante"], how="left").fillna({"evaluadas": 0})
