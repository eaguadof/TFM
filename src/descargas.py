"""
descargas.py · Descarga de todas las fuentes del TFM. Lo usa el notebook 01.

    Precios por gasolinera   Ministerio para la Transición Ecológica (API REST, con curl)
    Brent                    EIA (Excel diario, serie RBRTE)
    Gasóleo y gasolina       EIA, golfo de EE. UU.: histórico en Excel (semanal) + página diaria (último día)
    Dólares por euro         Banco Central Europeo (serie EXR.D.USD.EUR.SP00.A)

Si una fuente externa no deja descargar, no se insiste: se usa la última copia buena, guardada en datos/externos/, y se avisa.
"""
import json
import re
import subprocess
import time
from datetime import date, datetime, timedelta
from io import BytesIO

import pandas as pd
import requests

from comun import DATOS

RAW = DATOS / "raw"
EXTERNOS = DATOS / "externos"


# ===================================================================== 1. Precios del Ministerio
URL_PRECIOS = ("https://energia.serviciosmin.gob.es/ServiciosRestCarburantes/PreciosCarburantes/"
               "EstacionesTerrestresHist/{:%d-%m-%Y}")
PRIMER_DIA = date(2007, 1, 1)
DIAS_SIN_DATOS = {date(2025, 5, 21), date(2025, 5, 22)}      # no existen en la fuente
PAUSA = 2                                                     # segundos entre peticiones
MAX_FALLOS_SEGUIDOS = 2                                       # con dos seguidos se da por caído el servidor


def descargar_dia(dia):
    """Lista de gasolineras de un día. Se usa curl porque el servidor corta las conexiones de Python."""
    salida = subprocess.run(["curl", "-s", "--max-time", "120", "-H", "Accept: application/json", URL_PRECIOS.format(dia)],
                            capture_output=True).stdout
    texto = salida.decode("utf-8-sig", errors="ignore").strip()
    if not texto.startswith("{"):
        raise ConnectionError(f"{dia}: el servidor no responde")
    return json.loads(texto).get("ListaEESSPrecio") or []


def nombre_columna(campo):
    """'Precio Gasoleo A' o 'Precio_x0020_Gasoleo_x0020_A' -> 'precio_gasoleo_a'."""
    campo = re.sub(r"_x([0-9A-Fa-f]{4})_", lambda m: chr(int(m.group(1), 16)), campo)
    return re.sub(r"[^\w]+", "_", campo.lower().replace("%", "pct")).strip("_")


def ordenar_dia(estaciones, dia):
    """Tabla del día con nombres de columna uniformes y los números ('1,459') convertidos."""
    df = pd.DataFrame(estaciones).rename(columns=nombre_columna)
    for c in df.columns:
        if c.startswith(("precio_", "pct_")) or c in ("latitud", "longitud_wgs84"):
            df[c] = pd.to_numeric(df[c].astype("string").str.replace(",", ".", regex=False), errors="coerce")
    df.insert(0, "fecha", pd.Timestamp(dia))
    return df


def dias_pendientes(hasta):
    """Días que aún no están en datos/raw/."""
    ya = {date.fromisoformat(f.stem.split("_")[1]) for f in RAW.glob("precios_*.parquet")}
    todos = (PRIMER_DIA + timedelta(days=i) for i in range((hasta - PRIMER_DIA).days + 1))
    return [d for d in todos if d not in ya and d not in DIAS_SIN_DATOS]


def actualizar_precios():
    """Descarga los días que faltan hasta ayer, un fichero por día. Los que fallen se piden en la próxima ejecución."""
    RAW.mkdir(parents=True, exist_ok=True)
    pendientes = dias_pendientes(hasta=date.today() - timedelta(days=1))
    guardados, fallidos, seguidos = 0, [], 0
    for dia in pendientes:
        try:
            estaciones = descargar_dia(dia)
            seguidos = 0
            if estaciones:
                ordenar_dia(estaciones, dia).to_parquet(RAW / f"precios_{dia.isoformat()}.parquet", index=False)
                guardados += 1
        except (ConnectionError, ValueError) as e:
            print(e)
            fallidos.append(dia)
            seguidos += 1
            if seguidos >= MAX_FALLOS_SEGUIDOS:
                print("El servidor parece caído: se para la descarga. Prueba más tarde.")
                break
        time.sleep(PAUSA)
    print(f"Días pendientes: {len(pendientes)} · descargados: {guardados} · fallidos: {len(fallidos)}")
    return fallidos


# ===================================================================== 2. Fuentes externas
URL_EIA = "https://www.eia.gov/dnav/pet/hist_xls/{}.xls"
URL_EIA_DIARIA = "https://www.eia.gov/todayinenergy/prices.php"
URL_BCE = ("https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?format=csvdata&startPeriod=1999-01-01")
SERIE_BRENT = "RBRTEd"
SERIES_REFINADO = {"refinado_gasoleo_usd_galon": "EER_EPD2DXL0_PF4_RGC_DPGd",      # gasóleo de muy bajo azufre
                   "refinado_gasolina_usd_galon": "EER_EPMRU_PF4_RGC_DPGd"}        # gasolina convencional
VISTO = EXTERNOS / "refinado_diario_visto.csv"        # qué día se vio por primera vez cada precio


def descargar_fichero(url, nombre):
    """Descarga un fichero (requests y, si falla, curl). Si no se puede, devuelve la última copia guardada."""
    copia = EXTERNOS / nombre
    contenido = None
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        contenido = r.content
    except requests.RequestException:
        try:
            contenido = subprocess.run(["curl", "-sSfL", "--max-time", "60", url], capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pass
    if contenido:
        EXTERNOS.mkdir(parents=True, exist_ok=True)
        copia.write_bytes(contenido)
        return contenido
    if copia.exists():
        print(f"AVISO: no se puede descargar {nombre}. Se usa la copia del {datetime.fromtimestamp(copia.stat().st_mtime):%d-%m-%Y}.\n"
              f"       Para ponerla al día, abre {url} en el navegador y guárdalo como {copia}")
        return copia.read_bytes()
    raise RuntimeError(f"No se puede descargar {url}. Ábrelo en el navegador y guárdalo como {copia}")


def leer_excel_eia(serie):
    """Excel histórico de la EIA -> serie diaria. La tabla está en la hoja 'Data 1', tras la fila 'Date'."""
    crudo = pd.read_excel(BytesIO(descargar_fichero(URL_EIA.format(serie), f"{serie}.xls")), sheet_name="Data 1", header=None)
    inicio = crudo.index[crudo.iloc[:, 0].astype(str).str.strip().eq("Date")][0] + 1
    valores = pd.to_numeric(crudo.iloc[inicio:, 1], errors="coerce").to_numpy(dtype=float)
    return pd.Series(valores, index=pd.to_datetime(crudo.iloc[inicio:, 0])).dropna().sort_index().rename_axis("fecha")


def leer_cambio_bce():
    """Tipo de referencia diario del BCE: dólares por euro."""
    df = pd.read_csv(BytesIO(descargar_fichero(URL_BCE, "bce_usd_eur.csv")), usecols=["TIME_PERIOD", "OBS_VALUE"])
    return pd.Series(df["OBS_VALUE"].to_numpy(), index=pd.to_datetime(df["TIME_PERIOD"])).dropna().rename_axis("fecha")


def leer_pagina_diaria(contenido):
    """Página diaria de la EIA -> (día, gasóleo, gasolina RBOB). Da error si la página ha cambiado de formato."""
    texto = re.sub(r"&nbsp;|\s+", " ", re.sub(r"<[^>]+>", " ", contenido.decode("utf-8", errors="ignore")))
    tabla = re.search(r"Wholesale Spot Petroleum Prices, (\d{1,2}/\d{1,2}/\d{2}) Close(.*?)Retail Petroleum", texto)
    if not tabla:
        raise ValueError("no se encuentra la tabla de precios mayoristas")

    def precio(producto):
        m = re.search(re.escape(producto) + r"\s*\(\$/gallon\)\s*NY Harbor.*?Gulf Coast\s+([\d.]+)\s.*?Los Angeles", tabla.group(2))
        if not m or not 0.2 < float(m.group(1)) < 15:
            raise ValueError(f"no se encuentra un precio válido de {producto}")
        return float(m.group(1))

    return pd.to_datetime(tabla.group(1), format="%m/%d/%y"), precio("Low-Sulfur Diesel"), precio("Gasoline (RBOB)")


def precios_diarios_vistos():
    """Añade el precio de la página diaria al registro de precios vistos y devuelve el registro."""
    visto = pd.read_csv(VISTO, parse_dates=["fecha"]) if VISTO.exists() else pd.DataFrame(columns=["fecha", "gasoleo", "rbob", "visto"])
    try:
        dia, gasoleo, rbob = leer_pagina_diaria(descargar_fichero(URL_EIA_DIARIA, "prices.html"))
        if dia not in set(visto["fecha"]):
            fila = pd.DataFrame([{"fecha": dia, "gasoleo": gasoleo, "rbob": rbob, "visto": f"{datetime.now():%Y-%m-%d %H:%M}"}])
            visto = fila if visto.empty else pd.concat([visto, fila], ignore_index=True)
            visto.sort_values("fecha").to_csv(VISTO, index=False)
    except (ValueError, RuntimeError) as e:
        print(f"AVISO: página diaria de la EIA no leída ({e}). Se usa solo el histórico.")
    return visto.assign(fecha=pd.to_datetime(visto["fecha"])).set_index("fecha").sort_index()


def leer_refinado():
    """Refinado al día: el histórico más los días que solo están en la página diaria (provisionales).
    La gasolina de la página diaria es de otro tipo (RBOB): se le suma la última diferencia conocida con la convencional."""
    tabla = pd.concat({col: leer_excel_eia(serie) for col, serie in SERIES_REFINADO.items()}, axis=1).sort_index()
    gasoleo, gasolina = SERIES_REFINADO
    diario = precios_diarios_vistos()
    comunes = diario.index.intersection(tabla[gasolina].dropna().index)
    diferencia = None if comunes.empty else tabla.loc[comunes[-1], gasolina] - diario.loc[comunes[-1], "rbob"]
    fin_gasoleo, fin_gasolina = tabla[gasoleo].last_valid_index(), tabla[gasolina].last_valid_index()
    for dia, fila in diario.iterrows():
        if dia > fin_gasoleo:
            tabla.loc[dia, gasoleo] = fila["gasoleo"]
        if dia > fin_gasolina and diferencia is not None:
            tabla.loc[dia, gasolina] = round(fila["rbob"] + diferencia, 3)
    return tabla.sort_index()


def guardar_si_cambia(tabla, nombre):
    """Guarda la tabla solo si trae algo nuevo, para no rehacer después tablas sin necesidad."""
    fichero = EXTERNOS / nombre
    if fichero.exists() and tabla.equals(pd.read_parquet(fichero)):
        print(f"{nombre}: sin datos nuevos")
        return
    tabla.to_parquet(fichero, index=False)
    print(f"{nombre}: actualizado")


def actualizar_externos():
    """Brent, tipo de cambio y refinado. Devuelve las dos tablas que se guardan en datos/externos/."""
    externos = pd.concat({"brent_usd_barril": leer_excel_eia(SERIE_BRENT), "usd_por_eur": leer_cambio_bce()}, axis=1)
    externos = externos.sort_index().rename_axis("fecha").reset_index()
    externos["brent_eur_barril"] = externos["brent_usd_barril"] / externos["usd_por_eur"]
    refinado = leer_refinado().rename_axis("fecha").reset_index()
    guardar_si_cambia(externos, "brent_eurusd.parquet")
    guardar_si_cambia(refinado, "refinados.parquet")
    return externos, refinado
