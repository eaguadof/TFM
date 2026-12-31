"""formato.py · Funciones comunes a las tres páginas de la app: lectura de datos y números en formato español."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATOS = Path(__file__).resolve().parent / "datos"
NOMBRES = {"gasoleo": "Gasóleo A", "gasolina": "Gasolina 95"}


def es(x, decimales=0, signo=False):
    """1234.567 -> '1.234,567'. Con signo=True escribe siempre el signo. Las celdas vacías se muestran como '—'."""
    if x is None or pd.isna(x):
        return "—"
    x = 0.0 if round(x, decimales) == 0 else x                    # evita "-0,0"
    texto = f"{x:{'+' if signo else ''},.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, decimales=0, signo=False):
    """0.33 -> '33 %'."""
    return "—" if x is None or pd.isna(x) else f"{es(100 * x, decimales, signo)} %"


def fecha_es(v):
    """Fecha como 19-12-2026."""
    return "—" if v is None or pd.isna(v) or v == "" else f"{pd.Timestamp(v):%d-%m-%Y}"


@st.cache_data
def leer_tabla(nombre):
    """Fichero de app/datos/. Si no existe, tabla vacía."""
    fichero = DATOS / nombre
    if not fichero.exists():
        return pd.DataFrame()
    return pd.read_csv(fichero) if fichero.suffix == ".csv" else pd.read_parquet(fichero)


@st.cache_data
def leer_resumen():
    return json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))


def elegir_carburante():
    """Selector de carburante de la barra lateral. Devuelve 'gasoleo' o 'gasolina'."""
    return st.sidebar.radio("Carburante", list(NOMBRES), format_func=NOMBRES.get)


def elegir_provincia(gas):
    """Selector de provincia de la barra lateral. Devuelve las gasolineras elegidas y el nombre de la provincia."""
    provincia = st.sidebar.selectbox("Provincia", ["Toda España"] + sorted(gas["provincia"].dropna().unique()))
    return (gas if provincia == "Toda España" else gas[gas["provincia"] == provincia]), provincia


def texto(v):
    return "—" if v is None or pd.isna(v) or v == "" else str(v)


def mostrar_tabla(df, formatos, color=None):
    """Tabla con los números en formato español y '—' en las celdas vacías. 'formatos' da la función de cada columna
    numérica o de fecha; el resto se muestra como texto. 'color' es una función opcional: columna -> estilo de la celda."""
    t = df.apply(lambda col: col.map(formatos.get(col.name, texto)).astype(object))
    if color:
        t = t.style.map(color[1], subset=[color[0]])
    numeros = [c for c in df.columns if c in formatos and pd.api.types.is_numeric_dtype(df[c])]
    try:
        config = {c: st.column_config.TextColumn(alignment="right") for c in numeros}
    except TypeError:                                             # versiones de Streamlit sin esa opción
        config = None
    st.dataframe(t, hide_index=True, width="stretch", column_config=config)
