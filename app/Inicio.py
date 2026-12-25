"""
Inicio.py · Página principal de la app: mapa de gasolineras.

Se lanza desde la carpeta del TFM (en Anaconda Prompt):
    streamlit run app/Inicio.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

DATOS = Path(__file__).resolve().parent / "datos"

st.set_page_config(page_title="Precio del carburante", page_icon="⛽", layout="wide")


def es(x, decimales=0):
    """Número en formato español: punto para los miles y coma para los decimales (1.234,567)."""
    if x is None or pd.isna(x):
        return "—"
    x = 0.0 if round(x, decimales) == 0 else x                    # evita "-0,0"
    return f"{x:,.{decimales}f}".replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data
def cargar():
    gas = pd.read_parquet(DATOS / "gasolineras.parquet")
    resumen = json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))
    return gas, resumen


gas, resumen = cargar()
fecha = pd.Timestamp(resumen["fecha_datos"])

# Filtros (barra lateral) ----------------------------------------------------------------------
st.sidebar.header("Filtros")
nombre_carb = st.sidebar.radio("Carburante", ["Gasóleo A", "Gasolina 95"])
c = "gasoleo" if nombre_carb == "Gasóleo A" else "gasolina"

provincias = ["Toda España"] + sorted(gas["provincia"].dropna().unique())
provincia = st.sidebar.selectbox("Provincia", provincias)

tipos = sorted(gas["tipo_marca"].dropna().unique())
tipos_sel = st.sidebar.multiselect("Tipo de marca", tipos, default=tipos)

tiene_modelo = f"sobreprecio_{c}" in gas.columns
opciones_color = ["Precio"] + (["Cara para lo que es"] if tiene_modelo else [])
color_por = st.sidebar.radio("Colorear por", opciones_color)

df = gas[gas[f"precio_{c}"].notna() & gas["tipo_marca"].isin(tipos_sel)].copy()
if provincia != "Toda España":
    df = df[df["provincia"] == provincia]

# Cabecera ----------------------------------------------------------------------------------------
st.title("⛽ ¿Dónde repostar?")
st.caption(f"Precios del Ministerio para la Transición Ecológica · datos hasta el {fecha:%d-%m-%Y}")

if df.empty:
    st.warning("No hay gasolineras con estos filtros.")
    st.stop()

precio = df[f"precio_{c}"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Gasolineras", es(len(df)))
col2.metric("Precio medio", f"{es(precio.mean(), 3)} €/l")
col3.metric("Más barata", f"{es(precio.min(), 3)} €/l")
col4.metric("Ahorro por depósito (50 l)", f"{es((precio.quantile(0.9) - precio.quantile(0.1)) * 50, 2)} €",
            help="Diferencia entre una gasolinera cara (percentil 90) y una barata (percentil 10) de la selección")

# Colores --------------------------------------------------------------------------------------------
VERDE, AMARILLO, ROJO, GRIS = np.array([26, 150, 65]), np.array([250, 200, 50]), np.array([215, 48, 39]), [160, 160, 160]


def degradado(t):
    """t entre 0 (verde) y 1 (rojo), pasando por amarillo."""
    t = np.clip(np.asarray(t, dtype=float), 0, 1)[:, None]
    return np.where(t < 0.5, VERDE + (AMARILLO - VERDE) * (t * 2), AMARILLO + (ROJO - AMARILLO) * ((t - 0.5) * 2))


if color_por == "Precio":
    # Degradado continuo según la posición del precio dentro de la selección (percentil)
    t = precio.rank(pct=True).to_numpy()
    df["color"] = degradado(t).astype(int).tolist()
    df["radio"] = 250
    leyenda = "🟢 de las más baratas · 🟡 precio medio · 🔴 de las más caras (dentro de la selección)"
else:
    # Tres colores fijos: así destacan las que se salen de lo esperado y las "normales" quedan en segundo plano
    COLOR_VALORACION = {"Barata para lo que es": [26, 150, 65], "En su precio": [200, 200, 200],
                        "Cara para lo que es": [215, 48, 39]}
    val = df[f"valoracion_{c}"].astype(str)
    df["color"] = [COLOR_VALORACION.get(v, [90, 90, 90]) for v in val]
    df["radio"] = np.where(val == "En su precio", 150, 300)   # las normales, más pequeñas
    df = df.sort_values("radio")                              # las destacadas se dibujan encima
    n = val.value_counts()
    sin_val = len(df) - n.reindex(list(COLOR_VALORACION)).fillna(0).sum()
    leyenda = (f"🟢 Barata para lo que es ({es(n.get('Barata para lo que es', 0))}) · "
               f"⚪ En su precio ({es(n.get('En su precio', 0))}) · "
               f"🔴 Cara para lo que es ({es(n.get('Cara para lo que es', 0))}) · "
               f"⚫ sin valoración ({es(sin_val)}). "
               f"Compara su precio con el que le correspondería por su marca, ubicación y competencia "
               f"(umbral ±{es(resumen['umbral_cara_cent'])} cént./l)")

# Texto del tooltip
df["precio_txt"] = df[f"precio_{c}"].map(lambda v: f"{es(v, 3)} €/l")
if tiene_modelo:
    df["valoracion_txt"] = df[f"valoracion_{c}"].astype(str).replace("nan", "Sin valoración")
    df["sobre_txt"] = df[f"sobreprecio_{c}"].map(
        lambda v: "" if pd.isna(v) else f"({'+' if v >= 0 else '-'}{es(abs(v), 1)} cént./l)")
else:
    df["valoracion_txt"], df["sobre_txt"] = "", ""

# Mapa ------------------------------------------------------------------------------------------------
if provincia == "Toda España":
    # Centrado algo al sur y al oeste para que entren la Península, Baleares y Canarias
    vista = pdk.ViewState(latitude=36.0, longitude=-6.5, zoom=4.9)
else:
    vista = pdk.ViewState(latitude=df["latitud"].median(), longitude=df["longitud"].median(), zoom=8)

capa = pdk.Layer(
    "ScatterplotLayer", data=df[["longitud", "latitud", "color", "radio", "rotulo", "municipio", "tipo_marca",
                                 "precio_txt", "valoracion_txt", "sobre_txt"]],
    get_position=["longitud", "latitud"], get_fill_color="color",
    get_radius="radio", radius_min_pixels=2, radius_max_pixels=10, pickable=True, opacity=0.8,
)
tooltip = {"html": "<b>{rotulo}</b><br/>{municipio} · {tipo_marca}<br/>"
                   "<b>{precio_txt}</b><br/>{valoracion_txt} {sobre_txt}"}
st.pydeck_chart(pdk.Deck(layers=[capa], initial_view_state=vista, tooltip=tooltip, map_style="light"),
                height=600)
st.caption(leyenda)

# Tabla: las más baratas -----------------------------------------------------------------------
st.subheader("Las 10 más baratas de la selección")
tabla = df.nsmallest(10, f"precio_{c}")
mostrar = {"rotulo": "Gasolinera", "municipio": "Municipio", "provincia": "Provincia",
           "tipo_marca": "Tipo de marca", f"precio_{c}": "Precio (€/l)"}
if tiene_modelo:
    mostrar[f"valoracion_{c}"] = "Valoración"
tabla = tabla[list(mostrar)].rename(columns=mostrar)
st.dataframe(tabla.style.format({"Precio (€/l)": lambda v: es(v, 3)}), hide_index=True, width="stretch")
