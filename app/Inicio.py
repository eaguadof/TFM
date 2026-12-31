"""
Inicio.py · Página principal de la app: mapa de gasolineras.

    streamlit run app/Inicio.py
"""
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from formato import elegir_carburante, elegir_provincia, es, leer_resumen, leer_tabla, mostrar_tabla

st.set_page_config(page_title="Precio del carburante", page_icon="⛽", layout="wide")


gas, resumen = leer_tabla("gasolineras.parquet"), leer_resumen()
fecha = pd.Timestamp(resumen["fecha_datos"])

# Filtros (barra lateral) ----------------------------------------------------------------------
st.sidebar.header("Filtros")
c = elegir_carburante()
df, provincia = elegir_provincia(gas)
tipos = sorted(gas["tipo_marca"].dropna().unique())
tipos_sel = st.sidebar.multiselect("Tipo de marca", tipos, default=tipos)

color_por = st.sidebar.radio("Colorear por", ["Precio", "Cara para lo que es"])

df = df[df[f"precio_{c}"].notna() & df["tipo_marca"].isin(tipos_sel)].copy()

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
VERDE, AMARILLO, ROJO = np.array([26, 150, 65]), np.array([250, 200, 50]), np.array([215, 48, 39])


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
    COLOR_VALORACION = {"Barata para lo que es": VERDE.tolist(), "En su precio": [200, 200, 200],
                        "Cara para lo que es": ROJO.tolist()}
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
df["valoracion_txt"] = df[f"valoracion_{c}"].astype(str).replace("nan", "Sin valoración")
df["sobre_txt"] = df[f"sobreprecio_{c}"].map(lambda v: "" if pd.isna(v) else f"({es(v, 1, signo=True)} cént./l)")

# Mapa ------------------------------------------------------------------------------------------------
if provincia == "Toda España":
    # Península y Baleares; Canarias se ve alejando el mapa o con el filtro de provincia
    vista = pdk.ViewState(latitude=40.0, longitude=-3.0, zoom=5.2)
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
           "tipo_marca": "Tipo de marca", f"precio_{c}": "Precio (€/l)", f"valoracion_{c}": "Valoración"}
tabla = tabla[list(mostrar)].rename(columns=mostrar)
mostrar_tabla(tabla, {"Precio (€/l)": lambda v: es(v, 3)})
st.caption("Canarias, Ceuta y Melilla tienen otros impuestos: sus precios no son comparables y no se valoran.")
