"""
1_Previsión.py · Segunda página de la app: precio previsto a 7 días y consejo "reposta hoy / espera".

Streamlit la añade sola al menú lateral por estar en la carpeta app/pages/. Lee los ficheros que genera
src/preparar_app.py (no lee ningún modelo: las previsiones ya vienen calculadas).
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATOS = Path(__file__).resolve().parents[1] / "datos"

st.set_page_config(page_title="Previsión a 7 días", page_icon="📈", layout="wide")


@st.cache_data
def cargar():
    gas = pd.read_parquet(DATOS / "gasolineras.parquet")
    hist = pd.read_parquet(DATOS / "historico_90d.parquet")
    resumen = json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))
    return gas, hist, resumen


gas, hist, resumen = cargar()

# Filtros (barra lateral) ----------------------------------------------------------------------
st.sidebar.header("Filtros")
nombre_carb = st.sidebar.radio("Carburante", ["Gasóleo A", "Gasolina 95"])
c = "gasoleo" if nombre_carb == "Gasóleo A" else "gasolina"

if f"prev_precio_{c}" not in gas.columns or c not in resumen.get("prevision", {}):
    st.warning("Todavía no hay previsión para este carburante: ejecuta `python src/preparar_app.py` "
               "con los modelos del notebook 06 en la carpeta modelos/.")
    st.stop()
info = resumen["prevision"][c]

provincias = ["Toda España"] + sorted(gas["provincia"].dropna().unique())
provincia = st.sidebar.selectbox("Provincia", provincias)
df = gas[gas[f"prev_precio_{c}"].notna()].copy()
if provincia != "Toda España":
    df = df[df["provincia"] == provincia]
    municipios = ["Todos"] + sorted(df["municipio"].dropna().unique())
    municipio = st.sidebar.selectbox("Municipio", municipios)
    if municipio != "Todos":
        df = df[df["municipio"] == municipio]

fecha_base = pd.Timestamp(info["fecha_base"])
fecha_obj = pd.Timestamp(info["fecha_objetivo"])

# Cabecera -------------------------------------------------------------------------------------
st.title("📈 ¿Cuánto costará dentro de una semana?")
st.caption(f"Previsión para el {fecha_obj:%d-%m-%Y} con los precios del {fecha_base:%d-%m-%Y} · "
           f"modelo entrenado con datos hasta el {pd.Timestamp(info['entrenado_con_datos_hasta']):%d-%m-%Y}")

if df.empty:
    st.warning("No hay gasolineras con previsión con estos filtros.")
    st.stop()

cambio = df[f"prev_cambio_{c}"]
consejo = df[f"prev_consejo_{c}"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Gasolineras", f"{len(df):,}".replace(",", "."))
col2.metric("Cambio medio previsto", f"{cambio.mean():+.1f} cént./l",
            help="Cambio del precio en el surtidor en los próximos 7 días, impuestos incluidos")
col3.metric("Consejo «Reposta hoy»", f"{(consejo == 'Reposta hoy').mean():.0%}")
col4.metric("Consejo «Espera»", f"{(consejo == 'Espera').mean():.0%}")

# Mensaje general: en semanas tranquilas lo honesto es decir que no se esperan cambios
if abs(cambio.mean()) < 1:
    st.info("**No se esperan cambios importantes esta semana.** Lo más probable es que el precio se quede como hoy.")
elif cambio.mean() > 0:
    st.warning(f"**Se esperan subidas:** de media, {cambio.mean():.1f} céntimos por litro en los próximos 7 días.")
else:
    st.success(f"**Se esperan bajadas:** de media, {-cambio.mean():.1f} céntimos por litro en los próximos 7 días.")
if df[f"prev_fiscal_{c}"].fillna(False).any():
    st.info("La previsión incluye el cambio de impuestos que entra en vigor en los próximos 7 días "
            "(calendario fiscal).")

# Las más baratas dentro de una semana ----------------------------------------------------------
st.subheader("Las 10 más baratas dentro de una semana")
mostrar = {"rotulo": "Gasolinera", "municipio": "Municipio", "tipo_marca": "Tipo de marca",
           f"precio_{c}": "Precio hoy (€/l)", f"prev_precio_{c}": "Previsto (€/l)",
           f"prev_cambio_{c}": "Cambio (cént./l)", f"prev_consejo_{c}": "Consejo"}
tabla = df.nsmallest(10, f"prev_precio_{c}")[list(mostrar)].rename(columns=mostrar)
st.dataframe(tabla, hide_index=True, use_container_width=True,
             column_config={"Precio hoy (€/l)": st.column_config.NumberColumn(format="%.3f"),
                            "Previsto (€/l)": st.column_config.NumberColumn(format="%.3f"),
                            "Cambio (cént./l)": st.column_config.NumberColumn(format="%+.1f")})

# Detalle de una gasolinera ---------------------------------------------------------------------
st.subheader("Tu gasolinera")
df = df.sort_values(["municipio", "rotulo"])
etiquetas = (df["rotulo"].fillna("Sin rótulo") + " · " + df["municipio"].fillna("") + "  (" + df["ideess"].astype(str) + ")")
elegida = st.selectbox("Busca por nombre o municipio", etiquetas.tolist())
fila = df.loc[etiquetas == elegida].iloc[0]

TEXTO_CONSEJO = {
    "Reposta hoy": ("⛽ **Reposta hoy**: se espera que el precio suba.", "warning"),
    "Espera": ("⏳ **Espera**: se espera que el precio baje.", "success"),
    "Sin consejo claro": ("➖ **Sin consejo claro**: no se esperan cambios suficientes para recomendar nada.", "info"),
}
texto, tipo = TEXTO_CONSEJO.get(fila[f"prev_consejo_{c}"], TEXTO_CONSEJO["Sin consejo claro"])

a, b, d = st.columns([1, 1, 2])
a.metric("Precio hoy", f"{fila[f'precio_{c}']:.3f} €/l")
b.metric(f"Previsto el {fecha_obj:%d-%m}", f"{fila[f'prev_precio_{c}']:.3f} €/l",
         delta=f"{fila[f'prev_cambio_{c}']:+.1f} cént./l", delta_color="inverse")
with d:
    getattr(st, tipo)(texto)
    acierto = info["acierto_consejo_2026"].get(fila[f"prev_consejo_{c}"])
    if acierto:
        st.caption(f"En 2026 este consejo acertó el {acierto} % de las veces.")

# Gráfico: últimos 90 días y el punto previsto
serie = (hist.loc[hist["ideess"] == fila["ideess"], ["fecha", c]].dropna()
         .rename(columns={c: "precio"}).sort_values("fecha"))
serie["fecha"] = pd.to_datetime(serie["fecha"])
serie["tipo"] = "Precio real"
punto = pd.DataFrame({"fecha": [fecha_base, fecha_obj],
                      "precio": [fila[f"precio_{c}"], fila[f"prev_precio_{c}"]], "tipo": "Previsión"})
datos_graf = pd.concat([serie, punto], ignore_index=True)
grafico = (alt.Chart(datos_graf).mark_line(point=True)
           .encode(x=alt.X("fecha:T", title=None),
                   order=alt.Order("fecha:T"),          # une los puntos por orden de fecha
                   y=alt.Y("precio:Q", title="€/litro", scale=alt.Scale(zero=False)),
                   color=alt.Color("tipo:N", title=None,
                                   scale=alt.Scale(domain=["Precio real", "Previsión"], range=["#1f77b4", "#d62728"])),
                   strokeDash=alt.condition(alt.datum.tipo == "Previsión", alt.value([5, 4]), alt.value([1, 0])),
                   tooltip=[alt.Tooltip("fecha:T", format="%d-%m-%Y"), alt.Tooltip("precio:Q", format=".3f")])
           .properties(height=280))
st.altair_chart(grafico, use_container_width=True)

# Cómo se calcula --------------------------------------------------------------------------------
with st.expander("¿Cómo se calcula la previsión y cuánto acierta?"):
    mejora = info.get("mejora_2026")
    st.markdown(f"""
- El modelo (LightGBM) predice cuánto cambiará en 7 días el **precio sin impuestos** de cada gasolinera, a partir de
  la evolución reciente del mercado, del Brent y del gasóleo o la gasolina refinados, de su red de marca y de la
  propia gasolinera.
- Después se suman los **impuestos** que estarán vigentes dentro de 7 días, según el calendario fiscal.
- Si el cambio previsto es pequeño, el modelo predice "sin cambio" (modelo prudente): en las semanas tranquilas es lo
  que mejor funciona.
- **Consejo:** «Reposta hoy» si se prevé una subida de más de {info['umbral_reposta_cent']:g} céntimos y «Espera»
  si se prevé una bajada de más de {info['umbral_espera_cent']:g}. Los umbrales se eligieron con datos de 2025.
- **Acierto en 2026:** error medio de {info.get('mae_2026_modelo', float('nan')):.2f} céntimos/l frente a
  {info.get('mae_2026_ingenua', float('nan')):.2f} de "igual que hoy"{f' ({mejora:.0%} menos)' if mejora else ''}.
- **Limitaciones:** el modelo no conoce noticias ni decisiones políticas; si el Gobierno cambia los impuestos sin
  aviso, la previsión falla en esa cantidad. Es una orientación, no una garantía.
""")
