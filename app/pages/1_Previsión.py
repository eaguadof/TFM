"""
1_Previsión.py · Segunda página de la app: precio previsto a 7 días y consejo "reposta hoy / espera".

Streamlit la añade sola al menú lateral por estar en la carpeta app/pages/. Lee los ficheros que genera
src/preparar_app.py (no lee ningún modelo: las previsiones ya vienen calculadas).
"""
import altair as alt
import pandas as pd
import streamlit as st

from formato import elegir_carburante, elegir_provincia, es, leer_resumen, leer_tabla

st.set_page_config(page_title="Previsión a 7 días", page_icon="📈", layout="wide")


EJE_FECHA = alt.Axis(format="%d-%m", labelAngle=0)   # fechas como 21-12 (sin nombres de meses en inglés)


gas, hist, resumen = leer_tabla("gasolineras.parquet"), leer_tabla("historico_90d.parquet"), leer_resumen()

# Filtros (barra lateral) ----------------------------------------------------------------------
st.sidebar.header("Filtros")
c = elegir_carburante()
info = resumen["prevision"][c]
df, provincia = elegir_provincia(gas[gas[f"prev_precio_{c}"].notna()])
if provincia != "Toda España":
    municipio = st.sidebar.selectbox("Municipio", ["Todos"] + sorted(df["municipio"].dropna().unique()))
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
col1.metric("Gasolineras", es(len(df)))
col2.metric("Cambio medio previsto", f"{es(cambio.mean(), 1, signo=True)} cént./l",
            help="Cambio del precio en el surtidor en los próximos 7 días, impuestos incluidos")
col3.metric("Consejo «Reposta hoy»", f"{es(100 * (consejo == 'Reposta hoy').mean())} %")
col4.metric("Consejo «Espera»", f"{es(100 * (consejo == 'Espera').mean())} %")

# Mensaje general: en semanas tranquilas lo honesto es decir que no se esperan cambios
if abs(cambio.mean()) < 1:
    st.info("**No se esperan cambios importantes esta semana.** Lo más probable es que el precio se quede como hoy.")
elif cambio.mean() > 0:
    st.warning(f"**Se esperan subidas:** de media, {es(cambio.mean(), 1)} céntimos por litro en los próximos 7 días.")
else:
    st.success(f"**Se esperan bajadas:** de media, {es(-cambio.mean(), 1)} céntimos por litro en los próximos 7 días.")
if info["hay_cambio_fiscal"]:
    st.info("La previsión incluye el cambio de impuestos que entra en vigor en los próximos 7 días "
            "(calendario fiscal).")

# Las más baratas dentro de una semana ----------------------------------------------------------
st.subheader("Las 10 más baratas dentro de una semana")
mostrar = {"rotulo": "Gasolinera", "municipio": "Municipio", "tipo_marca": "Tipo de marca",
           f"precio_{c}": "Precio hoy (€/l)", f"prev_precio_{c}": "Previsto (€/l)",
           f"prev_cambio_{c}": "Cambio (cént./l)", f"prev_consejo_{c}": "Consejo"}
tabla = df.nsmallest(10, f"prev_precio_{c}")[list(mostrar)].rename(columns=mostrar)
st.dataframe(tabla.style.format({"Precio hoy (€/l)": lambda v: es(v, 3), "Previsto (€/l)": lambda v: es(v, 3),
                                 "Cambio (cént./l)": lambda v: es(v, 1, signo=True)}),
             hide_index=True, width="stretch")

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
a.metric("Precio hoy", f"{es(fila[f'precio_{c}'], 3)} €/l")
b.metric(f"Previsto el {fecha_obj:%d-%m}", f"{es(fila[f'prev_precio_{c}'], 3)} €/l",
         delta=f"{es(fila[f'prev_cambio_{c}'], 1, signo=True)} cént./l", delta_color="inverse")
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
datos_graf["precio_txt"] = datos_graf["precio"].map(lambda v: f"{es(v, 3)} €/l")
grafico = (alt.Chart(datos_graf).mark_line(point=True)
           .encode(x=alt.X("fecha:T", title=None, axis=EJE_FECHA),
                   order=alt.Order("fecha:T"),          # une los puntos por orden de fecha
                   y=alt.Y("precio:Q", title="€/litro", scale=alt.Scale(zero=False),
                           axis=alt.Axis(labelExpr="replace(format(datum.value, '.2f'), '.', ',')")),
                   color=alt.Color("tipo:N", title=None,
                                   scale=alt.Scale(domain=["Precio real", "Previsión"], range=["#1f77b4", "#d62728"])),
                   strokeDash=alt.condition(alt.datum.tipo == "Previsión", alt.value([5, 4]), alt.value([1, 0])),
                   tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d-%m-%Y"),
                            alt.Tooltip("precio_txt:N", title="Precio")])
           .properties(height=280))
st.altair_chart(grafico, width="stretch")

# Cómo se calcula --------------------------------------------------------------------------------
with st.expander("¿Cómo se calcula la previsión y cuánto acierta?"):
    st.markdown(f"""
- **Primer paso, el mercado:** se predice cuánto cambiará el precio medio de España sin impuestos. Se usan los precios de las
  gasolineras y el precio mayorista del gasóleo o la gasolina ya refinados.
- **Segundo paso, cada gasolinera:** se predice cómo seguirá al mercado según su historia, su marca, su provincia y sus vecinas.
- Al final se suman los **impuestos** que habrá dentro de 7 días, según el calendario fiscal.
- **Consejo:** «Reposta hoy» si se prevé una subida de más de {es(info['umbral_cent'])} céntimo por litro y «Espera» si se prevé una
  bajada de más de {es(info['umbral_cent'])}. Un céntimo son 50 céntimos de euro en un depósito de 50 litros.
- **Acierto en 2026:** error medio de {es(info['error_2026'], 2)} céntimos/l, frente a {es(info['error_igual_que_hoy_2026'], 2)} de decir
  «igual que hoy» ({es(info['mejora_2026'], 1)} % menos).
- **Limitaciones:** el modelo no conoce noticias ni decisiones políticas. Si el Gobierno cambia los impuestos sin aviso, la
  previsión falla en esa cantidad. Es una orientación, no una garantía.
""")
st.caption("Precio del refinado: U.S. Energy Information Administration. Tipo de cambio: Banco Central Europeo.")
