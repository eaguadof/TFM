"""
2_Calidad_y_modelos.py · Tercera página de la app: gobierno del dato y de los modelos.

    1. Calidad del dato: hasta qué día llega cada fuente y si está al día.
    2. Calendario fiscal: impuestos vigentes y próximo cambio (dato de referencia mantenido a mano).
    3. Registro de modelos: qué modelos usa la app, con qué datos se entrenaron y cuánto aciertan.
    4. Monitorización: error real de las previsiones ya hechas frente a "igual que hoy".
    5. Últimas actualizaciones (actualizar.py).
Lee los ficheros que genera src/preparar_app.py.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATOS = Path(__file__).resolve().parents[1] / "datos"

st.set_page_config(page_title="Calidad y modelos", page_icon="🛡️", layout="wide")


@st.cache_data
def cargar():
    resumen = json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))
    leer = lambda nombre: pd.read_parquet(DATOS / nombre) if (DATOS / nombre).exists() else pd.DataFrame()
    log = pd.read_csv(DATOS / "actualizaciones.csv") if (DATOS / "actualizaciones.csv").exists() else pd.DataFrame()
    return resumen, leer("modelos.parquet"), leer("monitorizacion.parquet"), log


resumen, modelos, monit, log = cargar()

st.title("🛡️ Calidad del dato y de los modelos")
st.caption(f"Datos preparados el {pd.Timestamp(resumen.get('generado', resumen['fecha_datos'])):%d-%m-%Y %H:%M} · "
           f"precios hasta el {pd.Timestamp(resumen['fecha_datos']):%d-%m-%Y}")

# 1. Calidad del dato ------------------------------------------------------------------------------
st.subheader("1. ¿Están los datos al día?")
control = pd.DataFrame(resumen.get("control_actualizacion", []))
if control.empty:
    st.info("Sin control de actualización: ejecuta `python src/preparar_app.py`.")
else:
    revisar = control[control["estado"] != "OK"]
    if revisar.empty:
        st.success("Todas las fuentes están al día.")
    else:
        st.warning("Hay fuentes atrasadas: " + ", ".join(
            f"**{f}** ({int(r)} días)" for f, r in zip(revisar["fuente"], revisar["retraso_dias"].fillna(-1)))
            + ". La app sigue funcionando con los últimos datos disponibles.")
    tabla = control.rename(columns={"fuente": "Fuente", "ultimo_dia": "Último día", "retraso_dias": "Retraso (días)",
                                    "retraso_maximo": "Retraso admitido", "estado": "Estado"})
    st.dataframe(tabla.style.map(lambda v: "color: #b00020; font-weight: bold" if v == "REVISAR" else
                                 ("color: #1a7f37" if v == "OK" else ""), subset=["Estado"]),
                 hide_index=True, width="stretch")
    st.caption("Los precios deberían llegar hasta ayer. El Brent, el tipo de cambio y los refinados se publican con "
               "unos días de retraso. Si una fuente no responde, la actualización sigue con los datos anteriores y "
               "aquí aparece como REVISAR.")

# 2. Calendario fiscal ---------------------------------------------------------------------------
st.subheader("2. Calendario fiscal")
cal = resumen.get("calendario_fiscal")
if cal:
    a, b, c_ = st.columns(3)
    a.metric("IVA vigente", f"{cal['iva']:.0%}")
    b.metric("Impuesto sobre Hidrocarburos (gasóleo)", f"{cal['ieh_gasoleo']:.3f} €/l")
    c_.metric("Impuesto sobre Hidrocarburos (gasolina)", f"{cal['ieh_gasolina']:.3f} €/l")
    texto = f"Vigente desde el {pd.Timestamp(cal['vigente_desde']):%d-%m-%Y} ({cal['norma']})."
    if cal.get("proximo_cambio"):
        texto += (f" **Próximo cambio previsto: {pd.Timestamp(cal['proximo_cambio']):%d-%m-%Y}** "
                  f"({cal['proximo_norma']}). Si el Gobierno lo prorroga o lo modifica, hay que actualizar "
                  f"`datos/referencia/calendario_fiscal.csv`.")
    st.markdown(texto)
    st.caption("El calendario es un dato de referencia mantenido a mano a partir del BOE. Con él se quitan los "
               "impuestos para modelizar y se vuelven a sumar en la previsión.")

# 3. Registro de modelos -------------------------------------------------------------------------
st.subheader("3. Modelos en uso")
if modelos.empty:
    st.info("No hay modelos registrados.")
else:
    st.dataframe(modelos, hide_index=True, width="stretch",
                 column_config={"error (cént./l)": st.column_config.NumberColumn(format="%.2f"),
                                "referencia (cént./l)": st.column_config.NumberColumn(format="%.2f"),
                                "R²": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Error: error absoluto medio en la validación de cada modelo (explicativo: gasolineras no vistas; "
               "predictivo: 2026, frente a la referencia «igual que hoy»). En producción, el modelo predictivo se "
               "reentrena cada mes con los datos nuevos (paso 11 del notebook 06).")

# 4. Monitorización ------------------------------------------------------------------------------
st.subheader("4. ¿Aciertan las previsiones? (monitorización)")
if monit.empty:
    st.info("Todavía no hay previsiones guardadas.")
else:
    monit["fecha"] = pd.to_datetime(monit["fecha"])
    evaluables = monit[monit["evaluadas"] > 0]
    pendientes = monit[monit["evaluadas"] == 0]
    if not pendientes.empty:
        dias = ", ".join(sorted({f"{f:%d-%m-%Y}" for f in pendientes["fecha"]}))
        st.info(f"Previsiones pendientes de comprobar (aún no hay precio 7 días después): {dias}. "
                "Se evaluarán solas en la próxima actualización con datos de esos días.")
    if not evaluables.empty:
        nombres = {"gasoleo": "Gasóleo A", "gasolina": "Gasolina 95"}
        tot = (evaluables.assign(e_m=evaluables["mae_modelo"] * evaluables["evaluadas"],
                                 e_i=evaluables["mae_ingenua"] * evaluables["evaluadas"])
               .groupby("carburante")[["e_m", "e_i", "evaluadas"]].sum())
        cols = st.columns(len(tot))
        for col, (carb, r) in zip(cols, tot.iterrows()):
            m, i = r["e_m"] / r["evaluadas"], r["e_i"] / r["evaluadas"]
            col.metric(f"{nombres.get(carb, carb)}: error del modelo", f"{m:.2f} cént./l",
                       delta=f"{1 - m / i:+.0%} frente a «igual que hoy» ({i:.2f})" if i > 0 else None,
                       delta_color="normal" if m <= i else "inverse")
        largo = evaluables.melt(id_vars=["fecha", "carburante"], value_vars=["mae_modelo", "mae_ingenua"],
                                var_name="serie", value_name="error")
        largo["serie"] = largo["serie"].map({"mae_modelo": "Modelo", "mae_ingenua": "Igual que hoy"})
        largo["carburante"] = largo["carburante"].map(nombres)
        graf = (alt.Chart(largo).mark_line(point=True)
                .encode(x=alt.X("fecha:T", title="Día de la previsión"),
                        y=alt.Y("error:Q", title="Error medio (cént./l)"),
                        color=alt.Color("serie:N", title=None), strokeDash="carburante:N",
                        tooltip=["carburante", "serie", alt.Tooltip("fecha:T", format="%d-%m-%Y"),
                                 alt.Tooltip("error:Q", format=".2f")])
                .properties(height=280))
        st.altair_chart(graf, width="stretch")
        detalle = evaluables.rename(columns={
            "fecha": "Día", "carburante": "Carburante", "previsiones": "Previsiones", "evaluadas": "Evaluadas",
            "cambio_real_medio": "Cambio real medio", "mae_modelo": "Error modelo", "mae_ingenua": "Error «igual que hoy»",
            "mejora": "Mejora", "acierto_reposta": "Acierto «Reposta hoy»", "acierto_espera": "Acierto «Espera»"})
        st.dataframe(detalle, hide_index=True, width="stretch",
                     column_config={"Día": st.column_config.DateColumn(format="DD-MM-YYYY"),
                                    **{k: st.column_config.NumberColumn(format="%.2f") for k in
                                       ["Cambio real medio", "Error modelo", "Error «igual que hoy»"]},
                                    **{k: st.column_config.NumberColumn(format="percent") for k in
                                       ["Mejora", "Acierto «Reposta hoy»", "Acierto «Espera»"]}})
    st.caption("Cada previsión se compara con el precio real sin impuestos 7 días después. Si el modelo dejara de "
               "mejorar a «igual que hoy» durante varias semanas, sería la señal para revisarlo o reentrenarlo.")

# 5. Últimas actualizaciones -----------------------------------------------------------------------
st.subheader("5. Últimas actualizaciones")
if log.empty:
    st.info("Sin registro de actualizaciones (se crea al ejecutar `python actualizar.py`).")
else:
    st.dataframe(log.iloc[::-1], hide_index=True, width="stretch")
