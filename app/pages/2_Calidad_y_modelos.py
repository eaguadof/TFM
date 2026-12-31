"""
2_Calidad_y_modelos.py · Tercera página de la app: gobierno del dato y de los modelos.

    1. Calidad del dato: hasta qué día llega cada fuente y si está al día.
    2. Calendario fiscal: impuestos vigentes y próximo cambio (dato de referencia mantenido a mano).
    3. Registro de modelos: qué modelos usa la app, con qué datos se entrenaron y cuánto aciertan.
    4. Monitorización: error real de las previsiones ya hechas frente a "igual que hoy".
    5. Últimas actualizaciones (actualizar.py).
Lee los ficheros que genera src/preparar_app.py.
"""
import altair as alt
import pandas as pd
import streamlit as st

from formato import NOMBRES, es, fecha_es, leer_resumen, leer_tabla, mostrar_tabla, pct

st.set_page_config(page_title="Calidad y modelos", page_icon="🛡️", layout="wide")
MODELO_ACTUAL = "dos pasos"                                       # nombre que preparar_app.py guarda en cada previsión


resumen, modelos = leer_resumen(), leer_tabla("modelos.parquet")
monit, log = leer_tabla("monitorizacion.parquet"), leer_tabla("actualizaciones.csv")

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
                                    "retraso_maximo": "Retraso admitido (días)", "estado": "Estado"})
    mostrar_tabla(tabla, {"Último día": fecha_es, "Retraso (días)": es, "Retraso admitido (días)": es},
                  color=("Estado", lambda v: {"REVISAR": "color: #d1495b; font-weight: bold", "OK": "color: #2e9e5b"}.get(v, "")))
    st.caption("Los precios deberían llegar hasta ayer y el refinado, hasta el último día laborable. El Brent se publica con "
               "unos días de retraso. Si una fuente no responde, la actualización sigue con los datos anteriores y "
               "aquí aparece como REVISAR.")

# 2. Calendario fiscal ---------------------------------------------------------------------------
st.subheader("2. Calendario fiscal")
cal = resumen.get("calendario_fiscal")
if cal:
    a, b, c_ = st.columns(3)
    a.metric("IVA vigente", pct(cal['iva']))
    b.metric("Impuesto sobre Hidrocarburos (gasóleo)", f"{es(cal['ieh_gasoleo'], 3)} €/l")
    c_.metric("Impuesto sobre Hidrocarburos (gasolina)", f"{es(cal['ieh_gasolina'], 3)} €/l")
    texto = f"Vigente desde el {pd.Timestamp(cal['vigente_desde']):%d-%m-%Y} · {cal['norma']}."
    if cal.get("proximo_cambio"):
        texto += (f" **Próximo cambio: {pd.Timestamp(cal['proximo_cambio']):%d-%m-%Y}** "
                  f"· {cal['proximo_norma']}. Si el Gobierno lo prorroga o lo modifica, hay que actualizar "
                  f"`datos/referencia/calendario_fiscal.csv`.")
    st.markdown(texto)
    st.caption("El calendario es un dato de referencia mantenido a mano a partir del BOE. Con él se quitan los "
               "impuestos para modelizar y se vuelven a sumar en la previsión.")

# 3. Registro de modelos -------------------------------------------------------------------------
st.subheader("3. Modelos en uso")
if modelos.empty:
    st.info("No hay modelos registrados.")
else:
    tabla_mod = modelos.rename(columns={
        "modelo": "Modelo", "uso en la app": "Uso en la app", "tipo": "Tipo", "carburante": "Carburante",
        "datos hasta": "Datos hasta", "validación": "Validación",
        "error (cént./l)": "Error (cént./l)", "referencia (cént./l)": "Referencia (cént./l)", "guardado": "Guardado"})
    tabla_mod["Carburante"] = tabla_mod["Carburante"].map(NOMBRES).fillna(tabla_mod["Carburante"])
    mostrar_tabla(tabla_mod, {"Error (cént./l)": lambda v: es(v, 2), "Referencia (cént./l)": lambda v: es(v, 2),
                              "R²": lambda v: es(v, 2), "Datos hasta": fecha_es, "Guardado": fecha_es})
    st.caption("Error: error absoluto medio en la validación de cada modelo (explicativo: gasolineras no vistas; "
               "predictivo: 2026, frente a la referencia «igual que hoy»). El modelo predictivo se vuelve a entrenar cada "
               "trimestre con los datos nuevos (notebook 06, apartado 10).")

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
        # Las cifras grandes son del modelo en uso. Mientras no tenga previsiones comprobadas, son del anterior, y se dice
        actuales = evaluables[evaluables["modelo"] == MODELO_ACTUAL]
        if actuales.empty:
            st.warning("Estas cifras son del **modelo anterior**. El modelo en uso aún no tiene previsiones comprobadas.")
            actuales = evaluables
        tot = (actuales.assign(e_m=actuales["mae_modelo"] * actuales["evaluadas"],
                               e_i=actuales["mae_ingenua"] * actuales["evaluadas"])
               .groupby("carburante")[["e_m", "e_i", "evaluadas"]].sum())
        cols = st.columns(len(tot))
        for col, (carb, r) in zip(cols, tot.iterrows()):
            m, i = r["e_m"] / r["evaluadas"], r["e_i"] / r["evaluadas"]
            col.metric(f"{NOMBRES[carb]}: error del modelo", f"{es(m, 2)} cént./l",
                       delta=f"{pct(1 - m / i, signo=True)} frente a «igual que hoy» ({es(i, 2)})" if i > 0 else None,
                       delta_color="normal" if m <= i else "inverse")
        largo = evaluables.melt(id_vars=["fecha", "carburante"], value_vars=["mae_modelo", "mae_ingenua"],
                                var_name="serie", value_name="error")
        largo["serie"] = largo["serie"].map({"mae_modelo": "Modelo", "mae_ingenua": "Igual que hoy"})
        largo["carburante"] = largo["carburante"].map(NOMBRES)
        largo["error_txt"] = largo["error"].map(lambda v: es(v, 2))
        graf = (alt.Chart(largo).mark_line(point=True)
                .encode(x=alt.X("yearmonthdate(fecha):O", title="Día de la previsión", axis=alt.Axis(format="%d-%m", labelAngle=0)),
                        y=alt.Y("error:Q", title="Error medio (cént./l)",
                                axis=alt.Axis(labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
                        color=alt.Color("serie:N", title=None, legend=alt.Legend(orient="top")),
                        tooltip=[alt.Tooltip("carburante:N", title="Carburante"), alt.Tooltip("serie:N", title="Serie"),
                                 alt.Tooltip("fecha:T", title="Día", format="%d-%m-%Y"),
                                 alt.Tooltip("error_txt:N", title="Error (cént./l)")])
                .properties(height=240, width=340).facet(column=alt.Column("carburante:N", title=None)))
        st.altair_chart(graf)
        detalle = evaluables.rename(columns={
            "fecha": "Día", "carburante": "Carburante", "modelo": "Modelo", "previsiones": "Previsiones", "evaluadas": "Evaluadas",
            "cambio_real_medio": "Cambio real medio (cént./l)", "mae_modelo": "Error modelo (cént./l)",
            "mae_ingenua": "Error «igual que hoy» (cént./l)", "mejora": "Mejora",
            "acierto_reposta": "Acierto «Reposta hoy»", "acierto_espera": "Acierto «Espera»"})
        detalle["Carburante"] = detalle["Carburante"].map(NOMBRES)
        dos, porcentaje = (lambda v: es(v, 2)), (lambda v: pct(v, 1))
        mostrar_tabla(detalle, {"Día": fecha_es, "Previsiones": es, "Evaluadas": es, "Cambio real medio (cént./l)": dos,
                                "Error modelo (cént./l)": dos, "Error «igual que hoy» (cént./l)": dos, "Mejora": porcentaje,
                                "Acierto «Reposta hoy»": porcentaje, "Acierto «Espera»": porcentaje})
    st.caption("Cada previsión se compara con lo que pasó 7 días después: el error, sin impuestos, y el acierto del consejo, con el "
               "precio del surtidor. Si el modelo dejara de "
               "mejorar a «igual que hoy» durante varias semanas, sería la señal para revisarlo o reentrenarlo. «Anterior» son "
               "las previsiones hechas con el primer modelo, que se cambió en diciembre de 2026.")

# 5. Últimas actualizaciones -----------------------------------------------------------------------
st.subheader("5. Últimas actualizaciones")
if log.empty:
    st.info("Sin registro de actualizaciones (se crea al ejecutar `python actualizar.py`).")
else:
    tabla_log = log.iloc[::-1].rename(columns={
        "ejecutado": "Ejecutado", "modo": "Modo", "ultimo_dia_antes": "Último día antes", "ultimo_dia_despues":
        "Último día después", "minutos": "Minutos", "estado": "Estado", "detalle": "Detalle"})
    mostrar_tabla(tabla_log, {"Minutos": lambda v: es(v, 1), "Último día antes": fecha_es, "Último día después": fecha_es,
                              "Ejecutado": lambda v: "—" if pd.isna(v) else f"{pd.Timestamp(v):%d-%m-%Y %H:%M}"})
