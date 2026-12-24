"""
prediccion.py · Previsión del precio a 7 días para el último día con datos (modelo del notebook 06).

El notebook 06 calcula las variables del modelo para todo el histórico y entrena los modelos. Este módulo
hace lo mismo, pero SOLO PARA EL ÚLTIMO DÍA con datos, y aplica los modelos guardados en
modelos/modelo_B_<carburante>.joblib. Lo usa preparar_app.py; no hace falta ejecutarlo a mano.

Las variables se calculan exactamente igual que en el notebook 06 (mismas fórmulas, mismos retrasos del Brent y
del refinado, mismas redes). Si se cambia una variable en el 06, hay que cambiarla también aquí.

Resultado para cada gasolinera:
    precio_hoy            precio en surtidor del último día (€/l)
    cambio_modelo_cent    cambio previsto del precio SIN impuestos en 7 días (céntimos/l), media de los modelos
    cambio_previsto_cent  el mismo cambio con la corrección prudente (lo que se muestra)
    precio_previsto       precio previsto en surtidor dentro de 7 días, con los impuestos del calendario fiscal (€/l)
    consejo               "Reposta hoy", "Espera" o "Sin consejo claro" (con la predicción sin corrección prudente)
    cambio_fiscal         True si los impuestos cambian en los próximos 7 días
"""
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

PENINSULA = "Península y Baleares"
PEN_SQL = f"(CASE WHEN b.territorio = '{PENINSULA}' THEN 1 ELSE 0 END)"   # 1 = se aplican IVA e IEH


def ruta(p):
    """Ruta en el formato que entiende DuckDB también en Windows."""
    return Path(p).as_posix()


def n_sql(col, a):
    """Precio sin impuestos en SQL: la columna 'col' de la tabla b con los impuestos de la tabla 'a'."""
    return f"({col} / (1 + {a}.iva * {PEN_SQL}) - {a}.ieh * {PEN_SQL})"


def neto(precio, iva, ieh):
    """Precio en surtidor → precio sin impuestos."""
    return precio / (1 + iva) - ieh


def impuestos_diarios(base, carburante):
    """IVA e IEH de cada día de 2020 a 2030, según el calendario fiscal (el último cambio anterior a cada fecha)."""
    calendario = pd.read_csv(Path(base) / "datos" / "referencia" / "calendario_fiscal.csv", parse_dates=["desde"])
    dias = pd.date_range("2020-01-01", "2030-12-31", freq="D")
    imp = (calendario.sort_values("desde").set_index("desde")[["iva", f"ieh_{carburante}"]]
           .reindex(dias, method="ffill"))
    imp.columns = ["iva", "ieh"]
    return imp


def prever(carburante, base):
    """Previsión a 7 días de cada gasolinera para el último día de la tabla B.
    Devuelve (tabla con una fila por gasolinera, diccionario con la información del modelo)."""
    base = Path(base)
    c = carburante
    fichero_b = ruta(base / "datos" / "modelado" / "tabla_B_diaria.parquet")

    info = json.loads((base / "modelos" / f"modelo_B_{c}.json").read_text(encoding="utf-8"))
    guardado = joblib.load(base / "modelos" / f"modelo_B_{c}.joblib")
    modelos, variables = guardado["modelos"], guardado["variables"]

    con = duckdb.connect()
    con.execute("SET memory_limit = '6GB'")

    # --- Impuestos de cada día (tabla 'impuestos' para DuckDB) ---
    imp = impuestos_diarios(base, c)
    con.register("impuestos", pd.DataFrame({"fecha": imp.index.date, "iva": imp["iva"].to_numpy(),
                                            "ieh": imp["ieh"].to_numpy()}))

    # --- Marca y grupo de cada gasolinera (para la red) ---
    est = pd.read_parquet(base / "datos" / "limpios" / "estaciones.parquet", columns=["ideess", "grupo", "tipo_marca"])
    con.register("est", est)
    lista_redes = ", ".join(f"'{r}'" for r in info["redes_propias"])
    red_sql = f"(CASE WHEN e.grupo IN ({lista_redes}) THEN e.grupo ELSE COALESCE(e.tipo_marca, 'Independiente') END)"

    fin = pd.Timestamp(con.sql(f"SELECT MAX(fecha) AS f FROM '{fichero_b}' WHERE {c}_hoy IS NOT NULL").df().iloc[0, 0])
    f_fin = f"DATE '{fin:%Y-%m-%d}'"

    # ------------------------------------------------------------------------------------------------
    # 1. Variables del mercado (paso 2 del notebook 06): se calculan con toda la serie y se toma el último día
    # ------------------------------------------------------------------------------------------------
    cambio = con.sql(f"""
        SELECT b.fecha, AVG({n_sql(f"b.{c}_hoy", "i0")} - {n_sql(f"b.{c}_lag1", "i1")}) AS cambio_medio
        FROM '{fichero_b}' b
        JOIN impuestos i0 ON i0.fecha = b.fecha
        JOIN impuestos i1 ON i1.fecha = CAST(b.fecha - INTERVAL 1 DAY AS DATE)
        WHERE b.territorio = '{PENINSULA}' AND b.{c}_hoy IS NOT NULL AND b.{c}_lag1 IS NOT NULL
        GROUP BY b.fecha ORDER BY b.fecha
    """).df()
    cambio["fecha"] = pd.to_datetime(cambio["fecha"])
    cambio = cambio.set_index("fecha").asfreq("D")
    cambio["cambio_medio"] = cambio["cambio_medio"].fillna(0)            # días sin datos: sin cambio

    nacional = pd.read_parquet(base / "datos" / "modelado" / "tabla_brent_nacional.parquet")
    nacional["fecha"] = pd.to_datetime(nacional["fecha"])
    nacional = nacional.set_index("fecha").sort_index().asfreq("D").ffill()
    media = nacional[f"{c}_medio"]
    media_neta = neto(media, imp["iva"].reindex(media.index), imp["ieh"].reindex(media.index))
    inicio = cambio.index[0]
    precio_nac = (media_neta[inicio] + cambio["cambio_medio"].cumsum()).reindex(media.index)   # índice encadenado

    brent_l = nacional["brent_eur_litro"].shift(info["retraso_brent_dias"])
    ref_l = nacional[f"refinado_{c}_eur_litro"].shift(info["retraso_refinado_dias"])
    margen = precio_nac - brent_l
    margen_ref = precio_nac - ref_l
    crack = ref_l - brent_l
    mercado = 100 * pd.DataFrame({
        "brent_rel365": brent_l - brent_l.rolling(365, min_periods=90).mean(),
        "brent_var7_r": brent_l - brent_l.shift(7),
        "brent_var14": brent_l - brent_l.shift(14),
        "brent_var28": brent_l - brent_l.shift(28),
        "mercado_var1": precio_nac - precio_nac.shift(1),
        "mercado_var7": precio_nac - precio_nac.shift(7),
        "mercado_var14": precio_nac - precio_nac.shift(14),
        "vol_mercado14": precio_nac.diff().rolling(14, min_periods=7).std(),
        "brecha_margen": margen - margen.rolling(365, min_periods=90).mean(),
        "refinado_var7": ref_l - ref_l.shift(7),
        "refinado_var14": ref_l - ref_l.shift(14),
        "brecha_refino": margen_ref - margen_ref.rolling(365, min_periods=90).mean(),
        "crack_var14": crack - crack.shift(14),
    })
    mercado_hoy = mercado.loc[fin]

    # ------------------------------------------------------------------------------------------------
    # 2. Variables propias de cada gasolinera (paso 3 del 06), solo para el último día.
    #    Se leen 130 días: las ventanas más largas son de 90 días.
    # ------------------------------------------------------------------------------------------------
    desde = f"DATE '{fin - pd.Timedelta(days=130):%Y-%m-%d}'"
    propias = con.sql(f"""
        WITH base AS (
            SELECT b.fecha, b.ideess, {n_sql(f"b.{c}_hoy", "i")} AS neto,
                   CASE WHEN b.{c}_hoy <> LAG(b.{c}_hoy) OVER (PARTITION BY b.ideess ORDER BY b.fecha)
                        THEN 1 ELSE 0 END AS cambia
            FROM '{fichero_b}' b JOIN impuestos i ON i.fecha = b.fecha
            WHERE b.{c}_hoy IS NOT NULL AND b.fecha >= {desde}
        ),
        v AS (
            SELECT fecha, ideess,
                   100 * (neto - AVG(neto) OVER w7) AS dist_media7,
                   AVG(cambia) OVER w28 AS frec_cambio_28,
                   AVG(cambia) OVER w90 AS frec_cambio_90,
                   COALESCE(LEAST(DATE_DIFF('day', MAX(CASE WHEN cambia = 1 THEN fecha END) OVER wtodo, fecha), 90), 90)
                       AS dias_desde_cambio
            FROM base
            WINDOW w7  AS (PARTITION BY ideess ORDER BY fecha RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING),
                   w28 AS (PARTITION BY ideess ORDER BY fecha RANGE BETWEEN INTERVAL 27 DAY PRECEDING AND CURRENT ROW),
                   w90 AS (PARTITION BY ideess ORDER BY fecha RANGE BETWEEN INTERVAL 89 DAY PRECEDING AND CURRENT ROW),
                   wtodo AS (PARTITION BY ideess ORDER BY fecha ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        )
        SELECT * EXCLUDE (fecha) FROM v WHERE fecha = {f_fin}
    """).df()

    # Índice de cada red: cambio en el último día y en los últimos 7 días
    red = con.sql(f"""
        SELECT b.fecha, {red_sql} AS red,
               AVG({n_sql(f"b.{c}_hoy", "i0")} - {n_sql(f"b.{c}_lag1", "i1")}) AS cambio_medio
        FROM '{fichero_b}' b
        LEFT JOIN est e ON e.ideess = b.ideess
        JOIN impuestos i0 ON i0.fecha = b.fecha
        JOIN impuestos i1 ON i1.fecha = CAST(b.fecha - INTERVAL 1 DAY AS DATE)
        WHERE b.{c}_hoy IS NOT NULL AND b.{c}_lag1 IS NOT NULL
          AND b.fecha > CAST({f_fin} - INTERVAL 7 DAY AS DATE) AND b.fecha <= {f_fin}
        GROUP BY ALL
    """).df()
    red["fecha"] = pd.to_datetime(red["fecha"])
    red_vars = pd.DataFrame({
        "red_var1": 100 * red[red["fecha"] == fin].groupby("red")["cambio_medio"].sum(),
        "red_var7": 100 * red.groupby("red")["cambio_medio"].sum(),
    }).fillna({"red_var1": 0}).reset_index()

    # ------------------------------------------------------------------------------------------------
    # 3. Fila de cada gasolinera el último día (como cargar() en el 06, sin el objetivo)
    # ------------------------------------------------------------------------------------------------
    hoy, lag1, lag7 = n_sql(f"b.{c}_hoy", "i0"), n_sql(f"b.{c}_lag1", "i1"), n_sql(f"b.{c}_lag7", "i7a")
    df = con.sql(f"""
        SELECT b.ideess, b.{c}_hoy AS precio_hoy,
               100 * {hoy} AS neto_hoy_cent,
               100 * ({hoy} - {lag1}) AS cambio_1d,
               100 * ({hoy} - {lag7}) AS cambio_7d,
               100 * b.{c}_dif_prov AS {c}_dif_prov,
               b.dia_semana, CAST(b.es_24h AS INTEGER) AS es_24h,
               b.competidores_1km, b.competidores_3km, b.dist_competidor_km, b.baratas_3km, b.dist_barata_km,
               b.tipo_marca, b.territorio, {red_sql} AS red,
               i0.iva * {PEN_SQL} AS iva_hoy, i0.ieh * {PEN_SQL} AS ieh_hoy,
               i7.iva * {PEN_SQL} AS iva_t7, i7.ieh * {PEN_SQL} AS ieh_t7
        FROM '{fichero_b}' b
        LEFT JOIN est e ON e.ideess = b.ideess
        JOIN impuestos i0  ON i0.fecha  = b.fecha
        JOIN impuestos i1  ON i1.fecha  = CAST(b.fecha - INTERVAL 1 DAY AS DATE)
        JOIN impuestos i7a ON i7a.fecha = CAST(b.fecha - INTERVAL 7 DAY AS DATE)
        JOIN impuestos i7  ON i7.fecha  = CAST(b.fecha + INTERVAL 7 DAY AS DATE)
        WHERE b.fecha = {f_fin} AND b.{c}_hoy IS NOT NULL
    """).df()
    con.close()

    df = df.merge(propias, on="ideess", how="left").merge(red_vars, on="red", how="left")
    for v, valor in mercado_hoy.items():
        df[v] = valor
    df["rezago_mercado"] = df["mercado_var7"] - df["cambio_7d"]
    df["rezago_red"] = df["red_var7"] - df["cambio_7d"]
    for col in info["variables_categoricas"]:
        df[col] = pd.Categorical(df[col], categories=info["categorias"][col])

    # ------------------------------------------------------------------------------------------------
    # 4. Predicción, corrección prudente, consejo y precio previsto en el surtidor
    # ------------------------------------------------------------------------------------------------
    p = np.mean([m.predict(df[variables]) for m in modelos], axis=0)
    u, f = info["prudente"]["umbral_cent"], info["prudente"]["factor"]
    u_rep = info["consejo"]["reposta_si_sube_mas_de_cent"]
    u_esp = info["consejo"]["espera_si_baja_mas_de_cent"]

    df["cambio_modelo_cent"] = p
    df["cambio_previsto_cent"] = np.where(np.abs(p) >= u, f * p, 0.0)
    df["consejo"] = np.select([p > u_rep, p < -u_esp], ["Reposta hoy", "Espera"], "Sin consejo claro")
    df["precio_previsto"] = ((df["neto_hoy_cent"] + df["cambio_previsto_cent"]) / 100 + df["ieh_t7"]) * (1 + df["iva_t7"])
    df["cambio_fiscal"] = ((df["iva_hoy"] - df["iva_t7"]).abs() > 1e-9) | ((df["ieh_hoy"] - df["ieh_t7"]).abs() > 1e-9)
    df["fecha"] = fin

    columnas = ["fecha", "ideess", "precio_hoy", "neto_hoy_cent", "cambio_modelo_cent", "cambio_previsto_cent",
                "precio_previsto", "consejo", "cambio_fiscal"]
    return df[columnas], info
