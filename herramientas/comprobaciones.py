"""
comprobaciones.py · Pruebas adicionales que cita la memoria y no están en los notebooks.

    python herramientas/comprobaciones.py cohete              apartado 5: otras versiones del análisis, cointegración y coste
    python herramientas/comprobaciones.py explicativo         apartado 4: media por enseña e intervalos de confianza
    python herramientas/comprobaciones.py clasicos gasoleo    apartado 6: modelos clásicos de series sobre el precio medio (10 min)
    python herramientas/comprobaciones.py ablacion gasoleo    apartado 6: qué aporta cada pieza del modelo (1 hora o más)

Todas leen la copia congelada. No guardan ni modifican nada: solo escriben resultados en pantalla.
Para no duplicar código, ejecutan las celdas de los notebooks y añaden lo que falta.
"""
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)
sys.path.append(str(RAIZ / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")                                     # sin ventanas
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import comun  # noqa: E402

comun.guardar_figura = lambda *_: None                    # las celdas reutilizadas no pueden sobrescribir figuras
pd.set_option("display.width", 200)


def celdas(notebook, hasta):
    """Ejecuta las celdas de código de un notebook hasta la que contiene el texto 'hasta' (incluida) y devuelve sus variables."""
    v = {"__name__": "notebook", "display": print}
    for c in json.loads((RAIZ / notebook).read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] != "code":
            continue
        texto = "".join(c["source"])
        exec(compile(texto, notebook, "exec"), v)
        if hasta in texto:
            return v
    raise ValueError(f"No se encuentra '{hasta}' en {notebook}")


def mejora(y, previsto, referencia=0):
    return 100 * (1 - np.abs(y - previsto).mean() / np.abs(y - referencia).mean())


def cohete():
    from statsmodels.tsa.stattools import coint
    v = celdas("05_cohete_y_pluma.ipynb", "coste = pd.DataFrame")
    semanal, estimar, traslado, modelos = v["semanal"], v["estimar"], v["traslado"], v["modelos"]
    anio, brent = semanal.index.year, semanal["brent"]
    for c, nombre in comun.CARBURANTES.items():
        precio, refinado = semanal[f"{c}_neto"], semanal[f"refinado_{c}"]
        versiones = {"Principal": modelos[nombre],
                     "Sin 2008, 2009 y 2020": estimar(precio, brent, quitar=anio.isin([2008, 2009, 2020])),
                     "Sin 2022": estimar(precio, brent, quitar=anio.isin([2022])),
                     "Sin 2022 ni 2026": estimar(precio, brent, quitar=anio.isin([2022, 2026])),
                     "Del refinado al surtidor": estimar(precio, refinado),
                     "Del Brent al refinado": estimar(refinado, brent)}
        for semanas in (4, 8):
            v["SEMANAS"] = semanas
            versiones[f"Con {semanas} semanas"] = estimar(precio, brent)
        v["SEMANAS"] = 6

        # Con término de corrección del error: la desviación de la semana anterior respecto a la relación de largo plazo
        z = pd.concat([precio, brent, refinado], axis=1).dropna()
        x = pd.DataFrame({"error": sm.OLS(z.iloc[:, 0], sm.add_constant(z["brent"])).fit().resid.reindex(precio.index).shift(1)})
        for k in range(7):
            x[f"sube_{k}"] = brent.diff().clip(lower=0).shift(k)
            x[f"baja_{k}"] = brent.diff().clip(upper=0).shift(k)
        datos = sm.add_constant(x).assign(y=precio.diff()).dropna()
        versiones["Con corrección del error"] = sm.OLS(datos.pop("y"), datos).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

        print(f"\n{nombre}: traslado a 2 semanas")
        print(pd.DataFrame({n: traslado(m, 2) for n, m in versiones.items()}).T[["subidas", "bajadas", "diferencia", "p"]].round(3))
        print(f"Cointegración (Engle-Granger): con el Brent, p = {coint(z.iloc[:, 0], z['brent'])[1]:.2f}; "
              f"con el refinado, p = {coint(z.iloc[:, 0], z.iloc[:, 2])[1]:.2f}")
        ha_bajado = float(np.squeeze(modelos[nombre].t_test(" + ".join(f"{7 - k}*baja_{k}" for k in range(7)) + " = 0").effect))
        print(f"Coste frente a bajar igual que sube: {v['coste'].loc[nombre, '€ de más']:.1f} €; "
              f"frente a un traslado completo e inmediato: {(28 - 21 - ha_bajado) * 10 * 1.21 * 0.5:.1f} €")


def explicativo():
    import lightgbm as lgb
    v = celdas("04_modelo_explicativo_gasoleo.ipynb", "def medir")
    ent, prueba, objetivo, variables, medir = v["ent"], v["prueba"], v["OBJETIVO"], v["VARIABLES"], v["medir"]
    grupo = ["tipo_marca", "marca_top"]
    media = ent.groupby(grupo, observed=True)[objetivo].mean()
    por_marca = np.array([media.get(k, 0) for k in prueba.set_index(grupo).index])
    ajustes = json.loads((comun.MODELOS / "modelo_A_gasoleo.json").read_text(encoding="utf-8"))["hiperparametros"]
    modelo = lgb.LGBMRegressor(**ajustes, subsample_freq=1, random_state=42, verbose=-1).fit(ent[variables], ent[objetivo])
    previsto, real = modelo.predict(prueba[variables]), prueba[objetivo]
    print(pd.DataFrame({"Media de su enseña": medir(real, por_marca), "LightGBM": medir(real, previsto)}).T.round(2))

    # Intervalos: se sortean gasolineras enteras
    e = pd.DataFrame({"id": prueba["ideess"], "modelo": (real - previsto).abs(), "marca": (real - por_marca).abs(), "n": 1}).groupby("id").sum().to_numpy()
    azar = np.random.default_rng(0)
    s = np.array([e[azar.integers(0, len(e), len(e))].sum(axis=0) for _ in range(3000)])
    print("Error de LightGBM, intervalo del 95 %:", np.percentile(s[:, 0] / s[:, 2], [2.5, 97.5]).round(2))
    print("Reducción frente a la media de su enseña (%):", np.percentile(100 * (1 - s[:, 0] / s[:, 1]), [2.5, 97.5]).round(1))


def clasicos(c):
    v = celdas(f"06_modelo_predictivo_{c}.ipynb", 'mercado["inercia"]')
    m, d = v["mercado"], v["d"]
    indice, refinado, y = pd.Series(d.mkt), pd.Series(d.refinado), m["y"]
    margen = indice - refinado
    ar = pd.DataFrame({f"precio_{k}": indice.diff().shift(k) for k in range(28)})
    ce = ar.assign(**{f"refinado_{k}": refinado.diff().shift(k) for k in range(28)}, error=margen - margen.rolling(365, min_periods=180).mean())
    # Las mismas fechas de reajuste que el paso 1: cada año y, en 2026, cada mes
    cortes = list(pd.date_range("2022-01-01", "2026-01-01", freq="YS")) + list(pd.date_range("2026-02-01", d.dias[-1], freq="MS"))
    previsiones = {}
    for nombre, x in (("Solo cambios anteriores (AR)", ar), ("Corrección del error, con refinado", ce)):
        x, p = sm.add_constant(x).reindex(m.index), pd.Series(np.nan, m.index)
        for a, b in zip(cortes, cortes[1:] + [d.dias[-1] + pd.Timedelta(days=1)]):
            aprender = (m.index < d.t(a) - 7) & ~m["fiscal"] & y.notna() & x.notna().all(axis=1)
            prever = (m.index >= d.t(a)) & (m.index < d.t(b))
            p[prever] = x[prever].fillna(0).to_numpy() @ np.linalg.lstsq(x[aprender].to_numpy(), y[aprender].to_numpy(), rcond=None)[0]
        previsiones[nombre] = p
    previsiones.update({"Regla de inercia": m["inercia"], "Paso 1 (elegido)": m["previsto"]})
    q = m[(m["fecha"] >= "2022-01-01") & y.notna()]
    tabla = pd.DataFrame({n: {a: mejora(g["y"], p[g.index]) for a, g in q.groupby(q["fecha"].dt.year)} for n, p in previsiones.items()}).T
    print(f"\n{c}: mejora frente a 'igual que hoy' en el precio medio de España (%)")
    print(tabla.assign(media=tabla.mean(axis=1)).round(1).to_string())


def ablacion(c):
    v = celdas(f"06_modelo_predictivo_{c}.ipynb", "PESO_MERCADO = 0.5")
    r, x, t, filas = v["r"].reset_index(drop=True), v["x"], v["t"], v["filas"]
    propias = [n for n in v["VARIABLES"] if n != "mn"]
    for n in v["VARS_MERCADO"]:
        x[f"mercado_{n}"] = v["d"].M[n].reindex(t).to_numpy()
    casos = {"Un modelo, solo variables propias": propias,
             "Un modelo, con las del mercado": propias + [f"mercado_{n}" for n in v["VARS_MERCADO"]]}
    for nombre, variables in casos.items():
        p = np.full(len(x), np.nan)
        for a, b in zip(v["limites"], v["limites"][1:]):
            prueba = (t >= a) & (t < b)
            p[prueba] = v["predecir"](v["entrenar"](a, variables), prueba, variables)
        r[nombre] = p[filas]
    casos = ["inercia", *casos, "paso2", "modelo"]
    print(f"\n{c}: mejora frente a 'igual que hoy' por gasolinera, 2022-2026 (%)")
    print(pd.Series({n: mejora(r["y"], r[n]) for n in casos}).round(1).to_string())
    e = pd.DataFrame({"modelo": (r["y"] - r["modelo"]).abs(), "uno": (r["y"] - r[casos[2]]).abs()}).groupby(r["t"] // 14).sum().to_numpy()
    azar = np.random.default_rng(0)
    s = np.array([e[azar.integers(0, len(e), len(e))].sum(axis=0) for _ in range(3000)])
    print("Reducción del error del modelo final frente a un solo modelo (%):", np.percentile(100 * (1 - s[:, 0] / s[:, 1]), [2.5, 97.5]).round(1))


if __name__ == "__main__":
    pruebas = {"cohete": cohete, "explicativo": explicativo, "clasicos": clasicos, "ablacion": ablacion}
    if len(sys.argv) < 2 or sys.argv[1] not in pruebas:
        sys.exit(__doc__)
    pruebas[sys.argv[1]](*(sys.argv[2:] or ["gasoleo"] if sys.argv[1] in ("clasicos", "ablacion") else []))
