"""
seguir_gasolinera.py · Enseña, paso a paso, cómo se calcula la previsión de una gasolinera.

    python herramientas/seguir_gasolinera.py "san fernando"       busca gasolineras por nombre o municipio
    python herramientas/seguir_gasolinera.py 14521                sigue la previsión de esa gasolinera
    python herramientas/seguir_gasolinera.py 14521 gasolina

No modifica nada. Usa los datos vivos y los modelos de modelos/.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from comun import DATOS, MODELOS, impuestos  # noqa: E402
from variables_modelo import HORIZONTE, VARS_MERCADO, Datos, escala, prever  # noqa: E402


def buscar(texto):
    est = pd.read_parquet(DATOS / "limpios" / "estaciones.parquet")
    hay = (est["rótulo"] + " " + est["municipio"]).str.contains(texto, case=False, regex=False, na=False)
    print(est.loc[hay, ["ideess", "rótulo", "municipio", "provincia"]].head(30).to_string(index=False))


def seguir(ideess, c):
    d = Datos(c, desde=pd.Timestamp.now().normalize() - pd.Timedelta(days=500))
    guardado = joblib.load(MODELOS / f"modelo_B_{c}.joblib")
    p, mercado = prever(d, guardado)
    if ideess not in set(p["ideess"]):
        sys.exit(f"La gasolinera {ideess} no tiene precio de {c} el {d.dias[-1]:%d-%m-%Y}")
    fila, k, t = p[p["ideess"] == ideess].iloc[0], int(np.where(d.est["ideess"] == ideess)[0][0]), len(d.dias) - 1

    # Paso 2 antes de corregir el nivel, para poder enseñarlo
    todas = np.searchsorted(d.est["ideess"], p["ideess"])
    x = d.variables(todas, np.full(len(p), t))
    s = escala(x["vol56"].to_numpy())
    x["mn"] = (mercado / s).astype("float32")
    paso2 = np.mean([m.predict(x[guardado["variables"]]) for m in guardado["paso2"]], axis=0) * s
    propia = paso2[(p["ideess"] == ideess).to_numpy()][0]

    objetivo = d.dias[t] + pd.Timedelta(days=HORIZONTE)
    iva, ieh = impuestos([d.dias[t], objetivo], c)
    if not d.pen[k]:
        iva, ieh = np.zeros(2), np.zeros(2)               # Canarias, Ceuta y Melilla: no se quitan impuestos
    neto, cambio = fila["neto_hoy_cent"], fila["cambio_previsto_cent"]
    final = (neto + cambio + 100 * ieh[1]) * (1 + iva[1])
    e = d.est.iloc[k]
    print(f"\n{e['rótulo']} · {e['municipio']} ({e['provincia']}) · {c}")
    print(f"Precio el {d.dias[t]:%d-%m-%Y}: {fila['surtidor_hoy_cent']:.1f} céntimos/l; sin impuestos, {neto:.2f}")
    print(f"\nPaso 1, mercado: {mercado:+.2f} céntimos en {HORIZONTE} días. Variables:")
    print(d.M.iloc[t][VARS_MERCADO].round(2).to_string())
    print(f"\nPaso 2, esta gasolinera: {propia:+.2f}. Sus {len(guardado['variables'])} variables:")
    print(x.iloc[int(np.where(p["ideess"] == ideess)[0][0])].round(2).to_string())
    peso = guardado["peso_mercado"]
    print(f"\nSe combinan: {propia:+.2f} + {peso} × ({mercado:+.2f} − {paso2.mean():+.2f}) = {cambio:+.2f} céntimos sin impuestos")
    print(f"Con los impuestos del {objetivo:%d-%m-%Y}: ({neto:.2f} {cambio:+.2f} + {100 * ieh[1]:.2f}) × {1 + iva[1]:.2f} = {final:.1f}")
    print(f"Cambio en el surtidor: {final - fila['surtidor_hoy_cent']:+.2f} céntimos (hay consejo a partir de 1)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1].isdigit():
        seguir(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "gasoleo")
    else:
        buscar(sys.argv[1])
