"""
prueba_fuga.py · Comprueba que las variables del modelo no usan datos del futuro.

    python herramientas/prueba_fuga.py                   prueba el 15-10-2026 con los dos carburantes
    python herramientas/prueba_fuga.py 2026-11-10

Calcula las variables de ese día dos veces: con todos los datos y con una copia en la que se ha borrado lo posterior.
Tienen que salir iguales. Hay que ejecutarla siempre que se añada o cambie una variable. No modifica nada.
Conviene elegir un día laborable que no sea víspera ni día siguiente de festivo en EE. UU.: el dato del refinado se coloca
en el siguiente día con precio, y en la copia recortada ese día aún no se conoce y se supone que es el siguiente laborable.
"""
import shutil
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from comun import CARBURANTES, DATOS  # noqa: E402
from variables_modelo import Datos  # noqa: E402

dia = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-10-15")
desde = dia - pd.Timedelta(days=500)
bien = True
with tempfile.TemporaryDirectory() as tmp:
    corta = Path(tmp)
    (corta / "limpios" / "precios_diarios").mkdir(parents=True)
    (corta / "externos").mkdir()
    shutil.copytree(DATOS / "referencia", corta / "referencia")
    shutil.copy(DATOS / "limpios" / "estaciones.parquet", corta / "limpios")
    for anio in range(desde.year, dia.year + 1):
        p = pd.read_parquet(DATOS / "limpios" / "precios_diarios" / f"precios_{anio}.parquet")
        p[p["fecha"] <= dia].to_parquet(corta / "limpios" / "precios_diarios" / f"precios_{anio}.parquet")
    for f in ("brent_eurusd.parquet", "refinados.parquet"):
        x = pd.read_parquet(DATOS / "externos" / f)
        x[x["fecha"] <= dia].to_parquet(corta / "externos" / f)

    for c in CARBURANTES:
        completo, recortado = Datos(c, desde=desde), Datos(c, base=corta, desde=desde)
        t = completo.t(dia)
        i = np.where(np.isfinite(completo.neto[:, t]))[0]
        a, b = (d.variables(i, np.full(len(i), t)).assign(**d.M.iloc[t].add_prefix("mercado_")) for d in (completo, recortado))
        distintas = [v for v in a if not np.allclose(a[v], b[v], atol=1e-3, equal_nan=True)]
        bien &= not distintas
        print(f"{c}, {dia:%d-%m-%Y}: {len(i):,} gasolineras y {a.shape[1]} variables ·",
              "IGUALES, no hay fuga" if not distintas else f"DISTINTAS: {distintas}")
sys.exit(0 if bien else 1)
