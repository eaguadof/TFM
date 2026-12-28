"""
comun.py · Lo que comparten todos los notebooks y la app: carpetas, impuestos, colores y figuras.

    from comun import DATOS, MEMORIA, guardar_figura, sin_impuestos
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

# --- Carpetas ------------------------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
FIN_MEMORIA = pd.Timestamp("2026-11-21")            # último día de los datos usados en la memoria


def _buscar(nombre):
    """Busca una carpeta en la raíz del proyecto o un nivel por encima."""
    for base in (RAIZ, RAIZ.parent):
        if (base / nombre).exists():
            return base / nombre
    return RAIZ / nombre


DATOS = _buscar("datos")                             # datos vivos: crecen con cada actualización
_COPIA = _buscar(f"datos_memoria_hasta_{FIN_MEMORIA:%Y-%m-%d}") / "datos"
MEMORIA = _COPIA if _COPIA.exists() else DATOS       # copia congelada: con ella se reproducen las cifras
FIGURAS = RAIZ / "figuras"
MODELOS = RAIZ / "modelos"

# --- Nombres y colores ------------------------------------------------------------------------------------
CARBURANTES = {"gasoleo": "Gasóleo A", "gasolina": "Gasolina 95"}
PENINSULA = "Península y Baleares"
ORDEN_MARCA = ["Gran operador", "Otras redes", "Independiente", "Supermercado", "Low cost"]
COLORES = {"Gran operador": "#1f77b4", "Otras redes": "#9467bd", "Independiente": "#7f7f7f",
           "Supermercado": "#2ca02c", "Low cost": "#d62728", "Gas natural": "#bcbd22"}
AZUL, NARANJA, ROJO, GRIS = "#1f77b4", "#ff7f0e", "#d62728", "#bbbbbb"


def ruta(p):
    """Ruta como texto con barras normales: es la forma que entiende DuckDB también en Windows."""
    return Path(p).as_posix()


def conectar():
    """Conexión a DuckDB con la memoria limitada, para que funcione en un ordenador de 16 GB."""
    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'")
    try:
        con.execute("SET enable_progress_bar = false")       # sin barras de progreso en los notebooks
    except duckdb.Error:
        pass                                                 # si falta ipywidgets, ya no se muestran
    return con


# --- Impuestos ----------------------------------------------------------------------------------------------
def leer_calendario(datos=DATOS):
    """Calendario fiscal: una fila por cada cambio de IVA o de Impuesto sobre Hidrocarburos (IEH).
    Es un dato de referencia mantenido a mano con el BOE. Editar con VS Code o el Bloc de notas, no con Excel."""
    return pd.read_csv(Path(datos) / "referencia" / "calendario_fiscal.csv", parse_dates=["desde"]).sort_values("desde")


def impuestos(dias, carburante, datos=DATOS):
    """IVA (0,21) e IEH (€/l) en vigor cada día: los de la última norma anterior o de ese mismo día."""
    calendario = leer_calendario(datos).set_index("desde")
    vigentes = calendario.reindex(pd.DatetimeIndex(dias), method="ffill")
    return vigentes["iva"].to_numpy(), vigentes[f"ieh_{carburante}"].to_numpy()


def sin_impuestos(precio, carburante, datos=DATOS):
    """Serie diaria en surtidor (€/l) -> precio sin IVA ni IEH (€/l). El índice tiene que ser la fecha."""
    iva, ieh = impuestos(precio.index, carburante, datos)
    return precio / (1 + iva) - ieh


# --- Figuras ---------------------------------------------------------------------------------------------------
def estilo():
    """Mismo aspecto en todas las figuras de la memoria."""
    plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def guardar_figura(fig, nombre):
    """Guarda la figura en figuras/ para la memoria."""
    FIGURAS.mkdir(exist_ok=True)
    fig.savefig(FIGURAS / f"{nombre}.png", dpi=150, bbox_inches="tight")
