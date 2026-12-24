"""
actualizar.py · Pone la app al día con un solo comando.

Se ejecuta desde la carpeta del TFM (en Anaconda Prompt):
    cd C:\\Users\\Elvira\\Documents\\TFM
    python actualizar.py                 # descarga días nuevos, limpia, rehace tablas y prepara la app
    python actualizar.py --sin-descarga  # no descarga: solo notebook 02 y preparar_app.py
    python actualizar.py --solo-app      # solo preparar_app.py (por ejemplo, tras cambiar un modelo)

Pasos:
    0. Comprueba que existe la copia de los datos de la memoria (congelados hasta el 21-11-2026).
       La primera vez, créala con:  python actualizar.py --hacer-copia
    1. Ejecuta el notebook 01 (descarga con curl los días nuevos y los datos externos).
    2. Ejecuta el notebook 02 (limpieza, competencia, tablas A, B y del Brent, control de actualización).
    3. Ejecuta src/preparar_app.py (precio actual, "cara para lo que es", previsión a 7 días).
Los notebooks se ejecutan sin abrir Jupyter y la copia ejecutada se guarda en registros/ejecuciones/,
así los originales no se tocan. Si un paso falla, se para y lo apunta en registros/actualizaciones.csv.
"""
import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

# --- Configuración (cambia los nombres si tus notebooks se llaman distinto) ---------------------
BASE = Path(__file__).resolve().parent
NOTEBOOK_01 = BASE / "01_obtencion_datos.ipynb"
NOTEBOOK_02 = BASE / "02_limpieza_y_tablas.ipynb"
PREPARAR_APP = BASE / "src" / "preparar_app.py"
COPIA_MEMORIA = BASE / "datos_memoria_hasta_2026-11-21"    # copia de los datos con los que se hizo la memoria
CARPETAS_A_COPIAR = ["datos/limpios", "datos/modelado", "datos/referencia", "datos/externos"]
REGISTROS = BASE / "registros"
EJECUCIONES = REGISTROS / "ejecuciones"
LOG = REGISTROS / "actualizaciones.csv"


def ultimo_dia_con_precios():
    """Último día de los precios limpios (o None si aún no hay)."""
    ficheros = sorted((BASE / "datos" / "limpios" / "precios_diarios").glob("precios_*.parquet"))
    if not ficheros:
        return None
    f = ficheros[-1].as_posix()
    return pd.Timestamp(duckdb.sql(f"SELECT MAX(fecha) AS f FROM '{f}'").df().iloc[0, 0]).date()


def hacer_copia():
    """Copia las carpetas de datos que cambian al actualizar (los datos en bruto no cambian: solo se añaden días)."""
    if COPIA_MEMORIA.exists():
        print(f"La copia ya existe: {COPIA_MEMORIA.name}. No se toca.")
        return
    print(f"Copiando los datos de la memoria en {COPIA_MEMORIA.name} (puede tardar unos minutos)...")
    for carpeta in CARPETAS_A_COPIAR:
        origen = BASE / carpeta
        if origen.exists():
            shutil.copytree(origen, COPIA_MEMORIA / carpeta)
            print(f"  copiado {carpeta}")
    tamano = sum(f.stat().st_size for f in COPIA_MEMORIA.rglob("*") if f.is_file()) / 1e9
    print(f"Copia terminada: {tamano:.1f} GB. Para volver a los datos de la memoria, copia estas carpetas sobre datos/.")


def ejecutar_notebook(notebook, etiqueta):
    """Ejecuta un notebook de principio a fin sin abrir Jupyter y guarda la copia ejecutada."""
    if not notebook.exists():
        raise FileNotFoundError(f"No encuentro {notebook.name}: revisa el nombre en la configuración de actualizar.py")
    salida = f"{notebook.stem}_{datetime.now():%Y%m%d_%H%M}"
    orden = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
             "--ExecutePreprocessor.timeout=-1", f"--output-dir={EJECUCIONES}", f"--output={salida}", str(notebook)]
    print(f"\n[{etiqueta}] Ejecutando {notebook.name}... (la copia ejecutada irá a registros/ejecuciones/{salida}.ipynb)")
    r = subprocess.run(orden, cwd=BASE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stderr[-3000:])             # el final del error, que es donde se ve qué celda falló
        raise RuntimeError(f"Falló {notebook.name}")


def ejecutar_script(script, etiqueta):
    print(f"\n[{etiqueta}] Ejecutando {script.relative_to(BASE)}...")
    r = subprocess.run([sys.executable, str(script)], cwd=BASE)
    if r.returncode != 0:
        raise RuntimeError(f"Falló {script.name}")


def apuntar(fila):
    """Añade una línea al registro de actualizaciones (gobierno del dato: quién, cuándo y qué resultado)."""
    REGISTROS.mkdir(exist_ok=True)
    df = pd.DataFrame([fila])
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Pone la app al día con un solo comando.")
    parser.add_argument("--sin-descarga", action="store_true", help="no ejecuta el notebook 01")
    parser.add_argument("--solo-app", action="store_true", help="solo ejecuta preparar_app.py")
    parser.add_argument("--hacer-copia", action="store_true", help="crea la copia de los datos de la memoria y termina")
    args = parser.parse_args()

    if args.hacer_copia:
        hacer_copia()
        return

    # 0. La copia de los datos de la memoria debe existir antes de tocar las tablas
    if not args.solo_app and not COPIA_MEMORIA.exists():
        print("ALTO: no existe la copia de los datos de la memoria (congelados hasta el 21-11-2026).\n"
              "Si actualizas sin ella, las tablas se rehacen con los días nuevos y no podrás reproducir las cifras.\n"
              "Créala primero con:  python actualizar.py --hacer-copia")
        sys.exit(1)

    EJECUCIONES.mkdir(parents=True, exist_ok=True)
    inicio = time.time()
    antes = ultimo_dia_con_precios()
    pasos = ([] if args.solo_app or args.sin_descarga else [("1/3 Descarga", lambda: ejecutar_notebook(NOTEBOOK_01, "1/3 Descarga"))]) \
        + ([] if args.solo_app else [("2/3 Limpieza y tablas", lambda: ejecutar_notebook(NOTEBOOK_02, "2/3 Limpieza y tablas"))]) \
        + [("3/3 Datos de la app", lambda: ejecutar_script(PREPARAR_APP, "3/3 Datos de la app"))]

    estado, paso_fallido = "OK", ""
    try:
        for nombre, accion in pasos:
            accion()
    except Exception as e:                  # se apunta en el registro y se informa
        estado, paso_fallido = "ERROR", f"{nombre}: {e}"
        print(f"\nERROR en el paso {nombre}: {e}")

    despues = ultimo_dia_con_precios()
    minutos = (time.time() - inicio) / 60
    apuntar({"ejecutado": f"{datetime.now():%Y-%m-%d %H:%M}", "modo": "solo app" if args.solo_app else
             ("sin descarga" if args.sin_descarga else "completo"), "ultimo_dia_antes": antes,
             "ultimo_dia_despues": despues, "minutos": round(minutos, 1), "estado": estado, "detalle": paso_fallido})

    print("\n" + "=" * 70)
    print(f"Actualización {'terminada' if estado == 'OK' else 'INTERRUMPIDA'} en {minutos:.1f} min")
    print(f"Precios: hasta el {antes} antes · hasta el {despues} ahora")
    print(f"Registro: {LOG.relative_to(BASE)}")
    if estado != "OK":
        print("Revisa el error de arriba; si es del servidor del Ministerio, vuelve a probar más tarde.")
        sys.exit(1)
    print("Abre la app con:  streamlit run app/Inicio.py")


if __name__ == "__main__":
    main()
