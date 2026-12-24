from pathlib import Path
import nbformat

CARPETA = Path(__file__).resolve().parent   # carpeta donde está este script (la del TFM)

def aligerar(origen, destino=None):
    """Copia del notebook sin imágenes ni tablas en HTML, para subirla al proyecto."""
    origen = CARPETA / origen
    destino = Path(destino) if destino else origen.with_name(origen.stem + "_ligero.ipynb")
    nb = nbformat.read(origen, as_version=4)
    for celda in nb.cells:
        celda.metadata = {}
        if celda.cell_type != "code":
            continue
        salidas = []
        for o in celda.get("outputs", []):
            if o.output_type == "stream":
                salidas.append(o)
            elif o.output_type in ("execute_result", "display_data"):
                datos = o.get("data", {})
                if "image/png" in datos:
                    salidas.append(nbformat.v4.new_output("stream", name="stdout", text="[figura]\n"))
                elif "text/plain" in datos and "FloatProgress" not in datos["text/plain"]:
                    o.data, o.metadata = {"text/plain": datos["text/plain"]}, {}
                    salidas.append(o)
            elif o.output_type == "error":
                salidas.append(o)
        celda.outputs = salidas
    nbformat.write(nb, destino)
    print(f"Creado {destino.name}: {origen.stat().st_size / 1e3:,.0f} KB -> {destino.stat().st_size / 1e3:,.0f} KB")



aligerar("06_modelo_predictivo_v6_gasolina.ipynb")   # cambia el nombre por el de tu fichero del 06

