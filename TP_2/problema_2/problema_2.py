# TP2 - Problema 2: detección de patentes
#   A) Busco 6 componentes con forma de caracter, alineadas en dos grupos de 3.
#      La patente es el rectángulo que las envuelve.
#   B) Recorto cada caracter por separado.
# Patentes "ABC 123": caracteres blancos sobre fondo negro, aspecto alto/ancho 1.5-3.0.

# Librerías
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# PARÁMETROS
BASE_DIR = Path(__file__).resolve().parent

CARPETA_IMAGENES = BASE_DIR / "patentes"

CARPETA_RESULTADOS = BASE_DIR / "resultados"
GUARDAR = True                        # True: guarda las figuras; False: las muestra en pantalla


# Primero los criterios del enunciado; si no aparece nada, unos más flojos.
CRITERIOS = [
    {"nombre": "estricto",
     "aspecto": (1.5, 3.0),        # alto/ancho de un caracter
     "relleno": (0.25, 0.90),      # cuánto de su caja ocupa
     "tol_alto": 0.25,             # diferencia de alto entre caracteres
     "tol_fila": 0.60,             # misma fila (x alto)
     "salto_fila": 0.35,           # salto vertical entre vecinos (x alto)
     "ratio_grupos": 1.3,          # hueco entre grupos vs hueco interno
     "ancho_max": 9},              # ancho máximo de la patente (x alto)
    {"nombre": "relajado",
     "aspecto": (1.2, 3.8),
     "relleno": (0.20, 0.95),
     "tol_alto": 0.40,
     "tol_fila": 0.80,
     "salto_fila": 0.50,
     "ratio_grupos": 1.1,
     "ancho_max": 11},
]

ALTO_MIN_REL = 0.015                  # alto de un caracter relativo a la imagen
ALTO_MAX_REL = 0.20
MARGEN_X = 0.45                       # margen alrededor de los caracteres (x alto)
MARGEN_Y = 0.35

# Según la iluminación cambia qué umbral sirve, así que pruebo varios (y uno adaptativo).
UMBRALES = list(range(70, 231, 10))

# Si los caracteres son muy chicos se rompen al binarizar: en ese caso se amplía la imagen.
ESCALAS = [1, 2, 3]


# FUNCIONES AUXILIARES


def finalizar_figura(nombre):
    """Guarda la figura actual en la carpeta de resultados, o la muestra."""

    if GUARDAR:
        CARPETA_RESULTADOS.mkdir(exist_ok=True)
        plt.savefig(CARPETA_RESULTADOS / nombre, dpi=150)
        plt.close()
    else:
        plt.show()


def componentes_candidatas(binaria, alto_img, crit):
    """Componentes con forma de caracter."""

    num, _, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    candidatas = []

    for i in range(1, num):
        x, y, w, h, area = stats[i]

        if w == 0:
            continue

        aspecto = h / w
        alto_ok = ALTO_MIN_REL * alto_img <= h <= ALTO_MAX_REL * alto_img
        aspecto_ok = crit["aspecto"][0] <= aspecto <= crit["aspecto"][1]

        # Descarta bordes y líneas finas
        relleno_ok = crit["relleno"][0] <= area / (w * h) <= crit["relleno"][1]

        if alto_ok and aspecto_ok and relleno_ok:
            candidatas.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

    return candidatas


def mejor_secuencia(candidatas, crit, es_valida=None):
    """Busca 6 caracteres alineados en dos grupos de 3. Devuelve (componentes, puntaje) o (None, inf)."""

    mejor, mejor_puntaje = None, np.inf

    for base in candidatas:
        alto = base["h"]
        cy_base = base["y"] + base["h"] / 2

        # Vecinos de alto parecido y en la misma fila
        fila = [c for c in candidatas
                if abs(c["h"] - alto) <= crit["tol_alto"] * alto
                and abs((c["y"] + c["h"] / 2) - cy_base) <= crit["tol_fila"] * alto]

        fila.sort(key=lambda c: c["x"])

        # Pruebo cada ventana de 6
        for k in range(len(fila) - 5):
            ventana = fila[k:k + 6]

            # Huecos entre vecinos
            huecos = [ventana[i + 1]["x"] - (ventana[i]["x"] + ventana[i]["w"]) for i in range(5)]

            if min(huecos) < 0:
                continue

            centros_y = [c["y"] + c["h"] / 2 for c in ventana]

            if max(abs(centros_y[i + 1] - centros_y[i]) for i in range(5)) > crit["salto_fila"] * alto:
                continue

            alto_medio = np.mean([c["h"] for c in ventana])

            # Dos grupos de 3: el hueco del medio tiene que ser claramente mayor
            dentro = [huecos[0], huecos[1], huecos[3], huecos[4]]
            entre = huecos[2]

            if entre <= crit["ratio_grupos"] * max(dentro):
                continue

            ancho_total = ventana[-1]["x"] + ventana[-1]["w"] - ventana[0]["x"]

            if ancho_total > crit["ancho_max"] * alto_medio:
                continue

            # Evita falsos positivos (adoquines, rejillas)
            if es_valida is not None and not es_valida(ventana):
                continue

            # Menor puntaje = secuencia más regular
            puntaje = (np.std([c["h"] for c in ventana]) / alto_medio
                       + np.std(dentro) / alto_medio)

            if puntaje < mejor_puntaje:
                mejor, mejor_puntaje = ventana, puntaje

    return mejor, mejor_puntaje


CONTRASTE_MIN = 70   # caracteres claros vs fondo oscuro


def contraste_patente(gris, binaria, ventana):
    """Brillo de los caracteres menos brillo del fondo que los rodea (alto en una patente real)."""

    x0 = min(c["x"] for c in ventana)
    x1 = max(c["x"] + c["w"] for c in ventana)
    y0 = min(c["y"] for c in ventana)
    y1 = max(c["y"] + c["h"] for c in ventana)

    zona_gris = gris[y0:y1, x0:x1]
    zona_bin = binaria[y0:y1, x0:x1] > 0

    es_caracter = np.zeros_like(zona_bin)

    for c in ventana:
        es_caracter[c["y"] - y0:c["y"] - y0 + c["h"], c["x"] - x0:c["x"] - x0 + c["w"]] = True

    caracter = es_caracter & zona_bin

    # Fondo: la zona sin los caracteres ni su borde
    cerca = cv2.dilate(zona_bin.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    fondo = ~cerca

    if caracter.sum() == 0 or fondo.sum() == 0:
        return 0.0

    return float(zona_gris[caracter].mean() - zona_gris[fondo].mean())


def generar_binarias(gris):
    """Binarizaciones a probar. Cada una va también con una erosión leve, que separa caracteres pegados."""

    suave = cv2.GaussianBlur(gris, (3, 3), 0)

    # CLAHE para fotos con poco contraste o sombras
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    realzada = clahe.apply(suave)

    binarias = []

    for origen in (suave, realzada):
        for umbral in UMBRALES:
            binarias.append((f"umbral {umbral}", (origen > umbral).astype(np.uint8) * 255))

        for bloque in (15, 25, 41):
            adaptativa = cv2.adaptiveThreshold(origen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, bloque, -10)
            binarias.append((f"adaptativo {bloque}", adaptativa))

    elemento = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    con_erosion = [(nombre + " + erosión", cv2.erode(b, elemento)) for nombre, b in binarias]

    return binarias + con_erosion


def detectar_caracteres(gris):
    """Devuelve (caracteres, binaria, criterio) o (None, None, None)."""

    alto_img = gris.shape[0]
    binarias = generar_binarias(gris)

    for crit in CRITERIOS:
        mejor, mejor_puntaje, mejor_binaria = None, np.inf, None

        for nombre, binaria in binarias:
            candidatas = componentes_candidatas(binaria, alto_img, crit)
            secuencia, puntaje = mejor_secuencia(
                candidatas, crit,
                es_valida=lambda v, b=binaria: contraste_patente(gris, b, v) >= CONTRASTE_MIN)

            if secuencia is not None and puntaje < mejor_puntaje:
                mejor, mejor_puntaje, mejor_binaria = secuencia, puntaje, binaria

        if mejor is not None:
            return mejor, mejor_binaria, crit["nombre"]

    return None, None, None


def procesar_imagen(ruta, mostrar=True):
    """Puntos A y B sobre una imagen. Devuelve (patente, caracteres)."""

    color = cv2.imread(str(ruta), cv2.IMREAD_COLOR)

    if color is None:
        print(f"  No se pudo leer {ruta.name}")
        return None, []

    gris = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    # A) DETECCIÓN DE LA PATENTE
    caracteres = None
    elegido = None

    for escala in ESCALAS:
        if escala == 1:
            color_e, gris_e = color, gris
        else:
            color_e = cv2.resize(color, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
            gris_e = cv2.cvtColor(color_e, cv2.COLOR_BGR2GRAY)

        encontrados, binaria_e, criterio_e = detectar_caracteres(gris_e)

        # Un resultado relajado queda como respaldo: se sigue buscando uno estricto
        if encontrados is not None and (elegido is None or criterio_e == "estricto"):
            elegido = (escala, color_e, gris_e, encontrados, binaria_e, criterio_e)

            if criterio_e == "estricto":
                break

    if elegido is not None:
        # Sigo con la imagen en la escala donde se detectó
        escala, color, gris, caracteres, binaria, criterio = elegido

        if escala > 1:
            print(f"  (se amplió la imagen x{escala} para segmentar mejor los caracteres)")

    if caracteres is None:
        print("  No se encontró una secuencia de 2 grupos de 3 caracteres.")

        # Si no se encontró, muestro lo que parece caracter para ver qué falla
        mejor_n, mejores, nombre_mejor = 0, [], ""

        for nombre, bin_i in generar_binarias(gris):
            cands = componentes_candidatas(bin_i, gris.shape[0], CRITERIOS[-1])

            if len(cands) > mejor_n:
                mejor_n, mejores, nombre_mejor = len(cands), cands, nombre

        print(f"  Diagnóstico: máximo de {mejor_n} objetos con forma de caracter ({nombre_mejor}).")

        if mostrar:
            diag = color.copy()

            for c in mejores:
                cv2.rectangle(diag, (c["x"], c["y"]), (c["x"] + c["w"], c["y"] + c["h"]), (0, 0, 255), 1)

            plt.figure(figsize=(8, 5))
            plt.imshow(cv2.cvtColor(diag, cv2.COLOR_BGR2RGB))
            plt.title(f"{ruta.name}: patente NO detectada (rojo = objetos con forma de caracter)")
            plt.axis("off")
            finalizar_figura(f"{ruta.stem}_no_detectada.png")

        return None, []

    x0 = min(c["x"] for c in caracteres)
    x1 = max(c["x"] + c["w"] for c in caracteres)
    y0 = min(c["y"] for c in caracteres)
    y1 = max(c["y"] + c["h"] for c in caracteres)
    alto = np.mean([c["h"] for c in caracteres])

    # Margen alrededor de los caracteres
    px0 = max(int(x0 - MARGEN_X * alto), 0)
    px1 = min(int(x1 + MARGEN_X * alto), gris.shape[1])
    py0 = max(int(y0 - MARGEN_Y * alto), 0)
    py1 = min(int(y1 + MARGEN_Y * alto), gris.shape[0])

    patente = color[py0:py1, px0:px1]
    print(f"  Patente detectada (criterio {criterio}) en x=[{px0}, {px1}], y=[{py0}, {py1}]")

    img_deteccion = color.copy()
    cv2.rectangle(img_deteccion, (px0, py0), (px1, py1), (0, 255, 0), 2)

    # B) SEGMENTACIÓN DE CARACTERES
    # Otsu sobre el recorte y después cada caracter por su caja
    gris_patente = gris[py0:py1, px0:px1]
    _, binaria_patente = cv2.threshold(gris_patente, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    recortes = []
    img_caracteres = patente.copy()

    for c in caracteres:
        cx0, cy0 = c["x"] - px0, c["y"] - py0
        recortes.append(binaria_patente[cy0:cy0 + c["h"], cx0:cx0 + c["w"]])
        cv2.rectangle(img_caracteres, (cx0, cy0), (cx0 + c["w"], cy0 + c["h"]), (0, 0, 255), 1)

    print(f"  Caracteres segmentados: {len(recortes)}")

    if mostrar:
        plt.figure(figsize=(14, 8))
        plt.suptitle(ruta.name)

        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
        plt.title("Imagen original")
        plt.axis("off")

        plt.subplot(2, 3, 2)
        plt.imshow(binaria, cmap="gray")
        plt.title("Binarización (mejor umbral)")
        plt.axis("off")

        plt.subplot(2, 3, 3)
        plt.imshow(cv2.cvtColor(img_deteccion, cv2.COLOR_BGR2RGB))
        plt.title("A) Patente detectada")
        plt.axis("off")

        plt.subplot(2, 3, 4)
        plt.imshow(cv2.cvtColor(patente, cv2.COLOR_BGR2RGB))
        plt.title("A) Patente segmentada")
        plt.axis("off")

        plt.subplot(2, 3, 5)
        plt.imshow(cv2.cvtColor(img_caracteres, cv2.COLOR_BGR2RGB))
        plt.title("B) Caracteres detectados")
        plt.axis("off")

        plt.subplot(2, 3, 6)
        plt.imshow(binaria_patente, cmap="gray")
        plt.title("B) Patente binarizada")
        plt.axis("off")

        plt.tight_layout()
        finalizar_figura(f"{ruta.stem}_etapas.png")

        plt.figure(figsize=(8, 2.5))

        for n, recorte in enumerate(recortes):
            plt.subplot(1, 6, n + 1)
            plt.imshow(np.pad(recorte, 3), cmap="gray", vmin=0, vmax=255)
            plt.title(f"Car. {n + 1}")
            plt.axis("off")

        plt.tight_layout()
        finalizar_figura(f"{ruta.stem}_caracteres.png")

    return patente, recortes


# PROGRAMA PRINCIPAL

if __name__ == "__main__":

    carpeta = CARPETA_IMAGENES if CARPETA_IMAGENES.exists() else BASE_DIR
    detectadas = 0
    # Borro las figuras de la corrida anterior para que no queden resultados viejos
    if GUARDAR:
        for anterior in CARPETA_RESULTADOS.glob("img*.png"):
            anterior.unlink()

    for n in range(1, 13):
        ruta = carpeta / f"img{n:02d}.png"

        print("=" * 50)
        print(f"IMAGEN {n:02d} ({ruta.name})")
        print("=" * 50)

        patente, recortes = procesar_imagen(ruta)

        if patente is not None:
            detectadas += 1

        print()

    print(f"Patentes detectadas: {detectadas} de 12")
    
    if GUARDAR:
        print(f"Figuras guardadas en: {CARPETA_RESULTADOS}")