# TP2 - Problema 1: monedas y dados
#   A) Segmentación con Canny + Hough
#   B) Monedas vs dados y clasificación de monedas por color y tamaño
#   C) Valor de la cara superior de cada dado

# Librerías
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# PARÁMETROS

BASE_DIR = Path(__file__).resolve().parent
CARPETA_RESULTADOS = BASE_DIR / "resultados"
GUARDAR = True           # True: guarda las figuras; False: las muestra en pantalla

ESCALA = 0.65            # reducción de la imagen
AREA_MIN = 500           # área mínima de un objeto (px)
CIRC_MIN_MONEDA = 0.80   # área / círculo envolvente (círculo ~1, cuadrado ~0.64)
GAP_TAMANIO = 0.08       # salto de radio para separar tipos de moneda
# Hough (px)
HOUGH_R_MIN = 70
HOUGH_R_MAX = 150
HOUGH_MIN_DIST = 150     # distancia mínima entre centros
HOUGH_PARAM2 = 50        # más alto = menos círculos falsos
COBERTURA_MIN = 0.70     # área mínima (vs el círculo) para dar por buena la moneda de Canny

ALARGAMIENTO_MAX = 2.0   # lado mayor / lado menor máximo de un punto de dado


# FUNCIONES AUXILIARES

def finalizar_figura(nombre):
    """Guarda la figura actual en la carpeta de resultados, o la muestra."""

    if GUARDAR:
        CARPETA_RESULTADOS.mkdir(exist_ok=True)
        plt.savefig(CARPETA_RESULTADOS / nombre, dpi=150)
        plt.close()
    else:
        plt.show()


def mostrar(imagen, titulo, nombre, es_color=False):
    """Muestra o guarda una imagen en su propia figura."""
    plt.figure(figsize=(10, 6))
    if es_color:
        plt.imshow(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(imagen, cmap="gray")
    plt.title(titulo)
    plt.axis("off")
    plt.tight_layout()
    finalizar_figura(nombre)


def mascara_de(forma, hull):
    """Máscara con la envolvente convexa rellena."""
    mascara = np.zeros(forma, dtype=np.uint8)
    cv2.drawContours(mascara, [hull], -1, 255, -1)
    return mascara


def agrupar_por_tamanio(radios, gap=GAP_TAMANIO):
    """Ordena los radios y corta donde hay un salto grande. Devuelve el tipo de cada uno (0 = el más chico)."""
    orden = np.argsort(radios)
    tipos = np.zeros(len(radios), dtype=int)
    tipo_actual = 0

    for k in range(1, len(orden)):
        anterior = radios[orden[k - 1]]
        actual = radios[orden[k]]

        if (actual - anterior) / anterior > gap:
            tipo_actual += 1

        tipos[orden[k]] = tipo_actual

    return tipos


# LECTURA DE LA IMAGEN

# Borro las figuras de la corrida anterior para que no queden resultados viejos
if GUARDAR:
    for anterior in CARPETA_RESULTADOS.glob("0*.png"):
        anterior.unlink()

# A color, para después distinguir doradas de plateadas.
img_color = cv2.imread(str(BASE_DIR / "monedas.jpg"), cv2.IMREAD_COLOR)

if img_color is None:
    raise FileNotFoundError("No se encontró monedas.jpg junto a este script.")

img_color = cv2.resize(img_color, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
img = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

mostrar(img, "Imagen original (grises, reducida)", "01_original.png")

# El fondo no es uniforme, así que en vez de umbralizar se trabaja con bordes.


# ITEM A) SEGMENTACIÓN

# Suavizado para que Canny no agarre la textura del fondo
img_suave = cv2.GaussianBlur(img, (5, 5), 1)
mostrar(img_suave, "Suavizado gaussiano 5x5", "02_suavizado.png")

# Canny
img_canny = cv2.Canny(img_suave, 45, 100)
mostrar(img_canny, "Bordes con Canny (umbrales 45 y 100)", "03_canny.png")

# Cierre para unir bordes cortados
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
img_cierre = cv2.morphologyEx(img_canny, cv2.MORPH_CLOSE, kernel)

# Solo contornos externos (ignora los puntos de los dados y los relieves)
contornos, _ = cv2.findContours(img_cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("Cantidad total de contornos detectados:", len(contornos))

# Descarto lo chico y me quedo con la envolvente convexa de cada objeto
objetos = []

for cnt in contornos:
    if cv2.contourArea(cnt) > AREA_MIN:
        objetos.append(cv2.convexHull(cnt))

print("Objetos detectados con Canny:", len(objetos))

# Hough
# Canny a veces rompe las monedas oscuras y los pedazos terminan contando como dados.
# Si un círculo de Hough no tiene una moneda completa adentro, cambio los pedazos por el círculo.
img_mediana = cv2.medianBlur(img, 7)
circulos = cv2.HoughCircles(img_mediana, cv2.HOUGH_GRADIENT, dp=1.2, minDist=HOUGH_MIN_DIST,
                            param1=100, param2=HOUGH_PARAM2,
                            minRadius=HOUGH_R_MIN, maxRadius=HOUGH_R_MAX)
circulos = [] if circulos is None else np.round(circulos[0]).astype(int)
print("Círculos detectados con Hough:", len(circulos))

reemplazos = 0
nuevos_objetos = []
usados = set()

for cx, cy, r in circulos:
    area_circulo = np.pi * r ** 2

    # Objetos cuyo centro cae dentro del círculo
    adentro = []
    for k, hull in enumerate(objetos):
        m = cv2.moments(hull)
        if k not in usados and m["m00"] > 0 and \
                np.hypot(m["m10"] / m["m00"] - cx, m["m01"] / m["m00"] - cy) < r:
            adentro.append(k)

    usados.update(adentro)

    # Sin límite superior: en las bimetálicas Hough a veces encuentra el círculo de adentro
    completo = None
    for k in adentro:
        area = cv2.contourArea(objetos[k])
        (_, _), r_min = cv2.minEnclosingCircle(objetos[k])
        redondo = area / (np.pi * r_min ** 2) >= CIRC_MIN_MONEDA
        if redondo and area >= COBERTURA_MIN * area_circulo:
            completo = objetos[k]

    if completo is not None:
        nuevos_objetos.append(completo)
    else:
        circulo = cv2.ellipse2Poly((int(cx), int(cy)), (int(r), int(r)), 0, 0, 360, 5)
        nuevos_objetos.append(circulo.reshape(-1, 1, 2).astype(np.int32))
        reemplazos += 1

# Lo que no cae en ningún círculo son los dados (salvo restos chicos)
area_min_objeto = 0.25 * np.pi * HOUGH_R_MIN ** 2

for k, hull in enumerate(objetos):
    if k not in usados and cv2.contourArea(hull) >= area_min_objeto:
        nuevos_objetos.append(hull)

objetos = nuevos_objetos

print("Monedas completadas con Hough:", reemplazos)
print("Objetos detectados (monedas + dados):", len(objetos))

# Máscara final
mascara_objetos = np.zeros_like(img)
cv2.drawContours(mascara_objetos, objetos, -1, 255, -1)

img_contornos = img_color.copy()
cv2.drawContours(img_contornos, objetos, -1, (255, 0, 0), 2)

# Círculos de Hough en amarillo
for cx, cy, r in circulos:
    cv2.circle(img_contornos, (int(cx), int(cy)), int(r), (0, 255, 255), 1)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img_cierre, cmap="gray")
plt.title("Bordes + cierre morfológico")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(img_contornos, cv2.COLOR_BGR2RGB))
plt.title("Objetos detectados (azul) y círculos de Hough (amarillo)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(mascara_objetos, cmap="gray")
plt.title("Máscara")
plt.axis("off")

plt.tight_layout()
finalizar_figura("04_segmentacion.png")


# ITEM B) MONEDAS vs DADOS Y CLASIFICACIÓN DE MONEDAS

monedas = []
dados = []

for hull in objetos:
    area = cv2.contourArea(hull)
    (_, _), radio_min = cv2.minEnclosingCircle(hull)

    # Cuánto del círculo envolvente ocupa: círculo ~1, cuadrado ~0.64 aunque esté girado
    llenado = area / (np.pi * radio_min ** 2)

    if llenado >= CIRC_MIN_MONEDA:
        monedas.append(hull)
    else:
        dados.append(hull)

print("\nMonedas detectadas:", len(monedas))
print("Dados detectados:", len(dados))

img_clasificada = img_color.copy()
cv2.drawContours(img_clasificada, monedas, -1, (0, 255, 0), 3)
cv2.drawContours(img_clasificada, dados, -1, (0, 0, 255), 3)
mostrar(img_clasificada, "Monedas (verde) - Dados (rojo)", "05_monedas_y_dados.png", es_color=True)


# Clasificación de las monedas por color y por tamaño

# Canal b* de Lab: alto en las doradas, bajo en las plateadas (en OpenCV está corrido 128)
img_lab = cv2.cvtColor(img_color, cv2.COLOR_BGR2LAB)
canal_b = img_lab[:, :, 2].astype(np.float32)
mostrar(canal_b, "Canal b* de Lab (más claro = más amarillo)", "06_canal_b.png")

filas, columnas = np.ogrid[:img.shape[0], :img.shape[1]]

radios = []        # radio equivalente (sale del área)
b_centro = []
b_anillo = []

for hull in monedas:
    area = cv2.contourArea(hull)
    radios.append(np.sqrt(area / np.pi))

    (cx, cy), r = cv2.minEnclosingCircle(hull)
    distancia = np.sqrt((columnas - cx) ** 2 + (filas - cy) ** 2)

    # Centro y anillo por separado, para reconocer las bimetálicas
    centro = distancia < 0.45 * r
    anillo = (distancia > 0.70 * r) & (distancia < 0.92 * r)

    b_centro.append(canal_b[centro].mean())
    b_anillo.append(canal_b[anillo].mean())

radios = np.array(radios)
b_centro = np.array(b_centro)
b_anillo = np.array(b_anillo)

# Umbral de color con Otsu sobre el b* del anillo
valores = np.clip(b_anillo, 0, 255).astype(np.uint8).reshape(-1, 1)
corte_otsu, _ = cv2.threshold(valores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Uso el punto medio entre las dos clases para no quedar justo en el borde
grupo_gris = b_anillo[b_anillo <= corte_otsu]
grupo_amarillo = b_anillo[b_anillo > corte_otsu]
umbral_b = (grupo_gris.mean() + grupo_amarillo.mean()) / 2

print(f"\nUmbral de color (b*) elegido automáticamente: {umbral_b:.1f}")

# Bimetálica = centro y anillo de distinto color
categorias = []

for bc, ba in zip(b_centro, b_anillo):
    anillo_dorado = ba > umbral_b
    centro_dorado = bc > umbral_b

    if anillo_dorado and centro_dorado:
        categorias.append("dorada")
    elif (not anillo_dorado) and (not centro_dorado):
        categorias.append("plateada")
    else:
        categorias.append("bimetalica")

categorias = np.array(categorias)

# Dentro de cada color, separo por tamaño
tipos = np.zeros(len(monedas), dtype=int)

for cat in np.unique(categorias):
    indices = np.where(categorias == cat)[0]
    tipos[indices] = agrupar_por_tamanio(radios[indices])

# Etiqueta tipo "dorada-1" (la más chica de las doradas)
etiquetas = [f"{categorias[i]}-{tipos[i] + 1}" for i in range(len(monedas))]

# Valor real de cada tipo
VALORES = {"plateada-1": "10 centavos", "dorada-1": "50 centavos", "bimetalica-1": "1 peso"}
etiquetas = [VALORES.get(et, et) for et in etiquetas]

print("\nClasificación de las monedas (tipo: cantidad, radio medio en px):")
resumen = {}

for i, et in enumerate(etiquetas):
    resumen.setdefault(et, []).append(radios[i])

for et in sorted(resumen):
    print(f"  {et}: {len(resumen[et])} moneda(s), radio medio {np.mean(resumen[et]):.1f} px")

print("Total de monedas:", len(monedas))

# Monedas rotuladas
colores_cat = {"dorada": (0, 215, 255), "plateada": (200, 200, 200), "bimetalica": (255, 0, 255)}
img_monedas = img_color.copy()

for hull, et, cat in zip(monedas, etiquetas, categorias):
    cv2.drawContours(img_monedas, [hull], -1, colores_cat[cat], 3)

    x, y, w, h = cv2.boundingRect(hull)
    cv2.putText(img_monedas, et, (x - 10, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img_monedas, et, (x - 10, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)

mostrar(img_monedas, "Tipos de monedas", "07_tipos_de_monedas.png", es_color=True)


# ITEM C) LECTURA DE LOS DADOS

def cara_superior(img_gris, mascara):
    """Máscara de la cara superior del dado.

    Las caras laterales se ven un poco más oscuras, así que con un segundo Otsu sobre los
    píxeles claros me quedo con la región más grande (y su envolvente, para no perder puntos del borde).
    """

    valores = img_gris[mascara > 0].reshape(-1, 1)
    umbral_1, _ = cv2.threshold(valores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    claros = valores[valores > umbral_1].reshape(-1, 1)
    umbral_2, _ = cv2.threshold(claros, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    muy_claro = ((img_gris > umbral_2) & (mascara > 0)).astype(np.uint8) * 255
    elipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    muy_claro = cv2.morphologyEx(muy_claro, cv2.MORPH_OPEN, elipse)

    contornos_cara, _ = cv2.findContours(muy_claro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cara = np.zeros_like(mascara)

    if contornos_cara:
        mayor = max(contornos_cara, key=cv2.contourArea)
        cv2.drawContours(cara, [cv2.convexHull(mayor)], -1, 255, -1)

    return cara


def contar_puntos(img_gris, hull):
    """Cuenta los puntos de la cara superior. Devuelve (cantidad, puntos válidos, cara, binarización)."""

    mascara = mascara_de(img_gris.shape, hull)
    area_dado = cv2.contourArea(hull)

    # Erosiono para sacar el borde del dado y la sombra
    lado = int(np.sqrt(area_dado))
    k = max(3, int(0.06 * lado) | 1)   # tamaño impar
    mascara_interior = cv2.erode(mascara, np.ones((k, k), np.uint8))

    # Cara superior, para no contar puntos de los costados
    cara = cara_superior(img_gris, mascara_interior)

    valores_dado = img_gris[mascara_interior > 0].reshape(-1, 1)

    # Otsu solo con los píxeles del dado
    umbral, _ = cv2.threshold(valores_dado, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    puntos = ((img_gris < umbral) & (mascara_interior > 0)).astype(np.uint8) * 255

    puntos = cv2.morphologyEx(puntos, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num, etiquetas_cc, stats, centroides = cv2.connectedComponentsWithStats(puntos, connectivity=8)

    cantidad = 0
    puntos_validos = np.zeros_like(puntos)

    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centroides[i]

        tamanio_ok = 0.005 * area_dado < area < 0.10 * area_dado

        # Los puntos de los costados se ven alargados (minAreaRect sirve aunque el dado esté girado)
        pts = np.column_stack(np.where(etiquetas_cc == i))[:, ::-1].astype(np.float32)
        (_, _), (w_r, h_r), _ = cv2.minAreaRect(pts)
        alargamiento = max(w_r, h_r) / max(min(w_r, h_r), 1)
        forma_ok = alargamiento <= ALARGAMIENTO_MAX

        en_cara = cara[int(round(cy)), int(round(cx))] > 0

        if tamanio_ok and forma_ok and en_cara:
            cantidad += 1
            puntos_validos[etiquetas_cc == i] = 255

    return cantidad, puntos_validos, cara, puntos


img_dados = img_color.copy()
valores_dados = []

plt.figure(figsize=(4 * max(len(dados), 1), 11))

for n, hull in enumerate(dados):
    valor, puntos_validos, cara, binarizacion = contar_puntos(img, hull)
    valores_dados.append(valor)

    print(f"Dado {n + 1}: cara superior = {valor}")

    cv2.drawContours(img_dados, [hull], -1, (0, 0, 255), 3)
    x, y, w, h = cv2.boundingRect(hull)
    cv2.putText(img_dados, str(valor), (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img_dados, str(valor), (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 255), 2, cv2.LINE_AA)

    plt.subplot(3, len(dados), n + 1)
    plt.imshow(cara[y:y + h, x:x + w], cmap="gray")
    plt.title(f"Dado {n + 1}: cara superior")
    plt.axis("off")

    plt.subplot(3, len(dados), len(dados) + n + 1)
    plt.imshow(binarizacion[y:y + h, x:x + w], cmap="gray")
    plt.title(f"Dado {n + 1}: antes de filtrar")
    plt.axis("off")

    plt.subplot(3, len(dados), 2 * len(dados) + n + 1)
    plt.imshow(puntos_validos[y:y + h, x:x + w], cmap="gray")
    plt.title(f"Dado {n + 1}: {valor} puntos")
    plt.axis("off")

plt.tight_layout()
finalizar_figura("08_caras_y_puntos.png")

print("\nCantidad de dados:", len(dados))
print("Valores de las caras superiores:", valores_dados)

mostrar(img_dados, "Dados con el valor de su cara superior", "09_valor_de_dados.png", es_color=True)

if GUARDAR:
    print(f"Figuras guardadas en: {CARPETA_RESULTADOS}")
