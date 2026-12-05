"""
TP N° 3 - Detección de carril

Procesa ruta_1.mp4 y ruta_2.mp4 (en la carpeta material/), detecta las dos líneas que delimitan el carril
por el que circula el auto y genera un video por cada uno con esas líneas en azul.

Pipeline por frame:
    1. Lectura del frame
    2. Escala de grises
    3. Suavizado gaussiano
    4. Detección de bordes (Canny)
    5. Dos regiones de interés (ROI): izquierda y derecha
    6. Transformada de Hough: la línea más votada de cada ROI
    7. Dibujo en azul y grabación

Salidas (todas dentro de la carpeta resultados/, que se crea si no existe):
    - ruta_1_carril.mp4 y ruta_2_carril.mp4
    - ruta_1_etapas.png y ruta_2_etapas.png: figura con todas las etapas
    - etapas/: una imagen por cada etapa del primer frame de cada video
En cada ejecución los archivos se sobrescriben porque se guardan siempre con el
mismo nombre.

Los comentarios marcados con [TP] explican herramientas que no salen de las
unidades de la materia sino del enunciado o de los scripts de ejemplo del TP3
(en material/ejemplos/).
Los marcados con [EXTRA] explican herramientas que no aparecen en ninguno de los dos.

Ejecutar desde la carpeta TP_3. La tecla 'q' interrumpe el video en curso
(en ese caso el video de salida queda incompleto).
"""
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Parámetros (verificados sobre los dos videos, que miden 960x540)
# ----------------------------------------------------------------------------
# ROI: vértices (x, y) en píxeles. La cámara está fija, por lo que el carril
# aparece siempre en la misma zona y sirven los mismos polígonos para ambos videos.
#   - El borde superior (y = 340) queda por debajo del horizonte: así se excluyen
#     cielo, árboles y autos lejanos, y el tramo de ruta que se analiza se puede
#     aproximar con una recta aunque más adelante haya una curva.
#   - Hay una ROI por línea: no hace falta separar después cuál es la izquierda
#     y cuál la derecha.
ROI_IZQ = np.array([[60, 539], [430, 340], [485, 340], [480, 539]], dtype=np.int32)
ROI_DER = np.array([[480, 539], [485, 340], [545, 340], [920, 539]], dtype=np.int32)
Y_BASE = 539
Y_TOPE = 340

# theta es el ángulo de la NORMAL a la recta (en radianes: grados * pi / 180).
# Limitarlo descarta rectas casi horizontales (sombras, juntas del asfalto) o
# casi verticales, y respeta la inclinación que por perspectiva tiene cada línea.
THETA_IZQ_MIN, THETA_IZQ_MAX = 20 * np.pi / 180, 70 * np.pi / 180      # "/"
THETA_DER_MIN, THETA_DER_MAX = 110 * np.pi / 180, 160 * np.pi / 180    # "\"

# Carpeta de los videos originales y carpetas de salida. Las rutas son relativas a la carpeta desde la que se ejecuta.
CARPETA_MATERIAL = "material"
CARPETA_RESULTADOS = "resultados"
CARPETA_ETAPAS = "resultados/etapas"

# [EXTRA] Creación de carpetas.
#   Qué hace:  crea las carpetas de salida. Es necesario porque cv2.imwrite,
#              cv2.VideoWriter y plt.savefig no las crean.
#   Cómo:      os.makedirs(ruta) crea la carpeta y también las intermedias, así
#              que con la ruta "resultados/etapas" se crean las dos. exist_ok=True
#              evita el error si ya existen (segunda ejecución en adelante); no
#              borra lo que tengan adentro.
os.makedirs(CARPETA_ETAPAS, exist_ok=True)


def detectar_linea(bordes_roi, theta_min, theta_max):
    """
    Devuelve (rho, theta) de la línea más votada con ángulo válido, o None.

    Se usa HoughLines porque devuelve la recta completa: los trazos de una línea
    discontinua suman votos a un mismo (rho, theta) y no hay que unir segmentos.
    """
    # Resolución de 1 píxel y 1 grado. El umbral de votos es bajo porque una línea
    # discontinua tiene pocos píxeles de borde.
    lines = cv2.HoughLines(bordes_roi, rho=1, theta=np.pi/180, threshold=20)
    if lines is None:
        return None

    # OpenCV entrega las líneas ordenadas por cantidad de votos, así que la
    # primera que cumple la condición de ángulo es la más votada.
    for i in range(0, len(lines)):
        rho = lines[i][0][0]
        theta = lines[i][0][1]
        if theta >= theta_min and theta <= theta_max:
            return rho, theta
    return None


def dibujar_linea(img, linea):
    """Dibuja en azul el tramo de la recta comprendido dentro de la ROI."""
    rho, theta = linea
    # De la ecuación  rho = x*cos(theta) + y*sin(theta)  se despeja x. No hay
    # división por cero porque el rango de theta excluye los 90 grados.
    x_base = int((rho - Y_BASE * np.sin(theta)) / np.cos(theta))
    x_tope = int((rho - Y_TOPE * np.sin(theta)) / np.cos(theta))
    cv2.line(img, (x_base, Y_BASE), (x_tope, Y_TOPE), (255, 0, 0), 6)   # Azul en BGR


def guardar_etapas(imagenes, archivos, nombre):
    """Guarda en la carpeta de etapas una imagen por cada paso del procesamiento."""
    base = nombre[:-4]    # Nombre del video sin la extensión ".mp4"
    guardadas = 0
    for i in range(0, len(imagenes)):
        ruta = f"{CARPETA_ETAPAS}/{base}_{i + 1}_{archivos[i]}.png"
        # imwrite reemplaza el archivo si ya existe y devuelve False si no pudo
        # escribirlo.
        if cv2.imwrite(ruta, imagenes[i]):
            guardadas += 1
        else:
            print(f"  ERROR: no se pudo guardar {ruta}")
    print(f"  Imágenes de etapas guardadas en {CARPETA_ETAPAS}/: {guardadas}")


def mostrar_etapas(imagenes, titulos, nombre):
    """Figura con las imágenes intermedias de un frame; se muestra y se guarda."""
    plt.figure(figsize=(16, 7))
    for i in range(0, len(imagenes)):
        plt.subplot(2, 4, i + 1)
        # vmin/vmax evitan que matplotlib reescale el contraste de los grises.
        # En las imágenes color (RGB) estos parámetros no tienen efecto.
        plt.imshow(imagenes[i], cmap="gray", vmin=0, vmax=255)
        plt.title(titulos[i])
        plt.xticks([]), plt.yticks([])
    plt.suptitle(f"{nombre} - etapas del procesamiento (primer frame)")

    # [EXTRA] Guardado de la figura.
    #   Qué hace:  escribe en un archivo la figura actual completa (todos los
    #              subplots y títulos), reemplazándolo si ya existe.
    #   Cómo:      plt.savefig(archivo, dpi=...). El formato sale de la extensión;
    #              con figsize=(16, 7) pulgadas y dpi=100 la imagen mide 1600x700.
    #              Se llama ANTES de plt.show, mientras la figura sigue abierta.
    ruta_figura = f"{CARPETA_RESULTADOS}/{nombre[:-4]}_etapas.png"
    plt.savefig(ruta_figura, dpi=100)
    print(f"  Figura de etapas guardada en: {ruta_figura}")

    plt.show(block=False)


def procesar_video(nombre, nombre_salida):
    """Procesa un video completo, graba la salida e informa los resultados."""
    print(f"\n===== {nombre} =====")

    # Paso 1 - Lectura del video.
    # cap es el objeto que entrega los frames del archivo, de a uno y en orden.
    cap = cv2.VideoCapture(f"{CARPETA_MATERIAL}/{nombre}")

    # [TP] Propiedades del video (ejemplo_leer_video.py).
    #   Qué hace:  cap.get(propiedad) devuelve un dato del video abierto.
    #   Cómo:      se le pasa una constante CAP_PROP_*: ancho del frame, alto del
    #              frame o cuadros por segundo. Devuelve un float, por eso int().
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"  Resolución: {width}x{height}  |  FPS: {fps}")

    # [TP] Escritura de video (ejemplo_grabar_video.py).
    #   Qué hace:  crea el archivo de salida, al que luego se le agregan frames.
    #   Cómo:      cv2.VideoWriter(archivo, codec, fps, (ancho, alto)).
    #              cv2.VideoWriter_fourcc(*'mp4v') indica el codec con 4 letras;
    #              el * las pasa por separado: 'm', 'p', '4', 'v'.
    #              El tamaño va como (ancho, alto), al revés que frame.shape.
    # La salida usa el mismo tamaño y fps que la entrada.
    out = cv2.VideoWriter(nombre_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    # [TP] ROI poligonal (enunciado, AYUDA #2).
    #   Qué hace:  cv2.fillPoly rellena un polígono dentro de una imagen.
    #   Cómo:      cv2.fillPoly(img, points, color). Se parte de una imagen negra
    #              (np.zeros) y points es una LISTA de polígonos, cada uno un array
    #              int32 de vértices (x, y). Se rellena con 255 (blanco): queda una
    #              máscara con 255 dentro de la ROI y 0 afuera. Modifica la imagen
    #              recibida, no devuelve una nueva que haya que guardar.
    # Las máscaras se crean una sola vez porque la cámara no se mueve.
    mascara_izq = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mascara_izq, [ROI_IZQ], 255)
    mascara_der = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mascara_der, [ROI_DER], 255)

    n_frames, n_izq, n_der = 0, 0, 0

    # [TP] cap.isOpened() devuelve True mientras el video esté abierto
    # (ejemplo_leer_video.py). cap.read() devuelve dos cosas: ret, que es False
    # cuando no quedan frames, y frame, la imagen en BGR.
    while (cap.isOpened()):
        ret, frame = cap.read()
        if ret == False:
            break

        # Paso 2 - Escala de grises: para buscar bordes alcanza con la intensidad;
        # tanto la línea blanca como la amarilla son más claras que el asfalto.
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Paso 3 - Suavizado: la derivada que calcula Canny amplifica el ruido.
        # Una ventana de 5x5 atenúa la textura del asfalto sin borrar la pintura.
        suave = cv2.GaussianBlur(gris, (5, 5), 0)

        # Paso 4 - Bordes: Canny entrega bordes finos y binarios, que es la entrada
        # que necesita Hough. Umbrales de histéresis en relación 1:3; la pintura
        # contrasta mucho con el asfalto, así que supera el umbral alto.
        bordes = cv2.Canny(suave, 50, 150)

        # Paso 5 - ROI: la máscara se aplica DESPUÉS de Canny; si se aplicara antes,
        # el contorno del polígono se detectaría como un borde.
        bordes_izq = cv2.bitwise_and(bordes, bordes, mask=mascara_izq)
        bordes_der = cv2.bitwise_and(bordes, bordes, mask=mascara_der)

        # Paso 6 - Hough: una línea por ROI.
        linea_izq = detectar_linea(bordes_izq, THETA_IZQ_MIN, THETA_IZQ_MAX)
        linea_der = detectar_linea(bordes_der, THETA_DER_MIN, THETA_DER_MAX)

        # Paso 7 - Dibujo sobre una copia, para conservar el frame original. Si en
        # un lado no hubo detección, no se dibuja (no se inventa una línea).
        resultado = frame.copy()
        if linea_izq is not None:
            dibujar_linea(resultado, linea_izq)
            n_izq += 1
        if linea_der is not None:
            dibujar_linea(resultado, linea_der)
            n_der += 1

        # Informo las etapas con el primer frame, como muestra representativa.
        if n_frames == 0:
            # cv2.imwrite espera color en orden BGR: se guardan frame y resultado
            # sin convertir. Para matplotlib, en cambio, se pasan a RGB.
            guardar_etapas(
                [frame, gris, suave, bordes, bordes_izq, bordes_der, resultado],
                ["original", "grises", "gaussiano", "canny",
                 "roi_izquierda", "roi_derecha", "resultado"],
                nombre)
            mostrar_etapas(
                [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), gris, suave, bordes,
                 bordes_izq, bordes_der, cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB)],
                ["Original", "Grises", "Gaussiano", "Canny",
                 "ROI izquierda", "ROI derecha", "Resultado"],
                nombre)
            if linea_izq is not None:
                print(f"  Primer frame, línea izquierda: rho = {linea_izq[0]:.0f}, theta = {linea_izq[1]:.2f} rad")
            if linea_der is not None:
                print(f"  Primer frame, línea derecha:   rho = {linea_der[0]:.0f}, theta = {linea_der[1]:.2f} rad")

        n_frames += 1
        # [TP] out.write(frame) agrega un frame al final del video de salida
        # (ejemplo_grabar_video.py). Debe tener el mismo (ancho, alto) con el que
        # se creó out; si no coincide, el frame no se graba y no se avisa.
        out.write(resultado)

        # [TP] Vista en vivo (ejemplo_leer_video.py): waitKey(25) espera 25 ms una
        # tecla; "& 0xFF" se queda con sus últimos 8 bits para compararla con
        # ord('q'), el código del carácter q.
        cv2.imshow('Frame', resultado)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # [TP] release() cierra los archivos. En out es imprescindible: sin esto el
    # video de salida puede quedar incompleto o no poder abrirse.
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"  Frames procesados:        {n_frames}")
    print(f"  Línea izquierda hallada:  {n_izq} frames")
    print(f"  Línea derecha hallada:    {n_der} frames")
    print(f"  Video guardado en:        {nombre_salida}")


procesar_video("ruta_1.mp4", f"{CARPETA_RESULTADOS}/ruta_1_carril.mp4")
procesar_video("ruta_2.mp4", f"{CARPETA_RESULTADOS}/ruta_2_carril.mp4")

# Las figuras de las etapas quedan abiertas hasta que se las cierre.
plt.show()
