# Procesamiento de Imágenes I - IA 4.4
Trabajos prácticos del año 2026, 2° semestre.

| Trabajo | Carpeta | Consigna |
|---|---|---|
| TP N° 1 | [TP_1/](TP_1/) | [TUIA_PDI_TP1_2026_C2.pdf](TP_1/TUIA_PDI_TP1_2026_C2.pdf) |
| TP N° 2 | [TP_2/](TP_2/) | [TUIA_PDI_TP2_2026_C2.pdf](TP_2/TUIA_PDI_TP2_2026_C2.pdf) |
| TP N° 3 | [TP_3/](TP_3/) | [TUIA_PDI_TP3_2026_C2.pdf](TP_3/TUIA_PDI_TP3_2026_C2.pdf) |

## Alumnos

* Agustín Torres
* Facundo Ángel Magliaro
* Aldana Desiré Sánchez
* Sebastián Muñoz

## Instalación

Creá el entorno virtual en la raíz del repositorio (en Windows, si `python3` no existe,
usá `python`):

```bash
python3 -m venv .venv
```

Activá el entorno virtual:

* En Linux/macOS:

```bash
source .venv/bin/activate
```

* En Windows (Git Bash):

```bash
source .venv/Scripts/activate
```

* En Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Instalá las dependencias de [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

Los comandos de ejecución de cada trabajo práctico parten de la raíz del repositorio.

## Trabajo Práctico N° 1

### Ejecución

```bash
cd TP_1
python main.py
```

`main.py` corre ambos problemas de forma secuencial (primero el problema 1, después el
problema 2) y guarda todas las salidas en disco. No abre ninguna ventana emergente.

### Estructura

```
TP_1/
├── datos/                       # imágenes de entrada (provistas por la cátedra)
│   ├── Imagen_con_detalles_escondidos.tif
│   └── planillas/
│       ├── grade_sheet_1.png … grade_sheet_4.png
│       └── grade_sheet_empty.png
├── imagenes_problema1/          # salidas del problema 1 (se regeneran en cada corrida)
├── imagenes_problema2/          # salidas del problema 2 (se regeneran en cada corrida)
├── csv/                         # resultados de validación del problema 2 (se regeneran en cada corrida)
├── problema1.py
├── problema2.py
├── main.py                      # orquesta la ejecución de ambos problemas
└── Informe.pdf
```

Las carpetas `imagenes_problema1/`, `imagenes_problema2/` y `csv/` se crean solas al
correr `main.py` si no existen. Los archivos que generan tienen siempre el mismo
nombre, así que cada corrida sobrescribe los resultados de la anterior.

### Problema 1 — Ecualización local de histograma

[problema1.py](TP_1/problema1.py) implementa `ecualizacion_local_hist(img, M, N=None)`, que
recorre la imagen con una ventana deslizante de `M x N` píxeles y, para cada píxel
central, calcula el histograma de su ventana y usa la CDF de ese histograma para
remapear su nivel de gris. Se usa para revelar detalles ocultos por bajo contraste en
`datos/Imagen_con_detalles_escondidos.tif` que una ecualización global no distingue.

`resolver_problema1(carpeta_salida)` genera y guarda:

- `resultado_ventana_<M>.png`: el resultado de la ecualización local para cada tamaño
  de ventana evaluado (3, 7, 15, 31, 61 y 121 por defecto).
- `b_original_vs_ventana_7.png`: comparación lado a lado entre la imagen original y el
  resultado con la ventana elegida (7x7).
- `c_comparacion_ventanas.png`: grilla con el resultado de los seis tamaños de ventana,
  para analizar cómo influye el tamaño de ventana sobre el resultado.

### Problema 2 — Validación de planillas de calificaciones

[problema2.py](TP_1/problema2.py) procesa planillas de calificaciones escaneadas
(`datos/planillas/grade_sheet_<id>.png`), detecta su grilla a partir de las líneas
horizontales y verticales, y valida el contenido de cada celda contando sus componentes
conectadas (caracteres) y palabras.

- `validar_planilla(img)`: devuelve, por cada fila de la planilla, el resultado
  (`"OK"` / `"MAL"`) de los campos Legajo, Nombre y Apellido, Parcial 1, Parcial 2,
  Parcial 3 y Condición Final, junto con las coordenadas de cada celda.
- `mostrar_resultados(registros)`: imprime por consola el detalle de cada registro.
- `exportar_csv(registros, ruta)`: guarda los resultados en un CSV (un registro por
  fila, con ID y el estado de cada campo).
- `generar_imagen_no_aprobados(img, registros)`: a partir de los registros cargados
  correctamente, arma una única imagen con el nombre de los alumnos no aprobados,
  agrupados en dos bloques — **Recuperan (R)** en naranja y **Libres (L)** en rojo —,
  distinguiendo la letra de la Condición Final por su cantidad de huecos (número de
  componentes conectadas en su negativo) y la forma de su trazo izquierdo.

`main.py` corre este proceso de forma cíclica sobre las cuatro planillas
(`grade_sheet_1.png` a `grade_sheet_4.png`), informando por consola la cantidad de
registros válidos de cada una y generando su CSV y su imagen de no aprobados. Si en una
planilla no hay alumnos no aprobados, esa imagen no se genera.

## Trabajo Práctico N° 2

### Ejecución

```bash
cd TP_2
python main.py
```

`main.py` corre el problema 1 y después el problema 2. Cada uno también se puede ejecutar
por separado:

```bash
python problema_1/problema_1.py
python problema_2/problema_2.py
```

Cada script informa los resultados por consola y guarda las figuras de las etapas en su
carpeta `resultados/`, que se reescribe en cada corrida. Para verlas en ventanas en lugar
de guardarlas, poner `GUARDAR = False` al principio del script.

### Estructura

```
TP_2/
├── problema_1/
│   ├── monedas.jpg              # imagen de entrada
│   ├── problema_1.py
│   └── resultados/              # figuras generadas
├── problema_2/
│   ├── patentes/                # img01.png … img12.png
│   ├── problema_2.py
│   └── resultados/              # figuras generadas
├── main.py                      # ejecuta ambos problemas
└── Informe_TP2.pdf
```

### Problema 1 — Detección y clasificación de monedas y dados

[problema_1.py](TP_2/problema_1/problema_1.py) trabaja sobre `monedas.jpg`, que tiene un
fondo de intensidad no uniforme:

- **A) Segmentación:** suavizado, Canny, cierre morfológico y envolvente convexa de los
  contornos externos, con la transformada de Hough como respaldo para monedas incompletas.
- **B) Monedas:** separa monedas de dados según cuánto ocupa cada objeto de su círculo
  envolvente. Clasifica las monedas por color (canal b* de Lab) y tamaño, y las cuenta.
  El valor de cada tipo se asigna con la tabla `VALORES` (no se lee de la moneda).
- **C) Dados:** aísla la cara superior de cada dado y cuenta sus puntos.

Figuras generadas: `01_original.png` a `09_valor_de_dados.png`.

### Problema 2 — Detección de patentes

[problema_2.py](TP_2/problema_2/problema_2.py) procesa las 12 imágenes de `patentes/`:

- **A) Detección:** prueba distintas binarizaciones y busca 6 componentes con forma de
  carácter, alineadas en dos grupos de 3. La patente es el rectángulo que las envuelve.
  Si no hay un resultado con el criterio estricto, amplía la imagen antes de quedarse con
  uno del criterio relajado.
- **B) Caracteres:** recorta cada uno de los 6 caracteres de la patente detectada.

Figuras generadas por imagen: `imgNN_etapas.png` e `imgNN_caracteres.png`. Si no se
detecta la patente, se genera `imgNN_no_detectada.png`.

## Trabajo Práctico N° 3

### Ejecución

```bash
cd TP_3
python problema.py
```

Hay que ejecutarlo desde la carpeta `TP_3`, porque las rutas de `material/` y
`resultados/` son relativas a la carpeta desde la que se corre el script. Procesa
`ruta_1.mp4` y `ruta_2.mp4` de forma secuencial, informa los resultados por consola y
guarda todas las salidas en `resultados/`, que se crea sola si no existe. Los archivos
tienen siempre el mismo nombre, así que cada corrida sobrescribe los de la anterior.

A diferencia de los TP anteriores, este script abre ventanas por defecto: una con el video
que se está procesando y una figura con las etapas del primer frame de cada video. La tecla
`q` interrumpe el video en curso (en ese caso el video de salida queda incompleto). Al
terminar, el script finaliza recién cuando se cierran las figuras.

### Estructura

```
TP_3/
├── material/
│   ├── ruta_1.mp4               # videos de entrada (provistos por la cátedra)
│   ├── ruta_2.mp4
│   └── ejemplos/                # scripts de ejemplo de la cátedra
├── resultados/                  # salidas (se regeneran en cada corrida)
│   ├── ruta_1_carril.mp4
│   ├── ruta_2_carril.mp4
│   ├── ruta_1_etapas.png
│   ├── ruta_2_etapas.png
│   └── etapas/                  # una imagen por etapa del primer frame de cada video
├── problema.py
└── Informe_TP3.pdf
```

### Problema — Detección de carril

[problema.py](TP_3/problema.py) detecta las dos líneas que delimitan el carril por el que
circula el auto en `ruta_1.mp4` y `ruta_2.mp4` (960x540, cámara fija dentro del auto) y
genera un video por cada uno con esas líneas resaltadas en azul. Pipeline por frame:

1. **Escala de grises** y **suavizado gaussiano** (ventana de 5x5) para atenuar la textura
   del asfalto.
2. **Detección de bordes** con Canny.
3. **Dos regiones de interés (ROI) poligonales**, una por línea (izquierda y derecha),
   aplicadas después de Canny para que el contorno del polígono no se detecte como borde.
   Como la cámara es fija, los mismos polígonos sirven para ambos videos. El borde
   superior queda por debajo del horizonte, de modo que el tramo analizado se aproxima
   con una recta aunque más adelante haya una curva.
4. **Transformada de Hough** (`cv2.HoughLines`) en cada ROI: se queda con la recta más
   votada cuyo ángulo `theta` está dentro de un rango válido para cada lado, lo que
   descarta rectas casi horizontales o verticales (sombras, juntas del asfalto).
5. **Dibujo** de las rectas en azul sobre una copia del frame y grabación del video. Si
   en un frame no hay detección en alguno de los lados, no se dibuja esa línea.

Se usa `HoughLines` en lugar de `HoughLinesP` porque devuelve la recta completa: los
trazos de una línea discontinua suman votos a un mismo `(rho, theta)` y no hace falta
unir segmentos.

Por consola se informa, para cada video, la resolución y los fps, los parámetros
`rho` y `theta` de cada línea en el primer frame, la cantidad de frames procesados y en
cuántos se encontró cada línea (en ambos videos, las dos líneas se detectan en el 100%
de los frames).

Salidas generadas:

- `ruta_1_carril.mp4` y `ruta_2_carril.mp4`: los videos con el carril resaltado en azul.
- `ruta_1_etapas.png` y `ruta_2_etapas.png`: figura con todas las etapas del primer frame
  (original, grises, gaussiano, Canny, ROI izquierda, ROI derecha y resultado).
- `etapas/`: una imagen por cada etapa del primer frame de cada video.
