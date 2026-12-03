# Procesamiento de Imágenes I - IA 4.4
Trabajos prácticos del año 2026, 2° semestre.

| Trabajo | Carpeta | Consigna |
|---|---|---|
| TP N° 1 | [TP_1/](TP_1/) | [TUIA_PDI_TP1_2026_C2.pdf](TP_1/TUIA_PDI_TP1_2026_C2.pdf) |
| TP N° 2 | [TP_2/](TP_2/) | [TUIA_PDI_TP2_2026_C2.pdf](TP_2/TUIA_PDI_TP2_2026_C2.pdf) |

## Alumnos

* Agustín Torres
* Facundo Ángel Magliaro
* Aldana Desiré Sánchez
* Sebastián Muñoz

## Instalación

Crea el entorno virtual dentro de la carpeta de tu proyecto:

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

Instalá las dependencias de [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

# Trabajo Práctico N° 1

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
└── main.py                      # orquesta la ejecución de ambos problemas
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
registros válidos de cada una y generando su CSV y su imagen de no aprobados
correspondientes.

# Trabajo Práctico N° 2

## Ejecución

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

## Estructura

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
└── main.py                      # ejecuta ambos problemas
```

## Problema 1 — Detección y clasificación de monedas y dados

[problema_1.py](TP_2/problema_1/problema_1.py) trabaja sobre `monedas.jpg`, que tiene un
fondo de intensidad no uniforme:

- **A) Segmentación:** suavizado, Canny, cierre morfológico y envolvente convexa de los
  contornos externos, con la transformada de Hough como respaldo para monedas incompletas.
- **B) Monedas:** separa monedas de dados según cuánto ocupa cada objeto de su círculo
  envolvente. Clasifica las monedas por color (canal b* de Lab) y tamaño, y las cuenta.
  El valor de cada tipo se asigna con la tabla `VALORES` (no se lee de la moneda).
- **C) Dados:** aísla la cara superior de cada dado y cuenta sus puntos.

Figuras generadas: `01_original.png` a `06_valor_de_dados.png`.

## Problema 2 — Detección de patentes

[problema_2.py](TP_2/problema_2/problema_2.py) procesa las 12 imágenes de `patentes/`:

- **A) Detección:** prueba distintas binarizaciones y busca 6 componentes con forma de
  caracter, alineadas en dos grupos de 3. La patente es el rectángulo que las envuelve.
  Si no hay un resultado con el criterio estricto, amplía la imagen antes de quedarse con
  uno del criterio relajado.
- **B) Caracteres:** recorta cada uno de los 6 caracteres de la patente detectada.

Figuras generadas por imagen: `imgNN_etapas.png` e `imgNN_caracteres.png`. Si no se
detecta la patente, se genera `imgNN_no_detectada.png`.
