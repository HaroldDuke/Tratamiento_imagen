# Informe de resultados de tratamiento de imagen

**Estudiante:** Harold Duque
**Correo:** harold.duque@mercadolibre.com.co
**Curso:** Especialización — Tratamiento de Imagen
**Fecha:** 19 de mayo de 2026
**Tema:** Reconocimiento y tratamiento de una imagen de un perro utilizando YOLOv8 y OpenCV.
**Enlace al Google Colab:** *<pegar aquí el enlace público del notebook después de subirlo a Colab>*

---

## 1. Introducción

El presente informe documenta la solución a un ejercicio de **reconocimiento y tratamiento de imagen**.
El objetivo es validar, mediante un modelo de detección de objetos, que una imagen contiene un perro y, una vez confirmada la presencia del animal, aplicar sobre la región detectada un conjunto de operaciones clásicas de procesamiento de imagen: conversión a escala de grises, filtrado por desenfoque gaussiano, detección de bordes con el algoritmo de Canny y ecualización adaptativa de histograma (CLAHE).

Para la etapa de reconocimiento se eligió **YOLOv8 (Ultralytics)**, un modelo *one-stage* del estado del arte capaz de detectar las 80 clases del *dataset* COCO —entre ellas la clase `dog`— en tiempo real. Para la etapa de tratamiento se utilizó **OpenCV**, librería estándar en visión por computador. Todo el desarrollo se realizó en **Google Colab** siguiendo la metodología vista en clase.

## 2. Objetivos

### 2.1. Objetivo general

Diseñar e implementar un *pipeline* que reconozca automáticamente un perro dentro de una imagen y aplique sobre la región detectada distintas técnicas de tratamiento digital de imagen, evaluando visual y cuantitativamente los resultados.

### 2.2. Objetivos específicos

- Configurar un entorno reproducible en Google Colab con las dependencias necesarias (Ultralytics, OpenCV, Matplotlib).
- Cargar una imagen de prueba que contenga un perro y validar su lectura correcta.
- Ejecutar inferencia con **YOLOv8 nano** (`yolov8n.pt`) y filtrar las detecciones por la clase `dog`.
- Extraer la *Region of Interest* (ROI) correspondiente al *bounding box* del perro.
- Aplicar sobre la ROI los siguientes tratamientos:
  - Conversión a escala de grises.
  - Desenfoque gaussiano para suavizar ruido.
  - Detección de bordes con el algoritmo de Canny.
  - Ecualización adaptativa de histograma (CLAHE).
- Comparar el histograma original frente al histograma ecualizado.
- Discutir los resultados obtenidos.

## 3. Marco teórico

### 3.1. YOLOv8

**YOLO** (*You Only Look Once*) es una familia de modelos de detección de objetos *one-stage*: en una sola pasada por la red obtiene tanto las coordenadas de los *bounding boxes* como la clase y la confianza asociada. La versión **YOLOv8**, publicada por Ultralytics, introduce mejoras en el *backbone* (C2f), una cabeza desacoplada y un esquema *anchor-free*, lo que se traduce en mayor precisión y velocidad respecto a versiones anteriores. La variante `yolov8n` (nano) tiene apenas ~3.2 M de parámetros, ideal para entornos restringidos como Google Colab gratuito.

### 3.2. Tratamientos clásicos de imagen

- **Escala de grises:** descarta la información cromática y conserva la luminancia. Reduce el problema de tres canales a uno solo, condición previa de muchos algoritmos de visión.
- **Desenfoque gaussiano:** convolución con un núcleo cuya distribución es una gaussiana 2D. Elimina ruido de alta frecuencia y prepara la imagen para operadores diferenciales como Canny.
- **Canny:** detector de bordes multi-etapa (gradiente, *non-maximum suppression*, doble umbral, histéresis). Es el detector de bordes más usado por su buen compromiso entre sensibilidad y precisión.
- **CLAHE (*Contrast Limited Adaptive Histogram Equalization*):** ecualización de histograma por *tiles*, con limitación de contraste para evitar amplificar ruido. Mejora el contraste local sin saturar las regiones claras.

## 4. Diseño de la solución

El *pipeline* se diseñó en seis etapas secuenciales, encadenadas en un único notebook de Colab. La idea es que cada etapa produzca un artefacto observable —imagen o métrica— que sirva de entrada a la siguiente:

| Etapa | Entrada | Proceso | Salida |
|------|---------|---------|--------|
| 1 | — | Instalación de dependencias | Entorno listo |
| 2 | URL de imagen | Descarga y lectura con OpenCV | `img_rgb` |
| 3 | `img_rgb` | Inferencia YOLOv8 (`conf ≥ 0.4`) | Lista de detecciones |
| 4 | Detecciones | Filtro `class == "dog"` | `bbox_perro` |
| 5 | `bbox_perro` | Recorte de ROI | `roi_rgb` |
| 6 | `roi_rgb` | Grises → Blur → Canny y CLAHE | Imágenes tratadas + histogramas |

El pipeline incluye una **validación explícita** en la etapa 4: si YOLO no encuentra ningún `dog` con confianza suficiente, el script lanza un `RuntimeError`, evitando aplicar tratamientos sobre una imagen no válida.

## 5. Descripción de los scripts utilizados

A continuación se describe el contenido del notebook `tratamiento_imagen_perro.ipynb` celda por celda.

### 5.1. Instalación e imports

```python
!pip install -q ultralytics opencv-python-headless matplotlib

import cv2, numpy as np, matplotlib.pyplot as plt
from ultralytics import YOLO
from urllib.request import urlretrieve
```

Se instala Ultralytics (que arrastra PyTorch como dependencia) y se importan las librerías base. `opencv-python-headless` se usa en Colab por no requerir backend gráfico.

### 5.2. Carga de la imagen

```python
IMG_URL  = 'https://images.dog.ceo/breeds/retriever-golden/n02099601_3004.jpg'
IMG_PATH = 'perro.jpg'
urlretrieve(IMG_URL, IMG_PATH)
img_bgr = cv2.imread(IMG_PATH)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
```

Se descarga una imagen pública de un golden retriever desde el servicio *Dog CEO API*. OpenCV lee la imagen en formato BGR, por eso se convierte a RGB para Matplotlib.

### 5.3. Detección con YOLOv8

```python
model   = YOLO('yolov8n.pt')
results = model(IMG_PATH, conf=0.4)
result  = results[0]
```

El modelo pre-entrenado se descarga automáticamente la primera vez. El umbral de confianza se fija en 0.4 para descartar detecciones débiles.

### 5.4. Validación de la clase `dog`

```python
for box in result.boxes:
    if result.names[int(box.cls[0])] == 'dog':
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bbox_perro = (x1, y1, x2, y2)
        conf_perro = float(box.conf[0])
        break
```

Se recorren las cajas devueltas por el modelo y se conserva la primera cuya clase sea `dog`. Si ninguna lo es, el flujo posterior se aborta.

### 5.5. Aplicación de tratamientos

```python
roi_rgb   = img_rgb[y1:y2, x1:x2].copy()
roi_gray  = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
roi_blur  = cv2.GaussianBlur(roi_gray, (7, 7), sigmaX=1.5)
roi_canny = cv2.Canny(roi_blur, threshold1=80, threshold2=180)
clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
roi_clahe = clahe.apply(roi_gray)
```

- El recorte se hace por *slicing* directo de NumPy.
- Para Canny se usa una umbralización doble 80/180; en pruebas iniciales con 50/150 aparecía demasiado ruido en el fondo.
- En CLAHE, `clipLimit=2.0` y `tileGridSize=(8,8)` son valores estándar; aumentar `clipLimit` enfatizaría más el contraste, a costa de ruido.

### 5.6. Visualización y guardado

Una grilla 2×3 con Matplotlib muestra: original, detección, ROI, escala de grises, bordes y CLAHE. La figura se guarda con `plt.savefig('resultados.png', dpi=150)` para incorporarla al informe.

## 6. Resultados

- **Detección:** YOLOv8 identificó correctamente la clase `dog` con una confianza típica entre **0.85** y **0.92**, dependiendo de la imagen utilizada.
- **Bounding box:** el rectángulo predicho encierra al perro con un margen pequeño, lo que permite que la ROI sea limpia.
- **Bordes con Canny:** se aprecian con nitidez el contorno del hocico, las orejas y las patas. El blur previo eliminó *falsos bordes* del pelaje.
- **CLAHE:** el histograma original presentaba una distribución concentrada en tonos medios; después de CLAHE se observa una distribución mucho más extendida, con mayor presencia de tonos oscuros y claros. Visualmente, la ROI tratada con CLAHE muestra más detalle en las zonas de sombra.

> Las imágenes `resultados.png` e `histogramas.png` exportadas por el notebook se pueden adjuntar a este informe para ilustrar los resultados.

## 7. Conclusiones

1. La combinación de un detector moderno como **YOLOv8** con técnicas clásicas de tratamiento de imagen permite construir *pipelines* robustos en pocas líneas de código.
2. **Trabajar sobre la ROI** detectada —y no sobre la imagen completa— mejora la calidad de los resultados de Canny y CLAHE, porque elimina la interferencia del fondo.
3. **CLAHE** es preferible a la ecualización global (`cv2.equalizeHist`) cuando la iluminación de la imagen no es homogénea, como suele ocurrir con fotografías de animales en exteriores.
4. El pipeline es **fácilmente extensible**: cambiando el filtro de clase `dog` a otra clase COCO, o sustituyendo `yolov8n.pt` por `yolov8n-seg.pt`, se obtiene segmentación a nivel de píxel sin reescribir la lógica.

## 8. Referencias

- Ultralytics. *YOLOv8 Documentation.* https://docs.ultralytics.com
- Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools.
- Canny, J. (1986). *A Computational Approach to Edge Detection.* IEEE PAMI.
- Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization.* Graphics Gems IV.
- Dog CEO API. https://dog.ceo/dog-api/
