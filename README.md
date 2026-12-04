# IndoorSense AI

Sistema de reconocimiento de espacios interiores mediante Deep Learning.

## 1. Problema y usuario

IndoorSense AI es un prototipo académico de visión por computadora que permite clasificar imágenes de espacios interiores en 67 categorías mediante una cámara.

Sus aplicaciones potenciales incluyen la gestión inteligente de edificios, la contextualización del entorno y el desarrollo de herramientas de asistencia para personas con discapacidad visual.

No constituye un sistema de navegación autónoma ni de seguridad.

## 2. Elaborado por

- Andrea Natalia Ruvalcaba Pellicer
- Código: 224164453
- Universidad de Guadalajara
- Inteligencia Artificial y Ciencia de Datos
- Proyecto individual

## 3. Conjunto de datos

Fuente: [Indoor Scenes Dataset](https://huggingface.co/datasets/FatimaSaadNaik/indoor-scenes-dataset).

| Indicador | Resultado |
|---|---:|
| Imágenes originales | 15,620 |
| Imágenes excluidas | 307 |
| Imágenes finales | 15,313 |
| Categorías | 67 |
| Entrenamiento | 10,723 |
| Validación | 2,296 |
| Prueba | 2,294 |
| Grupos compartidos entre particiones | 0 |

Se realizó una auditoría de etiquetas, detección de duplicados exactos y perceptuales, eliminación de grupos contradictorios y división estratificada por grupos.

Los archivos de imágenes originales no se incluyen en el repositorio.

Consultar [Datasheet](docs/datasheet.md) y [preparación de datos](data/README.md).

## 4. Arquitectura

```mermaid
flowchart LR
    A[Imagen RGB] --> B[Preprocesamiento 224 x 224]
    B --> C[ResNet18]
    C --> D[Capa lineal 512 a 67]
    D --> E[Softmax]
    E --> F[Umbral de confianza]
    F --> G[Categoría y confianza]
```

El diseño de entrenamiento utiliza ResNet18, Transfer Learning, entrenamiento de la cabeza de clasificación y fine-tuning de layer4.

### Comparación de arquitecturas

| Indicador | ResNet18 | MobileNetV3 Small |
|---|---:|---:|
| Parámetros | 11,210,883 | 1,586,531 |
| Tamaño estimado | 42.77 MiB | 6.05 MiB |
| Latencia | 3.11 ms | 5.14 ms |
| FPS teóricos | 321.34 | 194.69 |

ResNet18 presentó una latencia aproximadamente 39.5% menor en el benchmark realizado con GPU Tesla T4.

La comparación utilizó entradas sintéticas y pesos aleatorios. No se comparó la exactitud de clasificación entre arquitecturas.

## 5. Resultados

| Métrica | Prueba original | NYU Depth V2 |
|---|---:|---:|
| Accuracy | 72.49% | 42.86% |
| Precisión macro | 71.59% | 60.20% |
| Recall macro | 71.37% | 42.86% |
| F1 macro | 70.68% | 49.48% |

La evaluación externa comprende 70 imágenes de siete categorías. La comparación es descriptiva debido a las diferencias en tamaño y cobertura de categorías.

### Optimización ONNX

| Indicador | PyTorch | ONNX |
|---|---:|---:|
| Latencia | 32.32 ms | 21.60 ms |
| FPS teóricos | 30.94 | 46.30 |

La exportación a ONNX redujo la latencia aproximadamente 33.17%.

La equivalencia numérica se comprobó para una entrada, con una diferencia máxima de 3.8146973e-06 y la misma categoría predicha.

![Benchmark](docs/figuras/benchmark.png)

### Auditoría por subgrupos

| Subgrupo | Categorías | F1 macro |
|---|---:|---:|
| Minoritarias | 22 | 67.33% |
| Intermedias | 22 | 69.62% |
| Mayoritarias | 23 | 74.90% |

La brecha entre categorías mayoritarias y minoritarias fue de 7.57 puntos porcentuales.

![Auditoría](docs/figuras/subgrupos.png)

## 6. Instalación y reproducción

Se recomienda Python 3.11 y un entorno virtual independiente.

Desde una terminal:

```bash
git clone https://github.com/andrearuvalcaba6445-netizen/IndoorSense-AI.git
cd IndoorSense-AI
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

El entrenamiento requiere descargar el dataset original y disponer de los archivos de metadatos incluidos en el repositorio.

Los resultados de nuevas ejecuciones se almacenan en runs/.

El script de evaluación utiliza los pesos finales publicados en models/.

Los scripts de entrenamiento y evaluación fueron preparados para facilitar la reproducción y cuentan con validación de sintaxis. Su ejecución integral todavía está pendiente de comprobación.

### Reproducción en Google Colab

El desarrollo experimental se encuentra en:

- [Notebook principal](notebooks/Indoor_Scenes_AI.ipynb)
- [Evaluación de robustez](eval/robustez.ipynb)
- [Auditoría de subgrupos](eval/auditoria_subgrupos.ipynb)

El notebook principal utiliza Google Drive con el directorio:

`/content/drive/MyDrive/Indoor_Scenes_Project`

Las rutas deben adaptarse al entorno de ejecución.

## 7. Demostración en tiempo real

Con las dependencias instaladas y los modelos disponibles, ejecutar desde la raíz del repositorio:

```bash
python app/demo.py
```

Autorizar el acceso a la cámara.

La aplicación local utiliza OpenCV y ONNX Runtime e incluye:

- Reconocimiento de espacios interiores.
- Categoría y confianza.
- FPS aproximados.
- Latencia de inferencia.
- Umbral de confianza ajustable.

### Pruebas locales

Hardware: MacBook Air M4, 24 GB de memoria unificada.

| Espacio | Confianza | FPS mostrados | Latencia |
|---|---:|---:|---:|
| Sala | 83.9% | 22.3 | 13.3 ms |
| Cocina | 82.1% | 65.9 | 11.4 ms |
| Baño | 96.9% | 25.5 | 12.9 ms |

Estas mediciones son puntuales y no representan promedios sostenidos.

Las funcionalidades experimentales de voz y mapa semántico se encuentran en el notebook principal.

### Video de respaldo

[Consultar video de demostración](https://drive.google.com/drive/folders/174iIPjYV-e93dmkh8-gIFIZhHf2PxMOx?usp=sharing)

## 8. Estructura del repositorio

```text
IndoorSense-AI/
├── app/
├── data/
├── docs/
│   └── figuras/
├── eval/
│   └── metrics/
├── models/
├── notebooks/
├── src/
├── README.md
├── MODEL_CARD.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## 9. Documentación

- [Model Card](MODEL_CARD.md)
- [Datasheet](docs/datasheet.md)
- [Caso sectorial](docs/caso_sector.pdf)
- [Costos](docs/costos.md)
- [Robustez y despliegue](docs/robustez_y_despliegue.md)
- [Informe ético](docs/informe_etico.pdf)
- [Interpretabilidad](docs/interpretabilidad.md)
- [Presentación de defensa](docs/defensa.pdf)

## 10. Limitaciones

- Desbalance entre categorías.
- Generalización limitada ante cambios de dominio.
- Predicciones incorrectas con confianza elevada.
- Ausencia de validación con usuarios finales.
- Calibración de confianza pendiente.
- Procedencia geográfica y permisos individuales de las imágenes no verificados.
- Reproducción integral de los nuevos scripts pendiente de validación.

Se corrigió una reutilización de variables entre el benchmark de arquitecturas y el modelo de entrenamiento. No se repitió el entrenamiento completo después de esta corrección, por lo que los resultados publicados corresponden a los artefactos experimentales existentes.

El sistema no debe utilizarse para decisiones críticas de seguridad ni como sustituto de herramientas de movilidad asistida.

## 11. Créditos y uso de inteligencia artificial generativa

### Tecnologías utilizadas

- Python
- PyTorch y Torchvision
- Hugging Face
- Scikit-learn
- ONNX Runtime
- OpenCV
- Google Colab

### Fuentes de datos

- [Indoor Scenes Dataset](https://huggingface.co/datasets/FatimaSaadNaik/indoor-scenes-dataset).
- [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html).

### Uso de inteligencia artificial generativa

Se utilizó ChatGPT como herramienta de apoyo en la revisión y corrección del código, la resolución de errores de programación y la redacción de la documentación técnica del proyecto.

### Licencias

Las licencias de los datasets y pesos derivados deben revisarse antes de su redistribución o utilización comercial.
