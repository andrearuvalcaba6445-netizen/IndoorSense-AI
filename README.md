# IndoorSense AI

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Problema y usuario
Prototipo académico de percepción visual de interiores para aplicaciones potenciales en robótica y asistencia auditiva. Clasifica imágenes de cámara en 67 categorías; no es un sistema de navegación ni de seguridad.

## Autora
Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara. Proyecto individual.

## Datos
[Indoor Scenes Dataset](https://huggingface.co/datasets/FatimaSaadNaik/indoor-scenes-dataset): 15,620 imágenes iniciales; 15,313 después de limpieza. División 10,723/2,296/2,294. Véase [datasheet](docs/datasheet.md).

## Arquitectura
```mermaid
flowchart LR
 A[Imagen RGB] --> B[Recorte 224 x 224 y normalización]
 B --> C[ResNet18 preentrenada]
 C --> D[Capa lineal 512 a 67]
 D --> E[Softmax y rechazo por confianza]
 E --> F[Etiqueta, voz y mapa semántico]
```
ResNet18: 11,210,883 parámetros; MobileNetV3 Small: 1,586,531. Se verificó la salida de ambas, pero solo ResNet18 fue entrenada. El fine-tuning mejoró F1 de validación de 61.98% a 69.91%.

## Resultados
| Métrica | Prueba original | NYU Depth V2 |
|---|---:|---:|
| Accuracy | 72.49% | 42.86% |
| Precisión macro | 71.59% | 60.20% |
| Recall macro | 71.37% | 42.86% |
| F1 macro | 70.68% | 49.48% |

La comparación global externa es descriptiva: 67 frente a siete clases. ONNX redujo latencia CPU de 32.32 a 21.60 ms.

## Reproducción en Colab
1. Abrir `notebooks/Indoor_Scenes_final.ipynb` en Google Colab y conectar Drive.
2. Ejecutar las celdas de instalación, configuración, datos, entrenamiento y exportación en orden. El directorio esperado es `/content/drive/MyDrive/Indoor_Scenes_Project`.
3. Ejecutar `eval/robustez.ipynb` y `eval/auditoria_subgrupos.ipynb` después de generar los artefactos.

## Demostración
Con `models/resnet18_final.onnx` y `models/class_mapping.json` disponibles en Drive, ejecutar 10.1, 10.4 y 10.5 del notebook principal; iniciar cámara y autorizar permisos. No se ha preparado todavía un comando autónomo de lanzamiento. Video de respaldo: pendiente de grabar y enlazar.

## Limitaciones y créditos
[Model card](MODEL_CARD.md), [robustez](docs/robustez_y_despliegue.md), [interpretabilidad](docs/interpretabilidad.md). Uso académico de PyTorch, torchvision, ONNX Runtime, Hugging Face, NYU Depth V2 y ChatGPT como apoyo de programación y documentación; la autora valida resultados. Licencia de imágenes y licencia del repositorio pendientes de confirmar. No redistribuir imágenes sin verificar permisos.
