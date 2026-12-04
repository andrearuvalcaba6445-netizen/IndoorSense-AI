# Model Card — IndoorSense AI

## 1. Información general

| Campo | Descripción |
|---|---|
| Modelo | IndoorSense AI |
| Arquitectura | ResNet18 |
| Versión | 1.0 |
| Autora | Andrea Natalia Ruvalcaba Pellicer |
| Código | 224164453 |
| Institución | Universidad de Guadalajara |
| Tarea | Clasificación multiclase de imágenes |
| Categorías | 67 |
| Formatos | PyTorch y ONNX |
| Fecha | Diciembre de 2026 |

## 2. Descripción del modelo

Clasificador de espacios interiores basado en una arquitectura neuronal convolucional ResNet18.

El diseño utiliza pesos iniciales de ImageNet y sustituye la capa de clasificación original por una capa lineal de 512 a 67 salidas.

### Entrada

- Imagen RGB.
- Resolución de 224 x 224 píxeles.
- Normalización con parámetros de ImageNet.

### Salida

- Logits correspondientes a 67 categorías.
- Probabilidades mediante Softmax.
- Categoría predicha.
- Confianza de la predicción.

### Artefactos

- models/resnet18_final.pth
- models/resnet18_final.onnx
- models/class_mapping.json
- models/class_weights.pt

## 3. Datos de entrenamiento

Dataset: Indoor Scenes Dataset.

| Partición | Imágenes |
|---|---:|
| Entrenamiento | 10,723 |
| Validación | 2,296 |
| Prueba | 2,294 |
| Total | 15,313 |

Se realizó limpieza de etiquetas, detección de duplicados y separación estratificada por grupos.

La razón de desbalance posterior a la limpieza fue de 7.48.

Consultar [Datasheet](docs/datasheet.md).

## 4. Configuración de entrenamiento

| Hiperparámetro | Valor |
|---|---|
| Semilla | 42 |
| Batch size | 32 |
| Optimizador | AdamW |
| Weight decay | 0.0001 |
| Función de pérdida | CrossEntropyLoss ponderada |
| Épocas máximas de cabeza | 5 |
| Learning rate de cabeza | 0.001 |
| Épocas máximas de fine-tuning | 10 |
| Learning rate de fine-tuning | 0.0001 |
| Paciencia de early stopping | 3 |
| Métrica de selección | F1 macro de validación |

El registro experimental reporta un incremento de F1 macro de validación de 61.98% a 69.91% entre las etapas.

La configuración de entrenamiento registrada indica CPU, aunque la comprobación inicial del entorno detectó una GPU Tesla T4. Por ello, no se atribuyen los tiempos de entrenamiento a GPU.

Se corrigió posteriormente una reutilización de variables en el benchmark de arquitecturas. No se repitió el entrenamiento completo para confirmar la inicialización y reproducibilidad de los resultados originales.

## 5. Evaluación

| Métrica | Prueba original | NYU Depth V2 |
|---|---:|---:|
| Accuracy | 72.49% | 42.86% |
| Precisión macro | 71.59% | 60.20% |
| Recall macro | 71.37% | 42.86% |
| F1 macro | 70.68% | 49.48% |

Prueba original: 2,294 imágenes y 67 categorías.

Prueba externa: 70 imágenes y siete categorías.

La comparación externa es descriptiva y evidencia limitaciones de generalización.

## 6. Rendimiento computacional

| Indicador | PyTorch | ONNX |
|---|---:|---:|
| Latencia | 32.32 ms | 21.60 ms |
| FPS teóricos | 30.94 | 46.30 |

La equivalencia entre formatos fue comprobada en una entrada, con una diferencia máxima de 3.8146973e-06.

La aplicación local fue probada en un MacBook Air M4 con 24 GB de memoria unificada.

## 7. Auditoría de sesgos

| Subgrupo | Categorías | F1 macro |
|---|---:|---:|
| Minoritarias | 22 | 67.33% |
| Intermedias | 22 | 69.62% |
| Mayoritarias | 23 | 74.90% |

Brecha de rendimiento: 7.57 puntos porcentuales.

Correlación de Spearman entre frecuencia y rendimiento: 0.1729.

La auditoría evalúa grupos de categorías según su frecuencia de representación, no grupos demográficos de personas.

## 8. Interpretabilidad

Se utilizó Grad-CAM sobre layer4[-1] para visualizar regiones relevantes para las predicciones.

Los principales errores observados se relacionan con:

- Similitud de mobiliario.
- Características arquitectónicas compartidas.
- Ambigüedad visual.
- Predicciones incorrectas con confianza elevada.

Consultar [Interpretabilidad](docs/interpretabilidad.md).

## 9. Uso previsto

- Investigación y educación.
- Reconocimiento experimental de espacios interiores.
- Contextualización del entorno.
- Prototipos de edificios inteligentes.
- Investigación de herramientas de asistencia.

## 10. Usos no previstos

- Navegación autónoma en situaciones de riesgo.
- Identificación de peligros.
- Vigilancia sin consentimiento.
- Identificación de personas.
- Decisiones críticas de seguridad.
- Sustitución de herramientas de movilidad asistida.

## 11. Limitaciones

El modelo presenta dificultades ante cambios de dominio y categorías visualmente similares.

La confianza obtenida mediante Softmax no representa necesariamente una probabilidad calibrada de acierto.

La aplicación local dispone de un umbral ajustable, con valor inicial de 60%. El rechazo por baja confianza no garantiza la detección de entradas desconocidas.

El notebook incluye funcionalidades experimentales de voz, suavizado de predicciones y mapa semántico.

El mapa representa categorías y transiciones, no geometría ni habitaciones físicas únicas.

No se implementó retroalimentación humana ni se realizaron pruebas con usuarios finales.

## 12. Mitigación de riesgos

Medidas incorporadas:

- Limpieza de etiquetas y duplicados.
- Separación de datos por grupos.
- Ponderación de clases.
- Aumento de datos.
- Evaluación externa.
- Auditoría por subgrupos.
- Interpretabilidad mediante Grad-CAM.
- Umbral de confianza ajustable.
- Procesamiento local en la aplicación independiente.

Medidas futuras:

- Ampliar la diversidad de los datos.
- Calibrar la confianza.
- Evaluar nuevos dominios.
- Realizar pruebas con usuarios reales.
- Incorporar mecanismos de supervisión humana.

## 13. Privacidad y licencias

Las imágenes de espacios interiores pueden contener personas, objetos personales o información privada.

Se recomienda evitar la captura sin consentimiento y minimizar el almacenamiento de imágenes.

La licencia y los permisos individuales de las imágenes, así como las condiciones de redistribución de los pesos derivados, requieren revisión adicional.

## 14. Mantenimiento y reproducibilidad

Los notebooks conservan los resultados experimentales del proyecto.

Los scripts independientes de entrenamiento y evaluación fueron preparados y validados sintácticamente, pero su ejecución integral permanece pendiente.

Cualquier actualización del modelo deberá acompañarse de una nueva evaluación de rendimiento, robustez, sesgos y latencia.

## 15. Contacto y repositorio

Autora: Andrea Natalia Ruvalcaba Pellicer.

Universidad de Guadalajara.

Repositorio:
https://github.com/andrearuvalcaba6445-netizen/IndoorSense-AI
