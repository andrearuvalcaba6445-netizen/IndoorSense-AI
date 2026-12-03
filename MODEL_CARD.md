# Model card — ResNet18

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Identificación y uso
Clasificador multiclase de 67 espacios, pesos ImageNet y capa final lineal de 512 a 67. Entrada RGB 224×224, normalización ImageNet. Salida logits; softmax para confianza. Formatos PTH (42.84 MB) y ONNX (42.76 MB).

## Entrenamiento
Semilla 42, batch 32, AdamW, weight decay 0.0001, entropía cruzada ponderada por frecuencia de entrenamiento. Cabeza: 5 épocas, LR 0.001; fine-tuning de layer4 y cabeza: máximo 10 épocas, LR 0.0001, paciencia 3; se ejecutaron 7 épocas y se recuperó la mejor (4). F1 validación 0.6198 a 0.6991. La salida de configuración de entrenamiento indica CPU; la comprobación inicial detectó T4, por lo que no se atribuyen los tiempos a GPU.

## Evaluación
| Métrica | Prueba original | NYU Depth V2 |
|---|---:|---:|
| Accuracy | 72.49% | 42.86% |
| Precisión macro | 71.59% | 60.20% |
| Recall macro | 71.37% | 42.86% |
| F1 macro | 70.68% | 49.48% |

Prueba original: 2,294 imágenes. Externa: 70 escenas, siete categorías. Brecha de F1 por frecuencia: 7.57 pp; Spearman 0.1729. Grad-CAM en layer4[-1].

## Uso previsto y límites
Prototipo académico, no navegación autónoma ni decisiones críticas. Umbral ajustable (60% por defecto), margen 10%, suavizado opcional de cinco predicciones. No garantiza detección de entradas desconocidas ni calibración. El mapa representa categorías y transiciones, no geometría ni habitaciones físicas únicas. Voz opcional. No se implementó retroalimentación humana.

## Mitigación y mantenimiento
Mantener evaluación externa independiente, ampliar diversidad y minorías, calibrar confianza en validación y revisar errores. Evitar captura de personas sin consentimiento; exportar solo datos necesarios de sesión. Licencia de pesos derivados y datos pendiente de revisión.
