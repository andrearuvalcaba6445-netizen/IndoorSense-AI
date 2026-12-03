# Robustez y despliegue

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Evaluación externa
70 imágenes, siete clases, 70 escenas distintas; 30 aciertos y 40 errores. No se detectaron duplicados exactos, perceptuales ni similares con umbral Hamming 5. Se mantuvieron las 67 salidas y no se aplicó rechazo durante la evaluación.

| Métrica | Prueba original | NYU Depth V2 |
|---|---:|---:|
| Accuracy | 72.49% | 42.86% |
| Precisión macro | 71.59% | 60.20% |
| Recall macro | 71.37% | 42.86% |
| F1 macro | 70.68% | 49.48% |

Accuracy cae 29.64 pp y F1 macro 21.20 pp; comparación descriptiva por cobertura distinta. Confianza media 62%; latencia ONNX CPU Colab 134.72 ms (medición distinta del benchmark). Recall externo: baño 80%, cocina 60%, dormitorio y comedor 50%, oficina 40%, sala 20%, aula 0%. Confusiones: aula→kindergarden (4), sala→prisoncell (3), sala→cocina (2), dormitorio→oficina (2).

![Matriz externa](figuras/confusion_ood.png)

## Optimización
Exportación ONNX; equivalencia comprobada en una entrada: diferencia máxima 2.861023e-06, misma clase 66. Benchmark 32.32→21.60 ms, reducción 33.17%, 30.94→46.30 FPS teóricos de inferencia.

![Benchmark](figuras/benchmark.png)

## Aplicación
ONNX Runtime Web con WASM, cámara del navegador en Colab, etiqueta, confianza, top-3, FPS y latencia, umbral 60% y margen 10% ajustables, suavizado opcional. Voz y mapa de transiciones tras estabilidad de dos segundos. Exportación de sesión. La autora reportó aproximadamente 12 FPS y 80 ms en cámara; no se dispone de registro completo de latencia ni se garantiza el objetivo en todos los cuadros. El mapa no es SLAM. La retroalimentación humana queda como mejora futura.

## Riesgos y mejoras
No ajustar con test externo; ampliar dominios, calibrar confianza y probar entradas fuera de categorías. Validar en diferentes dispositivos y condiciones de iluminación. El rechazo por confianza no garantiza detectar escenas desconocidas.
