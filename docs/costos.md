# Costos computacionales

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Recursos medidos
Colab: comprobación inicial Tesla T4 (14.56 GB), pero la celda de configuración del entrenamiento reporta CPU. Cabeza: 21.29 min; fine-tuning: 39.95 min; total de entrenamiento registrado: 61.24 min. No incluye descarga, limpieza ni evaluación.

| Artefacto | Tamaño |
|---|---:|
| PTH | 42.84 MB |
| ONNX | 42.76 MB |
| NYU Depth V2 descargado | 2.77 GiB |

Benchmark CPU x86_64, 20 calentamientos y 100 ejecuciones de una imagen: PyTorch 32.32 ms, ONNX 21.60 ms; aceleración 1.50×. Cámara en navegador: observación comunicada por la autora de aproximadamente 12 FPS y 80 ms, no promedio formal de toda la sesión.

## Costos monetarios
No se registraron tarifas, consumo energético ni facturación. No se puede afirmar costo cero. Estimación reproducible: costo de cómputo = horas facturadas × tarifa vigente; añadir almacenamiento y transferencia cuando correspondan. La inferencia local evita un servidor dedicado en este prototipo, pero consume recursos del dispositivo y requiere descarga inicial de dependencias. No se cuantificó energía ni huella de carbono.


## Rendimiento en dispositivo local

MacBook Air M4, 24 GB de memoria unificada.
ONNX Runtime con CPUExecutionProvider.

| Escena | Confianza | FPS mostrados | Latencia |
|---|---:|---:|---:|
| Sala | 83.9% | 22.3 | 13.3 ms |
| Cocina | 82.1% | 65.9 | 11.4 ms |
| Baño | 96.9% | 25.5 | 12.9 ms |

Mediciones puntuales, no promedios sostenidos.
Los FPS mostrados no incluyen todo el costo de visualización.
