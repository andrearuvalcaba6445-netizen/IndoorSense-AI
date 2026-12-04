# Interpretabilidad mediante Grad-CAM

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Método
Grad-CAM sobre resnet.layer4[-1], usando la clase predicha como objetivo. Se superponen mapas de activación a imágenes de prueba desnormalizadas. El notebook incluye ejemplos correctos e incorrectos.

![Grad-CAM](figuras/gradcam.png)

## Interpretación
El notebook identifica atención a mobiliario, objetos y distribución arquitectónica. Las activaciones son indicios de regiones relevantes, no una explicación causal ni una prueba de que el modelo comprende el espacio.

## Errores de prueba original
| Real | Predicción | Casos | Hipótesis |
|---|---|---:|---|
| livingroom | dining_room | 12 | Mobiliario y espacios abiertos |
| bedroom | livingroom | 11 | Sofás, camas y decoración |
| auditorium | movietheater | 11 | Filas de asientos |
| subway | airport_inside | 10 | Arquitectura de transporte |
| grocerystore | deli | 9 | Estantes y exhibición de alimentos |

![Ejemplos](figuras/errores_test.png)

Las hipótesis requieren validación adicional; no se atribuye causalidad a Grad-CAM. Se observaron errores con confianza elevada. Propuestas: revisar regiones de atención, evaluar oclusiones y calibrar probabilidades.


## Análisis individual de errores

| Categoría real | Predicción | Confianza | Posible causa |
|---|---|---:|---|
| livingroom | dining_room | 77.2% | Mobiliario compartido |
| bedroom | livingroom | 93.6% | Decoración y muebles similares |
| auditorium | movietheater | 96.6% | Distribución de asientos |
| subway | airport_inside | 59.5% | Similitud arquitectónica |
| grocerystore | deli | 45.7% | Exhibición de alimentos |

Los errores se agrupan en similitud semántica,
similitud estructural y ambigüedad visual.

La confianza elevada en algunas predicciones incorrectas
evidencia que la confianza del modelo no garantiza
la exactitud de la clasificación.
