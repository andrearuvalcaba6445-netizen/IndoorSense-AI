# Datasheet de los datos

Andrea Natalia Ruvalcaba Pellicer · 224164453 · Universidad de Guadalajara

## Origen y composición
Fuente: https://huggingface.co/datasets/FatimaSaadNaik/indoor-scenes-dataset. Campos image, caption, file_name, category; 67 categorías, 15,620 imágenes. No se verificaron licencias individuales, autores, procedencia geográfica ni protocolo original de etiquetado. No se presume autorización de redistribución.

## Auditoría y limpieza
25 imágenes aleatorias: 23 correctas (92%), una incorrecta (4%) y una ambigua (4%). ID 1824: iglesia etiquetada como closet, excluida. Caso fastfood_restaurant ambiguo conservado. SHA-256 de dimensiones y píxeles RGB, pHash de 64 bits y distancia Hamming. Se excluyeron 262 imágenes de grupos contradictorios y 44 copias exactas adicionales, además del error manual: 307 en total (1.97%). Se conservaron grupos visualmente relacionados con etiquetas consistentes.

## Distribución y partición
15,313 imágenes finales; kitchen 726, library 97, razón 7.48 (original 7.27). Estratificación por grupos, semilla 42: train 10,723, validación 2,296, prueba 2,294; cero grupos compartidos. Los grupos de hash no equivalen a identificadores físicos de escena; no se descarta fuga residual.

![Distribución](figuras/limpieza.png)

## Transformaciones
Entrenamiento: recorte aleatorio, volteo horizontal, rotación 10°, variación de color y normalización ImageNet. Validación/prueba: Resize 256, CenterCrop 224 y normalización. Pesos de clase calculados solo con train.

## Fuente externa
NYU Depth V2: https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat. 70 imágenes RGB, 10 por cada una de siete clases, una por escena. living_room se armonizó a livingroom. bookstore se excluyó por disponer de solo tres escenas. No se detectaron coincidencias de hash con los 15,619 registros auditados. Uso exclusivamente evaluativo; no se ajustó el modelo con estos datos.
