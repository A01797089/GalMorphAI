# CNN y Vision Transformer en el Avance 4

El notebook `03_modelado.ipynb` versión 2.1.0 incorpora una sección **3B** antes del entrenamiento. Añade CNN ResNet-18 y ViT-B/16 a los seis algoritmos individuales existentes. No implementa ensambles; su evaluación se reserva para el Avance 5, siguiendo la indicación del asesor.

## Alcance exacto

Ambos usan pesos ImageNet y extractores congelados. Se entrena una cabeza lineal binaria sobre sus representaciones mediante regresión logística con escalado aprendido dentro de cada fold. Es transferencia de aprendizaje con ajuste de cabeza, no ajuste completo de las capas convolucionales o de atención. No se afirma que las redes mejoren: deben demostrarlo en la comparación. Los seis clasificadores originales permanecen como referencias; activar 3B produce ocho modelos individuales y selecciona los dos mejores entre todos.

Las entradas son los mismos objetos elegibles del checkpoint de features completo. Se reutilizan FITS derivados de `processed/v1/`; no se vuelve a consultar Legacy Surveys. Las 23 imágenes ausentes siguen excluidas, al igual que los casos con alertas de calidad según el protocolo existente.

## Cómo ejecutarlo

1. Abrir el notebook actualizado en Colab y ejecutar definición y carga de tablas con el checkpoint final `checkpoint-08504.json` y su CSV hermano. No usar los checkpoints de preprocesamiento como entrada de modelado.
2. Ir a la sección 3B. Activar `PREPARAR_IMAGENES = True`.
3. Si no hay pesos locales, activar `AUTORIZAR_DESCARGA_PESOS = True` (aproximadamente 375 MB). Los pesos públicos se descargan con Torchvision; no hay descarga automática en la libreta entregada.
4. Para leer FITS desde el bucket, activar `AUTORIZAR_LECTURA_FITS_GCP = True`. Si ya están localmente, establecer `DIRECTORIO_FITS_LOCAL` a la carpeta que contiene `processed/v1/...` y dejar la lectura GCP desactivada.
5. Seleccionar `DISPOSITIVO_VISION = 'cuda'` sólo si el runtime tiene GPU CUDA. En CPU también funciona, más lentamente. No se provisionan recursos ni se cambia automáticamente el plan de Colab. Mantener `LOTE_VISION = 8`; reducirlo si falta memoria.
6. Ejecutar la preparación. Verifica el SHA de cada FITS contra el checkpoint, valida bandas y máscara, calcula representaciones y almacena caché local. Muestra progreso cada 100 objetos. La caché depende de los hashes de imagen, pesos, versiones y receta. Debe conservarse para reanudar tras cambiar runtime.
7. Activar `ENTRENAR = True` y ejecutar la comparación. Se recalcula el protocolo común de ocho modelos, con las mismas filas/folds. Se ajustan los dos mejores por AP, aunque no sean CNN/ViT. No se mezclan resultados de otra ejecución con distintas filas o particiones.
8. Ejecutar gráficas y tablas. Revisar advertencias y limitaciones, y guardar los resultados. La exportación GCP mantiene su control separado.

No basta con ejecutar la celda de tablas de una sesión anterior: esa sesión sólo contiene los seis modelos originales. Para incluir las redes se necesita preparar las imágenes y ejecutar la nueva comparación. La búsqueda de clasificación no reanuda ensayos parciales; la extracción de representaciones sí reutiliza caché verificada.

## Interpretación y coste

La normalización de entrada usa percentiles por imagen/banda sobre `NORMALIZED`, aplica la máscara, redimensiona todo el campo a 224×224 y normaliza con valores ImageNet. No transforma grz en RGB físico ni conserva fotometría absoluta. Se evita el recorte central para conservar anillos externos. Este cambio de dominio puede limitar la transferencia, especialmente para anillos pequeños.

La tabla de CV mide ajuste e inferencia de la cabeza sobre representaciones cacheadas, no tiempo completo FITS→predicción. El tiempo del extractor se muestra aparte y queda en `vision_provenance`; sólo mide objetos no cacheados en esa ejecución. No presentar un coste de caché como si fuera inferencia de imágenes nuevas.

Un bundle ganador CNN/ViT conserva cabeza, columnas, umbral, receta, versiones y hashes de pesos. Para inferencia sobre un FITS nuevo se requiere el mismo extractor; `predict_vision_fits` está incluido en el notebook y `modelado/vision.py`. Antes de usarlo, cargar backbones con `load_vision_backbones` y verificar que sus hashes coincidan con los guardados. No introducir 84 características tabulares a un clasificador que espera una representación neuronal.

El test anterior ya fue inspeccionado. La nueva evaluación sobre esas mismas galaxias es retrospectiva, no confirmación ciega. No usar sus resultados para elegir algoritmos ni parámetros. Un resultado confirmatorio requiere datos externos nunca inspeccionados; una semilla nueva sobre las mismas galaxias no borra la inspección previa.

## Avance 5

Comparar el mejor modelo individual con ensambles utilizando validación para pesos/selección y predicciones OOF para stacking. Documentar AP, sensibilidad, F1, incertidumbre y coste. Si no mejoran, reportarlo y mantener el modelo individual. Esta entrega no ejecuta ni da por supuesto ese beneficio.

## Fuentes técnicas

- ResNet-18: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html
- ViT-B/16: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.vit_b_16.html

## Validación local

Se probaron los forwards de ResNet-18 y ViT-B/16 con pesos aleatorios e imágenes sintéticas; no se descargaron pesos preentrenados. Las pruebas también cubren formato FITS, bandas, máscara, asociación por ID, caché y checksum, permisos de descarga, separación de entradas tabulares/neuronales y selección/ajuste entre ocho modelos. Es validación funcional, no de desempeño astronómico.
