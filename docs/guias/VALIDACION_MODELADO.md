# Validación de modelado — versión 2.0.0

Fecha: 25 de octubre de 2026.

Se validó la estructura nbformat, la sintaxis y la ejecución de las celdas por defecto de `03_modelado.ipynb`. Las 13 pruebas finalizaron correctamente, incluida una ejecución sintética completa con seis algoritmos, selección de dos y ajuste reducido (dos configuraciones por finalista, tres folds). El registro está en `modelado/pruebas_resultado.txt`.

Las pruebas verifican etiquetas y conservación del original, exclusión de etiquetas como predictores, bloqueo de extracción incompleta, control de calidad, consistencia CSV/JSON, separación por objeto y duplicados, imputación aprendida sólo de entrenamiento, seis clases de estimadores distintas sin sklearn.ensemble, validez de 24 configuraciones de cada espacio de búsqueda, selección del umbral, tablas de seis modelos y dos finalistas, orden por AP, conservación de baseline, exportación/lectura del modelo y checksums.

Durante el experimento sintético, una comprobación interceptó cada evaluación de candidatos y confirmó que todas recibían exclusivamente las filas de entrenamiento, nunca las de test. La búsqueda de producción de 24 configuraciones por finalista no se ejecutó sobre el catálogo real. Las métricas sintéticas no describen rendimiento científico.

La última celda es Markdown y contiene la declaración IA basada en el ejemplo del usuario. Los tres integrantes proceden de DatosGenerales.38.docx; las contribuciones individuales y revisiones humanas específicas quedan señaladas para confirmación porque no aparecen en ese documento.

No se accedió a GCP ni se ejecutó entrenamiento real. Lectura, entrenamiento y exportación permanecen desactivados. La versión anterior del notebook se conserva en modelado/respaldo_v1/03_modelado.ipynb. El entorno de prueba fue temporal, sin modificar bibliotecas del sistema; versiones en modelado/requirements_validacion.txt. El registro incluye un aviso del entorno macOS al detectar núcleos físicos, sin afectar el resultado de las pruebas.

La validación local no garantiza una calificación ni sustituye ejecutar y revisar las salidas reales en Colab. El alcance científico continúa siendo detección binaria de anillos, preservando códigos originales.

## Ampliación CNN/ViT — versión 2.1.0

Se mantienen las 13 pruebas de modelado y se agregan 8 pruebas de visión en `modelado/tests_vision.py`; todas aprobaron. Se verificaron forwards reales de ResNet-18 y ViT-B/16 con pesos aleatorios, entrada sintética FITS, formato grz, lectura NORMALIZED/MASK, tensor 224×224, rechazo de bandas incorrectas, asociación exacta por ID, caché/checksums, bloqueo de descarga no autorizada, persistencia de cabeza y comparación de ocho modelos con selección/ajuste de dos.

En la prueba de integración se construyeron representaciones artificialmente predictivas para forzar selección de las cabezas CNN/ViT y cubrir esa ruta. Su AP sintética no tiene significado científico. No se descargaron pesos preentrenados ni imágenes; no hubo acceso a GCP ni entrenamiento con galaxias reales. La instalación de bibliotecas se limitó al entorno temporal de validación.

La libreta contiene 23 celdas y conserva la declaración IA como última celda Markdown. La sección opcional 3B instala/carga herramientas de visión únicamente al activarse; el notebook con controles por defecto pasa validación sin iniciar esa preparación. La implementación ajusta sólo cabezas lineales sobre extractores congelados, no todas las capas. Test ya inspeccionado se marca explícitamente para interpretación retrospectiva. El rendimiento de la transferencia de aprendizaje y su coste real en Colab siguen pendientes de ejecución del usuario.
