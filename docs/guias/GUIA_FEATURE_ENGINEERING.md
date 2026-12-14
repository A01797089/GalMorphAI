# GalMorphAI: siguiente etapa

El archivo `02_feature_engineering.ipynb` es autónomo y editable en Colab. Puede prepararse mientras termina 9A, sin ejecutarlo contra GCP. No modifica el notebook de descargas ni sus datos.

## Cómo usarlo

1. Subir el notebook a Colab y ejecutar las definiciones, pruebas y demostración sintética. Con las casillas predeterminadas no se consulta ni modifica GCP.
2. Cuando termine 9A, copiar la ruta de su checkpoint completo más reciente en `CHECKPOINT_GCS`. El valor inicial apunta al checkpoint previamente auditado de 8,504 aprobadas y 23 errores. No usar el archivo `-errores.json`.
3. Activar `CONECTAR_GCP`. Se autentica, lee checkpoint/configuración/catálogo y muestra el plan; no extrae imágenes todavía.
4. Con `LIMITE=100`, activar `EJECUTAR_FEATURES`. Para persistir resultados y recuperar tras una desconexión, activar también `GUARDAR_EN_GCP`. La lectura y escritura pueden generar costos; las casillas son autorizaciones separadas.
5. Revisar el CSV, los estados de calidad y la muestra visual opcional. Los descriptores no prueban presencia de anillos o barras. Un objeto aprobado en preprocesamiento todavía puede necesitar revisión de sus features.
6. Cuando el primer lote sea adecuado, poner `LIMITE=0` y repetir extracción para todos los aprobados. Progreso cada diez objetos y checkpoint cada cien. La caché evita recalcular imágenes idénticas.
7. Si luego se recuperan más de las 23 galaxias faltantes, cambiar al checkpoint completo actualizado, reconectar y ejecutar. Las entradas con igual checksum y configuración pueden reutilizar la caché.

## Entregables

- CSV con las 8,527 filas y las etiquetas originales intactas; no se convierten a binario.
- 105 valores por imagen: 35 por banda grz. Incluyen perfil radial de 16 bins, concentración/asimetría de apertura fija, momentos de forma y estadísticas de fondo/señal.
- JSON de resultados, QC, nulos por columna, estados por etiqueta, candidatos iniciales de forma y provenance.
- Caché local o en `gs://galmorphai-science/features/v1/<feature_id>/`. No se sobrescriben resultados.

Las filas sin imagen aprobada permanecen en la tabla con `sin_imagen_aprobada`. Las no seleccionadas aún están `pendiente_features`; las alertas son `revisar_features` y las fallas técnicas `error_features`. Sólo `extraido` supera los controles básicos, sin reemplazar validación científica.

El procesamiento local se pierde si se destruye el runtime. Conservar el directorio de salida o autorizar persistencia GCS. El notebook imprime ambas rutas.

## Límites y siguiente decisión

La apertura es fija, centrada en el recorte, con fondo estimado en el borde. No realiza segmentación/deblending ni correcciones de PSF, extinción, inclinación o tamaño físico. Una galaxia grande, estrellas vecinas o estructura desplazada pueden sesgar las medidas. No equivale al sistema CAS/Statmorph estándar. No se calculan magnitudes ni colores calibrados cuando no hay unidad fotométrica declarada.

Se adaptaron las ideas del notebook histórico de features, pero no su conversión binaria ni el entrenamiento/selección global. Antes de entrenar Random Forest o XGBoost se necesita documentar el significado de los seis códigos y definir el objetivo. Imputación, selección y PCA se ajustarán sólo con entrenamiento, separando objetos y auditando sesgos de cobertura.

Leer 8,504 derivados requiere aproximadamente 14.16 GiB de datos; no se descargan los originales raw. Duración y costo dependen de la conexión y el runtime. Estimar con los primeros 100. Este entregable se probó localmente; no se ejecutó extracción real contra GCP.
