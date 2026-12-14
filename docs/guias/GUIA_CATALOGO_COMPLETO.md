# GalMorphAI: catálogo completo

El entregable es `01_preprocesamiento_catalogo_completo.ipynb`. Es autónomo: basta subirlo a Google Colab mediante **Archivo → Subir notebook**. No requiere cargar la carpeta de pruebas. Mantener los notebooks piloto como referencia.

## Recuperar tus descargas con la versión 1.0.2

1. Detener la ejecución antigua en Colab y subir el notebook actualizado. Ejecutar sus definiciones y pruebas.
2. Conservar proyecto, bucket, catálogo, capa, bandas, tamaño y escala. Conectar en **7B**: aparece un nuevo identificador de procesamiento, pero la misma ruta raw. No cambiar manualmente la versión a 1.0.0.
3. Ejecutar **8A** para reevaluar el primer lote. Reutiliza originales existentes; sólo descarga si falta el original.
4. En **8B**, dejar `CLAVE_APROBACION_GUARDADA` vacía, marcar la revisión después de comprobar resultados y guardar la **nueva clave**. La anterior no es válida para esta versión.
5. Activar **9A**. Reevalúa originales existentes, genera nuevos derivados/manifiestos y descarga los faltantes. Los 11 HTTP 500 se reintentan cuando se recorren sus filas; si persisten, quedan registrados como errores. No se garantiza que el servicio los resuelva.

No se borran ni reemplazan originales o manifiestos anteriores. La versión cambia la ruta de metadatos y productos, no la de originales. La recuperación implica lecturas/escrituras GCS y puede generar costos. Detener tras un checkpoint permite reanudar con la nueva clave. Los reportes de la nueva versión vuelven a empezar desde sus propios resultados; los originales anteriores siguen disponibles.

La advertencia exacta `FITSFixedWarning: cdfix … Success` se registra como informativa después de validar WCS. Otras advertencias y los controles de NaN, señal, bandas, centro y escala siguen activos. La validación está protegida contra captura cruzada de advertencias entre trabajadores.

## Ruta de ejecución

1. Subir el notebook a Google Colab y ejecutar las secciones 1–6: definiciones y **36 pruebas locales**. No conectan GCP; sólo la instalación de bibliotecas usa Internet.
2. En **7A**, el proyecto, bucket y catálogo ya están configurados. Elegir `Colab` para autenticar tu cuenta de Google, o `ADC` para un runtime GCP con credenciales de aplicación. Ajustar lote (100), concurrencia (2), intervalo global HTTP (1 s) e intentos (5), si hace falta.
3. En **7B**, marcar `CONECTAR_GCP` y ejecutar. Esto autoriza autenticar y leer el catálogo real, pero todavía no descarga galaxias. Se comprueban región, permisos, generación/checksum y las 8,527 filas. Revisar el plan mostrado. No se crean recursos ni se cambian permisos.
4. En **8A**, marcar `DESCARGAR_PRIMER_LOTE` y ejecutar para autorizar la descarga y almacenamiento del primer lote. Los FITS originales y derivados se guardan automáticamente en GCS. Se imprimen rutas de reportes, originales y productos.
5. Revisar errores, cobertura, etiquetas, tamaños y muestras de imágenes. Resolver errores técnicos. Los casos QC para revisión conservan el original sin derivado aprobado. El lote sigue el orden del CSV y no garantiza representar las seis etiquetas.
6. En **8B**, marcar `REVISE_EL_LOTE`, ejecutar y guardar la clave de aprobación impresa. Esta acción registra tu revisión; no descarga el resto.
7. En **9A**, marcar `DESCARGAR_CATALOGO_COMPLETO` y ejecutar para autorizar las descargas restantes. Requiere la aprobación del primer lote. No hay que copiar manualmente identificadores ni textos de autorización.
8. Para reanudar tras desconexión: repetir definiciones, configuración y conexión con el mismo catálogo/ciencia; pegar la clave en `CLAVE_APROBACION_GUARDADA` de 8B y ejecutar sin marcar otra revisión; activar 9A. Los completados se verifican y se omiten; los errores se reintentan. Usar un coordinador por pipeline.

Los formularios se entregan desactivados. Las variables de acción vuelven a `False` al terminar cada intento, aunque una nueva ejecución de la celda puede restablecer el valor que siga marcado en su formulario: revisar las casillas antes de «Ejecutar todas».

Para simular con un CSV local, indicar `CATALOGO_LOCAL` en 7A y dejar desconectado 7B. Para GCP, la cuenta necesita `storage.buckets.get`, `storage.objects.get` y `storage.objects.create` en el destino. La comprobación IAM no escribe un objeto de prueba ni garantiza políticas condicionales. No se necesitan claves privadas incrustadas en el notebook.

**Dónde se ejecuta:** Colab estándar descarga las imágenes y las sube a GCS; no lanza un trabajo dentro del proyecto. Para usar cómputo GCP, abrir el mismo notebook en un runtime GCP ya configurado y seleccionar `ADC`. No se provisionan máquinas automáticamente.

## Dónde quedan los resultados

- Originales sin modificar: `gs://galmorphai-science/raw/legacy_surveys/full/<config_solicitud>/<objeto_id>.fits`.
- Derivados: `gs://galmorphai-science/processed/v1/<pipeline_id>/<objeto_id>.fits`.
- Configuración, copia exacta de catálogo, eventos por galaxia, manifiestos y reportes: `gs://galmorphai-science/metadata/legacy_surveys/full/<pipeline_id>/`.
- Logs locales de contingencia: `/content/galmorphai_full_logs/`; Colab es temporal, los logs que no llegaron a GCS deben conservarse manualmente.

Los reportes incluyen las 8,527 filas, aunque haya coordenadas duplicadas. Cada fila conserva su etiqueta exacta y sus campos originales. El FITS derivado contiene imagen float32, máscara y versión normalizada con asinh/MAD. Usar la imagen científica para fotometría; no medir flujos en NORMALIZED. Los ceros no bastan para demostrar ausencia de cobertura: confirmar casos sospechosos con invvar/nexp o inspección.

La configuración se recuperó de `01_preprocesamiento_corregido.ipynb`: `ls-dr10`, grz, 256² y 0.262″/píxel. No se ha supuesto acceso a originales del piloto en GCS ni se han copiado. El hash del piloto está en `catalogo_completo/provenance_entrega.json`.

## Recursos

Estimación para 8,527 objetos únicos: raw float32 6.24 GiB, derivados 14.05 GiB de payload. Reservar aproximadamente **22–26 GiB** con cabeceras, eventos y checkpoints; excluye piloto y futuras versiones. A 512², el payload se cuadruplica. Extrapolar los tamaños reales del primer lote; originales float64 u otra estructura cambian las cifras.

El mínimo teórico a un inicio por segundo es 2.37 horas; latencia, reintentos y lecturas de integridad lo aumentan. Hay operaciones GCS por objeto, verificaciones por lectura y reconstrucción al reanudar; no es una estimación monetaria. La región se comprueba antes de procesar. No se accedió a GCP durante la entrega.

## Pruebas y mantenimiento

`catalogo_completo/validar_entrega.py` valida nbformat, sintaxis y ejecuta las pruebas incrustadas en el notebook. `requirements_validacion.txt` registra versiones exactas del entorno de prueba; Colab instala rangos compatibles y registra sus propias versiones en provenance.

Los archivos `pipeline.py`, `gcp.py`, `pruebas.py` y `crear_notebook.py` permiten mantener y regenerar el notebook. Después de editarlo directamente en Colab, no regenerarlo desde esas fuentes antiguas sin sincronizarlas. Cambiar la versión científica al alterar algoritmos para producir un namespace nuevo; nunca borrar ni sobrescribir para resolver conflictos.

## Corrección de catálogo 1.0.2

Se aceptan representaciones exactas equivalentes de los seis códigos (por ejemplo, `0.0` y `0`), preservando `etiqueta_original`. No se redondean fracciones ni se infiere semántica binaria. Se probaron etiquetas decimales, configuración numérica, duplicados equivalentes y diagnóstico explícito de errores. El CSV local de referencia tiene 8,528 filas con etiquetas decimales; no se asume idéntico al CSV limpio privado de 8,527 filas. El requisito de 8,527 para ejecución real permanece activo.
