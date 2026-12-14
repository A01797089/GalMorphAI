# Validación local — catálogo completo

Fecha: 16 de octubre de 2026. Resultado: **36 pruebas aprobadas**, validación formal nbformat y análisis sintáctico de todas las celdas. Se ejecutó el código incrustado en `01_preprocesamiento_catalogo_completo.ipynb`, no una implementación alternativa.

Cobertura:

- Regresión 1.0.1: FITS sintético con matriz CD incompleta reproduce realmente `cdfix Success`; se aprueba y registra el aviso informativo sólo tras validar WCS.
- Centro incorrecto, exceso de NaN y advertencia desconocida siguen bloqueando la aprobación.
- Validación concurrente de doce FITS: avisos asociados consistentemente a cada objeto.
- Migración: misma ruta raw, nuevo namespace de resultados, cero descargas cuando existe original, manifiesto antiguo intacto y rechazo de aprobación antigua.

- Conexión GCP simulada: generación/checksum del catálogo, región incorrecta, CSV ausente, permisos de sólo lectura, mensajes 403 y autorización/ruta de ejecución.

- Dry-run con 8,527 filas sintéticas: 86 lotes de 100, sin llamadas de almacenamiento ni HTTP.
- Autorizaciones de fase, aprobación inicial y rechazo al cambiar el lote aprobado.
- Preservación de seis etiquetas, duplicados conservados y rechazo de conflictos, coordenadas inválidas y recuento incorrecto.
- FITS sintéticos reales: bandas, WCS/escala, NaN, máscara, normalización, checksums y rechazo de corrupción.
- Detección de planos sin señal y exceso de NaN; no generar derivados aprobados en esos casos.
- Reanudación sin descargar de nuevo; recuperación tras raw persistido y tras derivado previo al commit, incluso con tiempo distinto en cabeceras.
- Errores persistentes/reintentables, manifiestos y reportes de todas las filas; detección de producto corrupto.
- HTTP simulado: 429 → 503 → 200, pausa global, Retry-After numérico/fecha y 404 sin reintento.
- GCS simulado: precondición de creación exclusiva, reutilización idéntica y rechazo de contenido diferente.
- Controles de entrega ejecutados con valores predeterminados: sin autenticación, lectura ni procesamiento remoto.

Entorno temporal local: Python 3.13; versiones exactas en `catalogo_completo/requirements_validacion.txt`. Salida reproducible en `catalogo_completo/resultado_pruebas.txt`. Ejecutar `python catalogo_completo/validar_entrega.py` con esas dependencias para repetir.

No se consultó el bucket, no se descargó el CSV privado, no se solicitaron imágenes reales ni se escribió en GCP. Se instalaron bibliotecas en un entorno temporal local para las pruebas. Las pruebas de HTTP/GCS usan mocks y no certifican permisos, conectividad ni las respuestas actuales del servicio. La validación científica y el acceso real requieren ejecutar el primer lote autorizado en Colab.

La ausencia de cobertura se informa como sospecha basada en señal: confirmar con mapas de cobertura/invvar/nexp o inspección. Las etiquetas mantienen semántica desconocida. El notebook no presenta resultados sintéticos como datos reales y se entrega sin salidas de ejecución.

## Corrección de catálogo 1.0.2

Se aceptan representaciones exactas equivalentes de los seis códigos (por ejemplo, `0.0` y `0`), preservando `etiqueta_original`. No se redondean fracciones ni se infiere semántica binaria. Se probaron etiquetas decimales, configuración numérica, duplicados equivalentes y diagnóstico explícito de errores. El CSV local de referencia tiene 8,528 filas con etiquetas decimales; no se asume idéntico al CSV limpio privado de 8,527 filas. El requisito de 8,527 para ejecución real permanece activo.
