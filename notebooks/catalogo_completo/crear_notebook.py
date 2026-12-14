import json, ast, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent.parent
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s,tag=None): cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={'tags':[tag]} if tag else {},source=s.splitlines(True)))
md('''# GalMorphAI · Preprocesamiento del catálogo completo
**8,527 filas · Google Colab · versión 1.0.2 · documentación en español**

Este notebook es autónomo y editable: no necesita archivos `.py` adicionales. Reutiliza la configuración de `01_preprocesamiento_corregido.ipynb` disponible en el proyecto; la confirmación del piloto proviene del usuario, no de una nueva ejecución en nube.

**Estado de entrega: simulación.** «Ejecutar todas» instala dependencias y ejecuta pruebas sintéticas, pero no autentica, consulta GCS, descarga galaxias ni escribe en la nube. Cada fase real exige autorización explícita adicional en las celdas indicadas.

Proyecto `brave-server-511721-p7`; bucket `gs://galmorphai-science/`, región esperada `us-central1`; catálogo `metadata/catalogs/dataset_ring_clean.csv`.

Las etiquetas de anillos **0, 2, 4, 8, 12, 16** se conservan como texto exacto. Su significado no está documentado: no se convierten a binario, no se decodifican como bits, no se interpretan como clases ordenadas.
''')
code('''# Instalación de bibliotecas en el runtime Colab; no accede a GCP.
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'numpy>=1.26,<3', 'pandas>=2.2,<3', 'astropy>=6,<8',
    'requests>=2.32,<3', 'google-cloud-storage>=2.18,<4'])
''','setup')
md('''## Recuperación de la ejecución anterior (corrección 1.0.2)
Se corrigió además la validación del CSV: `0`, `0.0` y `0.00` se reconocen como el mismo código exacto, conservando el texto original. Lo mismo aplica a los otros cinco códigos. No se redondean fracciones, no se binarizan etiquetas y no se aceptan códigos nuevos. Los errores de catálogo muestran causas y ejemplos.

Se corrigió la clasificación de `cdfix … Success`: se registra como información sólo si la WCS supera los controles de centro, escala y coordenadas. No se silencian otras advertencias. La validación se serializa entre trabajadores para evitar mezclar advertencias.

**Detener el notebook antiguo antes de usar éste.** Ejecutar las definiciones nuevas y conectar en 7B. La versión 1.0.2 crea un identificador nuevo para manifiestos y derivados, conservando intactos los anteriores. La ruta de originales no cambia si se conservan capa/bandas/tamaño/escala/endpoint: todos los FITS ya guardados se leen desde GCS y se vuelven a validar, sin solicitarlos otra vez a Legacy Surveys.

Ejecutar 8A para reevaluar el primer lote, revisar su reporte y registrar **una aprobación nueva** en 8B. Dejar `CLAVE_APROBACION_GUARDADA` vacía: la clave anterior pertenece al procesamiento antiguo. Luego activar 9A. Se reprocesan originales existentes, se reintentan descargas sin original (incluidos los 11 HTTP 500) y se descargan los pendientes. Si el servidor sigue fallando, se conservan los errores para otro intento; no se cambia de survey/capa silenciosamente.

La recuperación lee GCS y escribe nuevos derivados/manifiestos; puede generar costos aunque no repita las descargas de imágenes. Todas las casillas se entregan desactivadas. Si se interrumpe la versión nueva, reanudar con su nueva clave de aprobación. No borrar ningún checkpoint para forzar la recuperación.

## 1. Configuración y validación del catálogo
Se recuperan capa `ls-dr10`, `grz`, 256 píxeles y 0.262″/píxel del piloto (campo ≈67.1″). No se supone que este campo cubra toda galaxia: revisar tamaños angulares y representatividad del primer lote.

El catálogo debe tener exactamente 8,527 filas válidas. Se rechazan coordenadas inválidas, etiquetas no documentadas y conflictos de etiqueta para coordenadas idénticas. Las filas duplicadas se preservan en el reporte y comparten artefactos por coordenadas. `indice_fila` es la posición de registro desde cero, no el número de línea física del CSV.
''')
src=(root/'catalogo_completo/pipeline.py').read_text()
# Dividir por bloques completos para facilitar edición en Colab.
markers=['class GCSStore:', 'class Limiter:', 'def validar_y_preprocesar(', 'class Pipeline:']
starts=[0]+[src.index(m) for m in markers]+[len(src)]
notes=[
'''## 2. Almacenamiento inmutable
Todas las escrituras usan `if_generation_match=0`: creación exclusiva. SHA-256 propio y lectura con CRC32C verifican contenido; un conflicto se detiene y conserva datos. No hay llamadas de borrado. Los originales se almacenan sin modificar bajo `raw/legacy_surveys/full/<config_solicitud>/`; productos bajo `processed/v1/<pipeline>/`. Cambiar ciencia o catálogo crea otro namespace.

El adaptador desactiva la comprobación automática durante subida para impedir el borrado correctivo que puede intentar el SDK en una transferencia resumable corrupta. Inmediatamente verifica mediante lectura CRC32C y SHA-256; los fallos se conservan para revisión. Esto añade lecturas y transferencia al costo.
''',
'''## 3. Descarga conservadora
Dos trabajadores por defecto, máximo cuatro; un limitador compartido permite como máximo un inicio HTTP por segundo. Hasta cinco intentos, backoff exponencial con jitter y `Retry-After` en segundos o fecha. 429, 408 y 5xx se reintentan; otros 4xx se registran sin insistir. Timeout 15/120 s y máximo 25 MiB por respuesta. No interpretar HTTP 404 o HTML como ausencia astronómica de cobertura.
''',
'''## 4. FITS, WCS y preprocesamiento
Se exige un cubo `3 × 256 × 256`, bandas confirmadas por `BAND0..2`, WCS celeste, centro dentro de 2″ y escala dentro de 5%. Se comprueban los checksums FITS si existen, NaN/Inf, ceros y dispersión por banda.

Un plano vacío o totalmente cero se marca `posible_sin_cobertura`; excesos de NaN (>5%), ceros (>50%), señal constante o MAD nulo se marcan para revisión. **Es una heurística**: el FITS de intensidad no proporciona una máscara definitiva de cobertura. Para confirmarla hacen falta mapas invvar/nexp o inspección. No se inventa cobertura ni se generan derivados aprobados de estos casos.

El producto aprobado contiene: PRIMARY float32 conservando NaN, unidades y WCS; MASK (bit 0 no finito, bit 1 cero, que no implica invalidez); NORMALIZED adimensional mediante asinh y MAD por banda, sin clipping. Los no finitos se representan por cero sólo en NORMALIZED y deben excluirse con MASK. Medianas/MAD se guardan en cabeceras. No se cambia tamaño, resta fondo ni calibra fotometría. NORMALIZED es para exploración/ML, no medición de flujo ni preservación de colores fotométricos.
''',
'''## 5. Lotes, manifiestos y recuperación
Manifiesto inmutable por objeto en `metadata/legacy_surveys/full/<pipeline>/objetos/`; eventos de cada intento, errores y provenance, catálogo exacto y configuración. Cada lote produce checkpoint JSON, CSV de **todas** las filas y registro de errores; las no procesadas quedan pendientes. Versiones de bibliotecas y generación/hash del catálogo permiten auditar la ejecución.

Tras reiniciar Colab, repetir configuración y lectura del mismo catálogo: el identificador se reconstruye de forma determinista. Se verifican los artefactos de los manifiestos existentes; los completados se omiten, los errores se reintentan y un raw sin commit se reutiliza. Los casos `revisar` y `posible_sin_cobertura` son resultados terminales de QC, no errores de red; para cambiar criterios debe versionarse configuración. Los checkpoints son instantáneas; los manifiestos por objeto son la autoridad de recuperación.

Usar **un solo coordinador Colab por pipeline**. La creación exclusiva protege objetos ante carreras, pero no es una cola distribuida. Una interrupción puede dejar hasta dos tareas en curso y archivos huérfanos recuperables; no se borra ninguno. La reconstrucción verifica todos los productos y puede consumir tiempo/lecturas.
''']
for i in range(len(starts)-1):
    code(src[starts[i]:starts[i+1]],'core')
    if i<len(notes): md(notes[i])
code((root/'catalogo_completo/gcp.py').read_text(),'core')
md('''## 6. Pruebas locales sin credenciales
Se usan FITS/WCS reales sintéticos y simulaciones de HTTP/GCS. Ninguna prueba consulta Internet, descarga galaxias o accede a cuentas. Los datos sintéticos no se mezclan con el catálogo real.
''')
code((root/'catalogo_completo/pruebas.py').read_text()+'\nejecutar_pruebas()\n','tests')
md('''## 7. Conectar GCP y revisar el catálogo
**Recorrido:** conectar → primer lote → revisar resultados → aprobar → catálogo completo.
Las celdas siguientes tienen formularios de Colab: activar las casillas necesarias y ejecutar cada celda. No hay que copiar identificadores ni editar las funciones internas. Las casillas de descarga vuelven a `False` después de cada intento; al volver a ejecutar su celda, Colab puede restaurar el valor marcado en el formulario.

El runtime descarga Legacy Surveys y sube a Cloud Storage. Colab estándar no se ejecuta dentro de tu proyecto GCP: **GCP es el destino del almacenamiento**. Para ejecutar en un runtime GCP/Vertex AI Workbench o Colab Enterprise con credenciales de aplicación, seleccionar `ADC`. No se crean máquinas ni trabajos automáticamente.

La conexión comprueba bucket, región, permisos y generación/checksum del CSV. Requiere `storage.buckets.get`, `storage.objects.get` y, para descargar al bucket, `storage.objects.create`. Usa tu cuenta de Colab o la cuenta adjunta al runtime; no pegar claves privadas ni tokens. La comprobación IAM no escribe archivos y no garantiza acceso bajo todas las condiciones de IAM.

Para planificar sin nube, dejar desconectado y subir manualmente el CSV a Colab, indicando su ruta. Para comenzar la lectura real, activar `CONECTAR_GCP` constituye la autorización de esa operación; las descargas tienen sus propios controles abajo.
''')
code('''#@title 7A · Configuración del destino y límites
PROYECTO = 'brave-server-511721-p7' #@param {type:"string"}
BUCKET = 'galmorphai-science' #@param {type:"string"}
CATALOGO = 'metadata/catalogs/dataset_ring_clean.csv' #@param {type:"string"}
ENTORNO = 'Colab' #@param ["Colab", "ADC"]
LOTE = 100 #@param {type:"integer"}
CONCURRENCIA = 2 #@param {type:"integer"}
INTERVALO_HTTP = 1.0 #@param {type:"number"}
INTENTOS_HTTP = 5 #@param {type:"integer"}
CATALOGO_LOCAL = '' #@param {type:"string"}
CONFIG = dict(CIENCIA)
CONFIG['columnas'] = dict(CIENCIA['columnas'])
# Corregir aquí sólo si los nombres reales de las columnas difieren.
DIRECTORIO_LOGS = str(Path.cwd() / 'galmorphai_full_logs')
if INTERVALO_HTTP < 1 or not 1 <= INTENTOS_HTTP <= 8:
    raise ValueError('Intervalo mínimo 1 segundo; intentos entre 1 y 8.')
''','controls')
code('''#@title 7B · Autenticar, comprobar GCP y mostrar plan (sin descargar galaxias)
CONECTAR_GCP = False #@param {type:"boolean"}
pipeline = None
store = None
catalog_bytes = None
provenance = {}
diagnostico_gcp = {}
try:
    if CONECTAR_GCP:
        store, catalog_bytes, provenance, diagnostico_gcp = conectar_gcp(
            PROYECTO, BUCKET, CATALOGO, entorno=ENTORNO)
        display(diagnostico_gcp)
    elif CATALOGO_LOCAL:
        catalog_bytes = Path(CATALOGO_LOCAL).read_bytes()
        provenance = dict(origen_local=CATALOGO_LOCAL, sha256=sha(catalog_bytes))
    if catalog_bytes is not None:
        pipeline = Pipeline(store, CONFIG, catalog_bytes, provenance, DIRECTORIO_LOGS,
            batch_size=LOTE, workers=CONCURRENCIA,
            download=Downloader(CONFIG, Limiter(INTERVALO_HTTP), attempts=INTENTOS_HTTP))
        display(pipeline.run('dry-run'))
        print('Versión:', CONFIG['version'], '| originales reutilizados desde:', pipeline.raw)
        if globals().get('CLAVE_APROBACION') and not CLAVE_APROBACION.startswith(pipeline.meta+'aprobaciones/'):
            CLAVE_APROBACION = ''
            print('Clave de una versión anterior descartada en memoria; registrar nueva revisión en 8B.')
        print('Catálogo validado. Revisar distribución y continuar con el primer lote.')
    else:
        print('Sin conexión: activa CONECTAR_GCP para autenticar y leer el catálogo.')
finally:
    CONECTAR_GCP = False
''','read_catalog')
md('''## 8. Descargar el primer lote al bucket
Activar `DESCARGAR_PRIMER_LOTE` y ejecutar la celda autoriza descargar y guardar hasta 100 objetos únicos (o el tamaño configurado). Puede generar consumo de almacenamiento y operaciones GCS. Los originales y derivados se guardan automáticamente en los prefijos solicitados; no hace falta crear carpetas.

La ejecución imprime los enlaces `gs://` de reportes, originales y derivados. Revisar errores, etiquetas, cobertura y tamaños angulares. El primer lote sigue el orden del CSV: no es una muestra aleatoria representativa. Un estado de QC pendiente de revisión conserva el original y no genera derivado aprobado. Resolver errores de descarga antes de aprobar el lote.
''')
code('''#@title 8A · Descargar y procesar el primer lote
DESCARGAR_PRIMER_LOTE = False #@param {type:"boolean"}
try:
    salida = ejecutar_en_gcp(pipeline, 'inicial', DESCARGAR_PRIMER_LOTE)
    if salida is not None:
        reporte, estadisticas = salida
        display(reporte)
        display(estadisticas)
    else:
        print('Primer lote desactivado. Activa su casilla para iniciarlo.')
finally:
    DESCARGAR_PRIMER_LOTE = False
''','execute')
code('''#@title 8B · Registrar que revisé el primer lote y sus alertas
REVISE_EL_LOTE = False #@param {type:"boolean"}
# Al reanudar, pegar aquí la clave impresa en una sesión previa.
CLAVE_APROBACION_GUARDADA = '' #@param {type:"string"}
if CLAVE_APROBACION_GUARDADA:
    CLAVE_APROBACION = CLAVE_APROBACION_GUARDADA
elif 'CLAVE_APROBACION' not in globals():
    CLAVE_APROBACION = ''
try:
    if REVISE_EL_LOTE:
        if pipeline is None or store is None: raise ValueError('Primero conectar GCP.')
        CLAVE_APROBACION = pipeline.approve_initial(f'REVISE LOTE INICIAL {pipeline.id}')
        print('Guarda esta clave para reanudar:', CLAVE_APROBACION)
    else:
        print('Aprobación nueva no solicitada. Clave recuperada:', CLAVE_APROBACION or '(ninguna)')
finally:
    REVISE_EL_LOTE = False
''','approve')
md('''## 9. Descargar el catálogo completo y reanudar
Después de revisar el lote y registrar su aprobación, activar `DESCARGAR_CATALOGO_COMPLETO` autoriza la descarga completa. Se comprueba la aprobación persistente y se omiten productos terminados. Habrá hasta 86 lotes para 8,527 objetos únicos con tamaño de lote 100; las filas duplicadas comparten imagen.

**Para reanudar:** ejecutar definiciones, configuración y conexión con el mismo CSV y ciencia; pegar la clave guardada en 8B; ejecutar 8B sin marcar una nueva revisión; activar la descarga completa en 9A. No es necesario volver a descargar el primer lote. Los errores se reintentan; los estados QC terminales se conservan. No ejecutar dos coordinadores para el mismo pipeline.

Si aparece 403, revisar cuenta y permisos del bucket; si aparece 404, comprobar bucket/ruta del CSV. Ante corrupción o conflicto de contenido, conservar objetos e investigar, no borrar para desbloquear. El acceso real y las políticas de la cuenta sólo se validan al ejecutar estas celdas en tu sesión.
''')
code('''#@title 9A · Descargar y procesar las 8,527 filas (o reanudar)
DESCARGAR_CATALOGO_COMPLETO = False #@param {type:"boolean"}
try:
    salida = ejecutar_en_gcp(pipeline, 'completo', DESCARGAR_CATALOGO_COMPLETO,
                            globals().get('CLAVE_APROBACION', ''))
    if salida is not None:
        reporte, estadisticas = salida
        display(reporte)
        display(estadisticas)
    else:
        print('Descarga completa desactivada. Activa su casilla sólo cuando quieras iniciarla.')
finally:
    DESCARGAR_CATALOGO_COMPLETO = False
''','execute_full')
md('''## 10. Almacenamiento y tiempo estimados
Para 8,527 objetos únicos, 256² píxeles y 3 bandas float32:
- Raw: **6.24 GiB** de datos de imagen (0.75 MiB/objeto), más cabeceras/padding FITS.
- Derivado: dos cubos float32 y máscara uint8: **14.05 GiB**, más cabeceras/padding.
- Total aproximado **20.3 GiB** de payload; prever **22–26 GiB** con FITS, catálogo, eventos, manifiestos y checkpoints. No incluye el piloto ni versiones futuras. Sin compresión; resultados QC rechazados no generan derivados.
- A 512² se cuadruplica el volumen. Raw float64 o estructura distinta también cambia la estimación. Usar los bytes medidos en el primer lote para extrapolar; no asumir el tamaño real sin inspección.
- A un inicio por segundo, 8,527 descargas requieren al menos **2.37 horas** de inicios HTTP; latencia, 2 trabajadores, comprobaciones de GCS y reintentos pueden alargar mucho la sesión. Un Colab puede desconectarse antes; reanudar está previsto.

No es una cotización monetaria. Almacenamiento, operaciones, lecturas de integridad, salida de datos y runtime Colab dependen de la cuenta y tarifas. El notebook no conserva todo el catálogo FITS en RAM/disco local: trabaja con dos objetos en memoria y guarda logs locales; los reportes abarcan todas las filas.

## Referencias y límites de validación
- [Legacy Surveys: formato de cutouts y bandas](https://www.legacysurvey.org/svtips/)
- [GCS: creación con precondiciones](https://docs.cloud.google.com/storage/docs/samples/storage-upload-file)
- [Credenciales ADC](https://docs.cloud.google.com/docs/authentication/application-default-credentials)
- [Permisos del bucket](https://docs.cloud.google.com/python/docs/reference/storage/latest/google.cloud.storage.bucket.Bucket)
- [Cliente GCS: checksums y transferencias](https://docs.cloud.google.com/python/docs/reference/storage/latest/google.cloud.storage.blob.Blob)

La validación local demuestra comportamiento con datos sintéticos y mocks, no conectividad ni permisos reales. La disponibilidad de `ls-dr10`, estructura real del CSV/FITS, cobertura y permisos se comprueban únicamente durante lectura/lote inicial autorizados. Se reutiliza la configuración del piloto; no se supone acceso a sus archivos FITS en nube ni se copian automáticamente desde `pilot/`.
''')
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11'),colab=dict(name='01_preprocesamiento_catalogo_completo.ipynb',provenance=[])),cells=cells)
for i,c in enumerate(cells): c['id']=f'gm-full-{i:03d}'
(root/'01_preprocesamiento_catalogo_completo.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
print(len(cells),'celdas; notebook creado')
