import json,ast
from pathlib import Path
root=Path(__file__).resolve().parent.parent
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s,tag):cells.append(dict(cell_type='code',metadata={'tags':[tag]},source=s.splitlines(True),execution_count=None,outputs=[]))
md('''# GalMorphAI · 02 Feature engineering
**Notebook editable para Colab · extracción exploratoria v1.0.0 · 17 de octubre de 2026**

Siguiente etapa después de `01_preprocesamiento_catalogo_completo.ipynb`. Produce descriptores de imagen por banda y una tabla auditable de las 8,527 filas. Parte únicamente de FITS derivados con estado `aprobado` en un checkpoint del preprocesamiento.

**Abrir o ejecutar todas las celdas con los valores de entrega no accede a GCP.** Sólo instala bibliotecas y ejecuta pruebas/demostración sintéticas. Lectura y extracción requieren activar sus casillas; subir resultados requiere una casilla adicional. No se ejecuta Legacy Surveys, no se altera raw/processed ni se interfiere con el reintento de 9A.

Se ha confirmado previamente un checkpoint con 8,504 aprobadas y 23 errores. Seleccionar el checkpoint completo de la **nueva ejecución** cuando finalice el reintento para incluir las recuperadas. El checkpoint de errores por sí solo no sirve.

Las etiquetas `0, 2, 4, 8, 12, 16` y sus representaciones decimales se conservan exactamente. No se interpreta su significado ni se construye un objetivo binario.
''')
code('''import subprocess,sys
subprocess.check_call([sys.executable,'-m','pip','install','-q',
    'numpy>=1.26,<3','pandas>=2.2,<3','astropy>=6,<8',
    'google-cloud-storage>=2.18,<4','matplotlib>=3.8,<4'])
''','setup')
md('''## 1. Método y límites científicos
Se reutilizan las ideas de perfiles radiales y asimetría del notebook histórico `GalMorphAI/fe/RingGalaxiesAnalysis/feature_engineering/feature_engineering.ipynb`; se reemplazan la asociación por nombres, la conversión binaria y la dependencia de RGB estirado por lectura de productos aprobados, máscara explícita y trazabilidad por hashes.

Se mide **PRIMARY**, no la extensión NORMALIZED: el escalamiento por banda de esta última no conserva flujos. El fondo exploratorio es la mediana de una franja exterior de anchura 8% del lado, con ruido aproximado `1.4826 × MAD`. Apertura circular fija de radio `0.45 × lado`, centrada en el recorte; no hay segmentación ni separación de fuentes vecinas.

Las métricas usan señal positiva `max(PRIMARY − fondo, 0)` dentro de la apertura, excepto perfiles y suma firmada. El recorte de negativos introduce sesgo de ruido; se registra señal débil y posible contaminación/truncamiento. No se infiere ausencia o presencia de anillos/barras a partir de un único descriptor.

Estos son **descriptores exploratorios de apertura fija**, no medidas CAS/Statmorph equivalentes ni fotometría calibrada. No hay corrección PSF, extinción, inclinación, escala física, optimización del centro ni sustracción de asimetría del cielo. Una estrella vecina puede sesgar métricas. Antes del modelado se requiere revisión visual del primer lote y de los casos señalados.

Referencias metodológicas: [Statmorph: métricas y necesidad de segmentación](https://statmorph.readthedocs.io/en/latest/overview.html), [tutorial de Statmorph](https://statmorph.readthedocs.io/en/latest/notebooks/tutorial.html), [archivos Legacy Surveys DR10](https://www.legacysurvey.org/dr10/files/). No se aplican unidades fotométricas si BUNIT no las declara.
''')
code((root/'feature_engineering/core.py').read_text(),'core')
md('''## 2. Diccionario de características
Se extraen **105 valores por objeto: 35 por banda g/r/z**. Los prefijos son `g_`, `r_`, `z_`.

| Sufijo | Definición / unidad |
|---|---|
| background, noise_border | Mediana y 1.4826 MAD en el borde; unidades de PRIMARY |
| valid_fraction | Fracción de píxeles válidos en apertura |
| signed_sum, positive_sum | Suma tras fondo, firmada o truncada a ≥0; no llamarla flujo calibrado |
| p99 | Percentil 99 de PRIMARY válido en apertura |
| signal_noise_proxy | Suma firmada / (ruido_borde × √N); aproximación sin corregir ruido correlacionado |
| r20/r50/r80_over_R | Radio que encierra 20/50/80% de señal positiva dividido por R |
| concentration_fixed | 5 log10(r80/r20); apertura fija |
| gini_fixed | Desigualdad de señal positiva entre píxeles válidos de apertura; no segmentado |
| asymmetry_fixed | suma absoluta I−rot180(I) / suma I sobre pares válidos; centro fijo, sin corrección de cielo |
| axis_ratio_moments | √(autovalor menor/mayor) de momentos positivos centrados en centroide |
| centroid_offset_over_R | Distancia del centroide positivo al centro del recorte, dividida por R |
| inner_fraction | Fracción de señal positiva dentro de 0.2R |
| outer_edge_fraction | Fracción en 0.85R–R; indicador de truncamiento/contaminación |
| radial_peak_over_R | Radio del máximo perfil medio fuera de los dos primeros bins, dividido por R |
| radial_peak_contrast | (Máximo exterior − media de dos bins centrales)/máximo absoluto del perfil |
| radial_00_relative … radial_15_relative | Perfil de 16 anillos equiespaciados, tras fondo, dividido por su máximo absoluto |

No se reemplazan descriptores indefinidos por cero: quedan como nulos. Los resultados con alertas se marcan `revisar_features`; un fallo de integridad/extracción queda `error_features`. `extraido` significa controles básicos superados, no validación científica definitiva.

Se excluyen de la lista inicial de candidatos los IDs, etiquetas, coordenadas, campos originales y estados operativos. Se conservan estadísticas de brillo/ruido para auditoría pero no se recomiendan automáticamente como predictores. No hay imputación, selección por etiquetas, PCA, normalización global ni entrenamiento. Esas operaciones deben ajustarse sólo en entrenamiento, con separación por objeto y análisis de sesgos de cobertura/posición.
''')
code((root/'feature_engineering/tests.py').read_text()+'\nfeature_tests()\n','tests')
md('''## 3. Demostración sintética
Una gaussiana, un anillo y una fuente asimétrica muestran cómo responden los perfiles. Son simulaciones, no resultados del catálogo ni validación de un detector de anillos. Las imágenes se crean sólo en memoria.
''')
code('''import matplotlib.pyplot as plt
cfg_demo=dict(FEATURE_CFG,size=64)
fig,axes=plt.subplots(2,3,figsize=(12,6))
for j,kind in enumerate(['gaussian','ring','asymmetric']):
    data=mock_fits(cfg_demo,kind)
    result=features_from_fits(data,cfg_demo)
    with fits.open(io.BytesIO(data)) as hdus:
        axes[0,j].imshow(hdus[0].data[1],origin='lower',cmap='magma')
    profile=result['perfiles']['r']
    axes[1,j].plot(profile['radius_over_R'],profile['mean_background_subtracted'])
    axes[0,j].set_title(kind+' · sintético')
    axes[1,j].set_xlabel('radio / R')
    axes[1,j].set_ylabel('Media r tras fondo')
plt.tight_layout();plt.show()
''','demo')
md('''## 4. Configurar la entrada
El valor inicial apunta al checkpoint auditado de 8,504 aprobadas. Mientras 9A reintenta, podemos preparar este notebook sin ejecutarlo en nube. Cuando termine, reemplazar `CHECKPOINT_GCS` por la ruta del nuevo checkpoint **completo**, no `-errores.json`.

Se leen configuración y catálogo inmutables del pipeline de origen y se comprueba su SHA-256. La lista de aprobados queda fijada al checkpoint seleccionado: si 9A incorpora imágenes después, no aparecen hasta cargar un checkpoint nuevo. La caché de características depende del checksum de cada FITS y la configuración de features, no del nombre del checkpoint, por lo que se puede ampliar sin repetir todo.
''')
code('''#@title Configuración de entrada y salida
PROYECTO = 'brave-server-511721-p7' #@param {type:"string"}
BUCKET = 'galmorphai-science' #@param {type:"string"}
CHECKPOINT_GCS = 'metadata/legacy_surveys/full/3b92cb48c2a042c0be14626d/ejecuciones/20261017T061453-57c4f72b169741c9b126cc7c3e8d3015/checkpoints/00085.json' #@param {type:"string"}
ENTORNO = 'Colab' #@param ["Colab", "ADC"]
LIMITE = 100 #@param {type:"integer"}
# LIMITE=0 significa todos los aprobados. Primero revisar un lote de 100.
LOTE_CHECKPOINT = 100 #@param {type:"integer"}
DIRECTORIO_LOCAL = str(Path.cwd()/'galmorphai_features')
CONFIG_FEATURES = dict(FEATURE_CFG)
''','controls')
code('''#@title Conectar GCP y mostrar plan (sin extraer imágenes)
CONECTAR_GCP = False #@param {type:"boolean"}
runner_features = None
if CONECTAR_GCP:
    import google.auth
    from google.cloud import storage
    if ENTORNO=='Colab':
        from google.colab import auth
        auth.authenticate_user(project_id=PROYECTO)
    credentials,_=google.auth.default()
    client=storage.Client(project=PROYECTO,credentials=credentials)
    bucket=client.get_bucket(BUCKET,timeout=120)
    if bucket.location.lower()!='us-central1':raise ValueError('Región de bucket inesperada')
    if CHECKPOINT_GCS.startswith('gs://'+BUCKET+'/'):
        CHECKPOINT_GCS=CHECKPOINT_GCS[len('gs://'+BUCKET+'/'):]
    source=FeatureStore(bucket)
    checkpoint_bytes=source.get(CHECKPOINT_GCS)
    if checkpoint_bytes is None:raise FileNotFoundError(CHECKPOINT_GCS)
    checkpoint=json.loads(checkpoint_bytes)
    pipeline_ids={r['pipeline'] for r in checkpoint['objetos'].values()}
    if len(pipeline_ids)!=1:raise ValueError('Pipeline de entrada ambiguo')
    source_pipeline=next(iter(pipeline_ids))
    base=f'metadata/legacy_surveys/full/{source_pipeline}/'
    input_cfg_bytes=source.get(base+'configuracion.json')
    catalog_bytes=source.get(base+'catalogo.csv')
    if input_cfg_bytes is None or catalog_bytes is None:raise FileNotFoundError('Falta configuración o catálogo inmutable')
    runner_features=FeatureRunner(source,checkpoint,catalog_bytes,json.loads(input_cfg_bytes),
        DIRECTORIO_LOCAL,CONFIG_FEATURES,
        source_provenance=dict(checkpoint_key=CHECKPOINT_GCS,checkpoint_sha256=fsha(checkpoint_bytes),
                               catalog_key=base+'catalogo.csv',input_cfg_sha256=fsha(input_cfg_bytes)))
    display(runner_features.plan(LIMITE))
else:
    print('Sin acceso GCP. Activar esta casilla sólo cuando se desee leer el checkpoint y catálogo.')
''','connect')
md('''## 5. Extraer características
`EJECUTAR_FEATURES` autoriza leer FITS de GCS. Por defecto, hasta 100 objetos y salidas locales; no se sobrescriben archivos. `GUARDAR_EN_GCP` autoriza además crear resultados en `features/v1/<feature_id>/`. Activarlo permite recuperar caché entre sesiones de Colab; de lo contrario hay que conservar los archivos locales antes de desconectarse.

Se procesan imágenes secuencialmente, con progreso cada 10 y checkpoint cada 100. No se hace un barrido inicial de todos los FITS. Cada entrada se contrasta con su SHA-256, tamaño, máscara, bandas, WCS y referencia al raw. Los errores se registran y no se guardan como caché terminal, de modo que pueden reintentarse.

Para procesar todo después de revisar el primer lote, poner `LIMITE=0` en configuración y volver a ejecutar esta celda con las autorizaciones deseadas. Si se cambia el checkpoint, volver a conectar; mantener configuración/bibliotecas conserva la caché compatible.
''')
code('''#@title Extraer (las dos autorizaciones son independientes)
EJECUTAR_FEATURES = False #@param {type:"boolean"}
GUARDAR_EN_GCP = False #@param {type:"boolean"}
if EJECUTAR_FEATURES:
    if runner_features is None:raise ValueError('Primero conectar y revisar el plan')
    tabla_features, directorio_ejecucion, resultados_features = runner_features.run(
        limit=LIMITE,authorized=True,persist=GUARDAR_EN_GCP,batch=LOTE_CHECKPOINT)
    display(tabla_features.estado_features.value_counts())
    display(tabla_features.head())
    print('Resultados locales:',directorio_ejecucion)
    if GUARDAR_EN_GCP:print('Resultados GCS:',f'gs://{BUCKET}/{runner_features.prefix}')
else:
    print('Extracción desactivada; no se han leído FITS ni creado resultados remotos.')
''','execute')
md('''## 6. Revisión visual de una muestra real
La visualización siguiente es opcional y hace lecturas GCS cuando se activa. Selecciona hasta tres objetos del lote ya extraído. Comprueba centro, contaminantes, tamaño de la galaxia respecto a la apertura y la forma del perfil; no aprobar un descriptor sólo porque su número sea finito.
''')
code('''#@title Visualizar hasta tres objetos del lote (lecturas GCS adicionales)
VER_MUESTRA = False #@param {type:"boolean"}
if VER_MUESTRA:
    if runner_features is None or 'resultados_features' not in globals():raise ValueError('Primero extraer el lote')
    chosen=[(oid,r) for oid,r in resultados_features.items() if r.get('perfiles')][:3]
    for oid,result in chosen:
        artifact=runner_features.inputs[oid]
        data=runner_features.store.get(artifact['key'])
        if data is None or fsha(data)!=artifact['sha256']:raise ValueError('FITS distinto del seleccionado')
        fig,axes=plt.subplots(1,4,figsize=(14,3))
        with fits.open(io.BytesIO(data)) as h:
            for i,b in enumerate('grz'):
                img=np.ma.masked_invalid(h[0].data[i]); finite=img.compressed()
                lo,hi=np.percentile(finite,[1,99])
                axes[i].imshow(img,origin='lower',cmap='gray',vmin=lo,vmax=hi)
                n=img.shape[0];axes[i].add_patch(plt.Circle(((n-1)/2,(n-1)/2),result['qc']['aperture_radius_px'],fill=False,color='cyan'))
                axes[i].set_title(b)
        for b in 'grz':
            profile=result['perfiles'][b]
            axes[3].plot(profile['radius_over_R'],profile['mean_background_subtracted'],label=b)
        axes[3].legend();axes[3].set_xlabel('radio / R')
        fig.suptitle(oid+' · '+result['estado']);plt.tight_layout();plt.show()
        print(result['qc']['avisos'])
else:
    print('Muestra real desactivada.')
''','preview')
md('''## 7. Entregables y paso hacia el modelado
Cada checkpoint de features incluye:
- CSV con las **8,527 filas**, etiqueta original, estado del preprocesamiento, estado de extracción, QC y 105 descriptores cuando existen.
- JSON con estadísticas por estado/etiqueta, faltantes, lista de candidatos y resultados por objeto, incluidos perfiles y provenance de fuentes.
- Provenance del run con configuración, versiones y hashes de catálogo/checkpoint.

`sin_imagen_aprobada` conserva las filas de las descargas fallidas; nunca se convierten en negativos. `pendiente_features` indica que se seleccionó sólo una parte del catálogo. `revisar_features` requiere inspección y decisión documentada; no se elimina silenciosamente. `error_features` es reintentable. Los códigos de etiqueta no participan en la extracción.

**Antes de Random Forest/XGBoost:** resolver/documentar la semántica de los seis códigos; definir objetivo supervisado; decidir tratamiento de QC y faltantes; separar por objeto (sin poner duplicados en train/test); evaluar sesgos por cobertura y tamaño angular. Ajustar imputación, escalamiento, selección o PCA sólo dentro de entrenamiento y validación. Este notebook no entrena ni entrega métricas de clasificación.

**Recursos:** cada derivado actual pesa ~1.79 MB; leer 8,504 requiere ~14.16 GiB de entrada, más relecturas de previews. El CSV de 105 descriptores será de decenas de MB; JSON por objeto y snapshots acumulados pueden ocupar cientos de MB. El tamaño exacto depende de nulos y textos. No se descargan raw nuevamente ni se retienen todos los FITS en RAM. Estimar duración con el lote de 100: incluye lecturas GCS, hashes y ordenación de píxeles.

**Persistencia:** resultados locales se pierden si se destruye el runtime; guardar el directorio o habilitar persistencia GCS. Los resultados remotos son creaciones exclusivas, sin borrado. Cambiar config/versiones científicas crea otro feature_id; actualizar sólo el checkpoint permite reutilizar features de FITS con el mismo SHA-256.
''')
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),colab=dict(name='02_feature_engineering.ipynb',provenance=[])),cells=cells)
for i,c in enumerate(cells):
 c['id']=f'gm-fe-{i:03d}'
 if c['cell_type']=='code':ast.parse(''.join(c['source']))
(root/'02_feature_engineering.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
print('Notebook 02 creado:',len(cells),'celdas')
