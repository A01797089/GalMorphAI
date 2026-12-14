import json,ast
from pathlib import Path
root=Path(__file__).resolve().parent.parent
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s,tag):cells.append(dict(cell_type='code',metadata={'tags':[tag]},source=s.splitlines(True),execution_count=None,outputs=[]))
md('''# GalMorphAI · 03 Modelado binario
**Random Forest y XGBoost · Google Colab editable · versión 1.0.0**

Objetivo acordado: detectar **sin anillo (0)** frente a **con anillo (2, 4, 8, 12, 16)**. La columna `etiqueta_original` se conserva; se agrega `target_binario` sin modificar los archivos de entrada. El modelo no clasifica barras ni distingue tipos en esta etapa.

| Código | Significado confirmado por el usuario |
|---:|---|
| 0 | Ninguno |
| 2 | Nuclear |
| 4 | Interno |
| 8 | Externo |
| 12 | Interno + externo |
| 16 | Parcial |

No son valores ordinales. No se inferirán combinaciones distintas. La definición fue proporcionada y aceptada el 17 de octubre de 2026.

**Prerrequisito:** terminar notebook 02 con `LIMITE=0`. El último checkpoint compartido en el chat sólo contiene 100 objetos extraídos (90 sin alertas y 10 para revisión); NO es suficiente para entrenar el modelo final. Este notebook rechaza entradas con `pendiente_features`.

Con los valores de entrega, «Ejecutar todas» instala bibliotecas y corre pruebas sintéticas pequeñas, pero no consulta GCP ni entrena con el catálogo. Lectura, entrenamiento real y exportación a GCP tienen controles separados.
''')
code('''import subprocess,sys
subprocess.check_call([sys.executable,'-m','pip','install','-q',
    'numpy>=1.26,<3','pandas>=2.2,<3','scikit-learn>=1.5,<2',
    'xgboost>=2.1,<4','joblib>=1.4,<2','matplotlib>=3.8,<4',
    'google-cloud-storage>=2.18,<4'])
''','setup')
md('''## 1. Protocolo de evaluación fijado antes de ver test
- Baseline con filas `extraido` y preprocesamiento `aprobado`. Excluir y reportar `revisar_features`, `error_features` y `sin_imagen_aprobada`; no convertir faltantes en negativos.
- 84 predictores de forma definidos explícitamente. No incluir etiquetas, IDs, coordenadas, fuente, QC o campos originales.
- Colapsar duplicados idénticos por objeto y rechazar contradicciones. Separar 80% entrenamiento / 20% test, estratificado por objetivo binario, semilla 42.
- Validación cruzada estratificada de cinco folds sólo dentro de entrenamiento. Imputación por mediana y ponderación de clases se ajustan en cada fold, sin usar test.
- Comparar dos configuraciones iniciales, sin búsqueda exhaustiva. Elegir por Average Precision (AP) media de validación. AP es un resumen de precision-recall, no exactamente el área trapezoidal.
- Elegir umbral por F1 de predicciones fuera del fold (OOF) del modelo seleccionado. Fijar modelo y umbral antes de evaluar test una sola vez.
- Reportar AP, ROC AUC, balanced accuracy, precisión, sensibilidad, F1, matriz de confusión y resultados por tipo original. Comparar AP con prevalencia positiva como referencia de ranking sin información.

Las probabilidades son scores no calibrados. El split aleatorio por objeto no garantiza independencia espacial ni elimina sesgos por cobertura o tamaño angular. El desempeño aplica a la población con imagen y QC elegibles, no a las 8,527 sin condiciones. Los descriptores son exploratorios de apertura fija, sensibles a fuentes vecinas/PSF y resolución; no prometen detección robusta de anillos nucleares.

Referencias: [scikit-learn: evitar fuga de información](https://scikit-learn.org/stable/common_pitfalls.html), [XGBoost: interfaz Python y ponderación de muestras](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
''')
code((root/'modelado/core.py').read_text(),'core')
md('''## 2. Pruebas sintéticas
Prueban mapeo de etiquetas, controles de completitud, exclusiones QC, asociación CSV/JSON, duplicados, separación, imputación sin test, selección de umbral y entrenamiento/guardado de ambos algoritmos con sólo cinco árboles. Sus métricas no describen galaxias reales.
''')
code((root/'modelado/tests.py').read_text()+'\nmodeling_tests()\n','tests')
md('''## 3. Seleccionar el checkpoint final de features
Usar **el CSV y JSON del mismo checkpoint de `02_feature_engineering.ipynb`**, no los archivos de preprocesamiento. Puede ser una ruta local de Colab (sin GCP) o una ruta de objeto GCS. Para entrada local, subir ambos archivos al mismo directorio y seleccionar el `.json`; se busca su `.csv` hermano.

No se necesita descargar FITS otra vez: este notebook lee sólo tablas de características. Cargar el snapshot final y revisar cobertura de todas las etiquetas antes del entrenamiento. El análisis de exclusiones por tipo sirve para detectar sesgos de selección, no para elegir variables usando test.
''')
code('''#@title Configuración de entrada
ORIGEN = 'local' #@param ["local", "GCP"]
CHECKPOINT_FEATURES_JSON = '' #@param {type:"string"}
PROYECTO = 'brave-server-511721-p7' #@param {type:"string"}
BUCKET = 'galmorphai-science' #@param {type:"string"}
ENTORNO = 'Colab' #@param ["Colab", "ADC"]
CONFIG_MODELO = dict(MODEL_CFG)
DIRECTORIO_MODELOS = str(Path.cwd()/'galmorphai_modelos')
''','controls')
code('''#@title Cargar tablas y revisar cobertura (autoriza lecturas si ORIGEN=GCP)
CARGAR_DATOS = False #@param {type:"boolean"}
datos_modelo = None
cliente_modelo = None
if CARGAR_DATOS:
    if not CHECKPOINT_FEATURES_JSON.endswith('.json'):
        raise ValueError('Seleccionar un checkpoint JSON de features completo y su CSV hermano')
    if ORIGEN=='local':
        archivo=Path(CHECKPOINT_FEATURES_JSON)
        json_bytes=archivo.read_bytes();csv_bytes=archivo.with_suffix('.csv').read_bytes()
    else:
        import google.auth
        from google.cloud import storage
        if ENTORNO=='Colab':
            from google.colab import auth
            auth.authenticate_user(project_id=PROYECTO)
        credentials,_=google.auth.default()
        cliente_modelo=storage.Client(project=PROYECTO,credentials=credentials)
        bucket_modelo=cliente_modelo.get_bucket(BUCKET,timeout=120)
        if bucket_modelo.location.lower()!='us-central1':raise ValueError('Región inesperada')
        key=CHECKPOINT_FEATURES_JSON
        if key.startswith('gs://'+BUCKET+'/'):key=key[len('gs://'+BUCKET+'/'):]
        if not key.startswith('features/v1/'):raise ValueError('Se requiere checkpoint de features/v1/')
        def leer_objeto_modelo(name):
            blob=bucket_modelo.get_blob(name,timeout=120)
            if blob is None:raise FileNotFoundError(name)
            data=blob.download_as_bytes(if_generation_match=int(blob.generation),checksum='crc32c',timeout=120)
            expected=(blob.metadata or {}).get('sha256')
            if expected and msha(data)!=expected:raise ValueError('SHA-256 incompatible')
            return data
        json_bytes=leer_objeto_modelo(key);csv_bytes=leer_objeto_modelo(key[:-5]+'.csv')
    datos_modelo,excluidos_modelo,cobertura_modelo,resumen_entrada=load_dataset(csv_bytes,json_bytes)
    print('Objeto elegibles:',len(datos_modelo),'| Filas excluidas:',len(excluidos_modelo))
    display(cobertura_modelo)
    display(pd.crosstab(datos_modelo.tipo_anillo,datos_modelo.target_binario))
else:
    print('Carga desactivada. Terminar 02 y seleccionar su checkpoint final.')
''','load')
md('''## 4. Entrenar baseline y evaluar
Activar sólo después de revisar la cobertura y aceptar que el baseline excluye los casos QC señalados. No modificar el protocolo repetidamente después de ver test: si se usa test para elegir mejoras deja de ser una evaluación independiente.

Se usan CPU y como máximo dos hilos por estimador. No se solicita GPU ni se provisionan recursos. Tiempo depende de filas/runtime; cada fold imprime progreso. Se ajustan 10 modelos de CV y uno final. Las importancias por permutación se calculan en entrenamiento como diagnóstico descriptivo, no para reclamar generalización ni para seleccionar variables con test.
''')
code('''#@title Entrenar Random Forest / XGBoost y guardar resultados locales
ENTRENAR = False #@param {type:"boolean"}
resultado_modelo = None
carpeta_modelo = None
if ENTRENAR:
    if datos_modelo is None:raise ValueError('Primero cargar y revisar el dataset completo')
    resultado_modelo=train_baselines(datos_modelo,CONFIG_MODELO)
    carpeta_modelo=save_training(resultado_modelo,excluidos_modelo,cobertura_modelo,
                                resumen_entrada,CONFIG_MODELO,DIRECTORIO_MODELOS)
    print(json.dumps(resultado_modelo['summary'],ensure_ascii=False,indent=2))
    print('Resultados guardados:',carpeta_modelo)
else:
    print('Entrenamiento real desactivado.')
''','train')
code('''# Visualizaciones sólo si se entrenó el modelo real en esta sesión.
if resultado_modelo is not None:
    import matplotlib.pyplot as plt
    pred=resultado_modelo['test_predictions'];y=pred.target_binario.to_numpy();p=pred.score_con_anillo.to_numpy()
    precision,recall,_=precision_recall_curve(y,p);fpr,tpr,_=roc_curve(y,p)
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    axes[0].plot(recall,precision);axes[0].axhline(y.mean(),ls='--',color='gray')
    axes[0].set(xlabel='Sensibilidad',ylabel='Precisión',title='Precision–recall · test')
    axes[1].plot(fpr,tpr);axes[1].plot([0,1],[0,1],'--',color='gray')
    axes[1].set(xlabel='Tasa falsos positivos',ylabel='Tasa verdaderos positivos',title='ROC · test')
    cm=np.array(resultado_modelo['summary']['metricas_test']['confusion_matrix'])
    axes[2].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):axes[2].text(j,i,str(cm[i,j]),ha='center',va='center')
    axes[2].set(xticks=[0,1],yticks=[0,1],xlabel='Predicho',ylabel='Real',title='0 sin / 1 con anillo')
    plt.tight_layout();fig.savefig(carpeta_modelo/'evaluacion_test.png',dpi=160);plt.show()
    # Actualizar checksums localmente tras agregar la figura; archivo nuevo, sin reemplazar el anterior.
    (carpeta_modelo/'checksums_con_figura.json').write_bytes(mjson({
        p.name:msha(p.read_bytes()) for p in carpeta_modelo.iterdir() if p.is_file()}))
''','plots')
md('''## 5. Exportar a GCP opcionalmente
El modelo se guarda primero localmente. Activar la casilla siguiente autoriza crear objetos bajo `models/v1/<nombre_ejecucion>/`; no se modifica ninguna imagen ni resultado previo. Para guardar sin GCP, descargar el directorio desde Colab.

`modelo.joblib` incluye el pipeline de imputación y clasificador, las 84 columnas en orden y el umbral seleccionado. Cargar únicamente modelos propios/de confianza: joblib no es un formato seguro para archivos de procedencia desconocida. Registrar versiones; un modelo puede no ser portable entre versiones distintas de las bibliotecas.
''')
code('''#@title Guardar el entrenamiento en GCP (opcional)
GUARDAR_MODELO_GCP = False #@param {type:"boolean"}
if GUARDAR_MODELO_GCP:
    if carpeta_modelo is None:raise ValueError('Primero entrenar y guardar localmente')
    from google.cloud import storage
    from google.api_core.exceptions import PreconditionFailed
    import google.auth
    if cliente_modelo is None:
        if ENTORNO=='Colab':
            from google.colab import auth
            auth.authenticate_user(project_id=PROYECTO)
        credentials,_=google.auth.default()
        cliente_modelo=storage.Client(project=PROYECTO,credentials=credentials)
    bucket_modelo=cliente_modelo.get_bucket(BUCKET,timeout=120)
    if bucket_modelo.location.lower()!='us-central1':raise ValueError('Región inesperada')
    prefix=f'models/v1/{carpeta_modelo.name}/'
    for archivo in sorted(carpeta_modelo.iterdir()):
        if not archivo.is_file():continue
        data=archivo.read_bytes();blob=bucket_modelo.blob(prefix+archivo.name)
        blob.metadata={'sha256':msha(data)}
        try:blob.upload_from_string(data,if_generation_match=0,checksum=None,timeout=120)
        except PreconditionFailed:pass
        blob.reload()
        checked=blob.download_as_bytes(if_generation_match=int(blob.generation),checksum='crc32c',timeout=120)
        if msha(checked)!=msha(data):raise ValueError('Conflicto en objeto existente: '+blob.name)
    print('Modelo y reportes:',f'gs://{BUCKET}/{prefix}')
else:
    print('Exportación GCP desactivada.')
''','export')
md('''## 6. Qué revisar al terminar
Compartir `metricas.json`, `cobertura_por_tipo.csv` y la figura de evaluación. El reporte conserva números de nucleares, internos, externos, combinados y parciales en test: para tipos positivos, la fracción clasificada con anillo es sensibilidad por subtipo; para ninguno, es tasa de falsos positivos. No interpretar n=0 o muestras muy pequeñas como evidencia de desempeño.

Entregables: modelo, umbral, protocolo/provenance, hashes de entradas, división por objeto, predicciones OOF y test, métricas de CV/test, exclusiones y cobertura por tipo. Todos los datos originales permanecen intactos.

Siguientes mejoras, después de este baseline: revisión de errores visuales, segmentación/deblending y validación espacial/externa. La clasificación de seis tipos será otro experimento; no tratar códigos como una magnitud continua ni asumir que una buena clasificación binaria implica distinguirlos.
''')
# Rubrica Avance 4: actualización editorial y funcional.
for c in cells:
    text=''.join(c['source'])
    text=text.replace('Random Forest y XGBoost · Google Colab editable · versión 1.0.0','Seis modelos individuales · Avance 4 · Google Colab · versión 2.0.0')
    text=text.replace("    'xgboost>=2.1,<4','joblib>=1.4,<2'", "    'joblib>=1.4,<2'")
    text=text.replace('scikit-learn>=1.5,<2','scikit-learn>=1.7,<2')
    text=text.replace('Imputación por mediana y ponderación de clases se ajustan en cada fold, sin usar test.',
       'Imputación por mediana y escalado se ajustan en cada fold. Regresión logística, SVM y árbol admiten ponderación de clases; KNN, GaussianNB y MLP usan la distribución original. No se remuestrea el test.')
    text=text.replace('- Comparar dos configuraciones iniciales, sin búsqueda exhaustiva. Elegir por Average Precision (AP) media de validación. AP es un resumen de precision-recall, no exactamente el área trapezoidal.',
       '- Comparar seis algoritmos individuales por AP media de validación: regresión logística, SVM, árbol de decisión, KNN, GaussianNB y MLP. AP resume precision–recall y no equivale al área trapezoidal. Seleccionar los dos primeros; explorar 24 configuraciones de cada uno con los mismos cinco folds. Incluir la configuración inicial entre candidatos. Elegir por AP; sólo un empate exacto se resuelve por tiempo de inferencia y nombre. No se garantiza una mejora.')
    text=text.replace('[XGBoost: interfaz Python y ponderación de muestras](https://xgboost.readthedocs.io/en/stable/python/python_api.html)',
       '[scikit-learn: búsqueda de hiperparámetros](https://scikit-learn.org/stable/modules/grid_search.html)')
    text=text.replace('entrenamiento/guardado de ambos algoritmos con sólo cinco árboles','comparación de los seis algoritmos y ajuste de dos con búsqueda reducida')
    text=text.replace('## 4. Entrenar baseline y evaluar','## 4. Comparar seis modelos, ajustar dos y elegir el final')
    text=text.replace('Se ajustan 10 modelos de CV y uno final.',
       'Con cinco folds y 24 candidatos por finalista se realizan 270 ajustes de CV y uno final, además del coste interno de SVM. Puede tardar considerablemente; cada candidato imprime progreso. Para la entrega conservar la búsqueda completa. Los tiempos medidos dependen del runtime y no son benchmarks universales.')
    text=text.replace('Entrenar Random Forest / XGBoost y guardar resultados locales','Comparar, ajustar y evaluar un modelo individual')
    if 'train' in c.get('metadata',{}).get('tags',[]):
        text=text.replace("    print('Resultados guardados:',carpeta_modelo)", """    display(resultado_modelo['comparativa'])
    display(resultado_modelo['ajustados'])
    display(resultado_modelo['busqueda'])
    from IPython.display import Markdown
    display(Markdown('### Selección del modelo individual final\\n'+resultado_modelo['summary']['justificacion']))
    print('Resultados guardados:',carpeta_modelo)""")
    c['source']=text.splitlines(True)
# Explicación antes de entrenar, vinculada a los criterios de evaluación.
insert_at=next(i for i,c in enumerate(cells) if 'train' in c.get('metadata',{}).get('tags',[]))
extra="""### Cobertura de la rúbrica y diseño del experimento
La rúbrica exige **seis modelos** para el nivel Excelente, aunque el enunciado menciona cuatro. Random Forest y XGBoost se excluyen porque son ensambles. Un pipeline de imputación/escalado con un solo clasificador no combina predicciones de varios modelos.

| Algoritmo individual | Razón para compararlo | Hiperparámetros explorados |
|---|---|---|
| Regresión logística | Referencia lineal interpretable | C, solver, ponderación |
| SVM | Fronteras no lineales | C, gamma, kernel, ponderación |
| Árbol de decisión | Reglas explícitas | Profundidad, mínimo por hoja, criterio, ponderación |
| KNN | Similitud local | Vecinos, distancia, pesos |
| Gaussian Naive Bayes | Referencia probabilística sencilla | 31 niveles de suavizado de varianza |
| MLP | Relaciones no lineales con red individual | Capas, activación, regularización, tasa de aprendizaje |

**Comparativa (60 puntos):** tabla ordenada por AP media, desviación entre folds, ROC AUC, F1, precisión, sensibilidad, balanced accuracy y segundos medios de ajuste/predicción por fold. Estas métricas usan umbral 0.5 para mantener la comparación; el umbral final se ajusta después.

**Ajuste fino (30 puntos):** 24 configuraciones distintas por finalista, semilla fija y mismos folds; `busqueda.csv` conserva todos los ensayos, `cv.csv` las métricas y advertencias de cada fold, `ajustados.csv` el antes/después y parámetros seleccionados. No afirmar que mejoró si el delta es cero. La búsqueda no es exhaustiva ni asegura el óptimo global. Las advertencias de convergencia deben revisarse; aumentar iteraciones sólo con entrenamiento y repetir el protocolo antes de consultar test.

**Modelo individual (10 puntos):** selección por ranking de AP y análisis explícito de sensibilidad, F1, coste, interpretabilidad y supuestos. La justificación se genera con resultados reales y debe ser revisada por el equipo. Las puntuaciones de selección son optimistas por reutilizar CV en búsqueda; no son evidencia independiente. Test se usa una vez, después de fijar algoritmo, parámetros y umbral.

El objetivo de este avance es presencia de anillos. No se evalúan barras ni seis tipos por separado. La exclusión QC puede sesgar la muestra y debe discutirse. No cambies de modelo basándote en el test.
"""
cells.insert(insert_at,dict(cell_type='markdown',metadata={},source=extra.splitlines(True)))
md("""## 7. Interpretación y evidencia de entrega
Después de ejecutar con el catálogo completo, conservar las salidas visibles y los reportes exportados. Documentar cuántos objetos elegibles entraron, el desbalance, las exclusiones, los dos finalistas, el cambio de AP tras ajuste y las limitaciones del ganador. La celda de entrenamiento presenta tablas y justificación calculadas; **sin ejecución real no existen todavía resultados científicos ni un ganador**.

Revisar los registros de convergencia. El tiempo de inferencia reportado corresponde a un fold y no a una sola galaxia. La variabilidad entre folds no es un intervalo de confianza. La importancia por permutación de entrenamiento es descriptiva y no justifica seleccionar nuevas variables después de ver test.

Antes de entregar: ejecutar las secciones reales, revisar las tablas y gráficas, completar las contribuciones y validaciones humanas de la declaración siguiente y guardar la libreta con sus salidas. Las pruebas sintéticas verifican software; no sustituyen la evaluación del catálogo.
""")
md("""# Declaración de uso de IA y contribución del equipo

### Uso de herramientas de IA

| Herramienta utilizada | Propósito de uso | Alcance del apoyo (celdas o secciones) | Responsabilidad: qué revisó o validó el equipo |
|---|---|---|---|
| OpenAI. (2026). ChatGPT / Codex [Asistente de inteligencia artificial]. https://chatgpt.com/ | Apoyo en diseño del protocolo, generación y modificación de código, documentación y pruebas sintéticas; adaptación a la rúbrica. | Secciones 1–7: validaciones de datos, seis clasificadores, comparación, ajuste de dos, selección, reportes y esta declaración. | El usuario proporcionó la semántica de anillos y solicitó la adaptación a la rúbrica. Las pruebas locales automatizadas fueron ejecutadas por el asistente. **Pendiente del equipo:** documentar revisión humana del código, ejecución con datos reales, interpretación y aceptación del modelo final. |

No se ha confirmado el uso de TECgpt u otras herramientas en este avance; no se atribuye su uso a partir del ejemplo. Las métricas sintéticas no se presentan como resultados reales. La responsabilidad de verificar y aceptar la entrega corresponde al equipo.

### Contribución individual

Integrantes identificados en `DatosGenerales.38.docx` (planteamiento de GalMorphAI). Ese documento no especifica contribuciones individuales al presente avance.

| Integrante | Contribución al avance |
|---|---|
| Valente Cortés Aceves (A01796958) | **Pendiente de confirmar por el equipo:** describir su aportación efectivamente realizada en este avance. |
| Rogelio Geovanni Licona Hernández (A01797149) | **Pendiente de confirmar por el equipo:** describir su aportación efectivamente realizada en este avance. |
| Francisco Vázquez Martínez (A01797089) | **Pendiente de confirmar por el equipo:** describir su aportación efectivamente realizada en este avance. |

### Decisiones principales

**Decisión 1: comparar seis algoritmos individuales.**
- Justificación: satisfacer el criterio más exigente de la rúbrica y comparar fronteras lineales, probabilísticas, por vecinos, árboles y redes neuronales.
- Alternativa descartada y motivo: mantener Random Forest y XGBoost, porque son ensambles y no cumplen esta entrega.

**Decisión 2: seleccionar y ajustar usando solamente entrenamiento.**
- Justificación: usar los mismos folds para comparar y buscar hiperparámetros de los dos finalistas, preservando test para la evaluación final.
- Alternativa descartada y motivo: elegir parámetros o algoritmo según resultados de test, porque contaminaría la estimación de generalización.

**Decisión 3: conservar la semántica original y modelar presencia de anillos en este avance.**
- Justificación: derivar el objetivo binario acordado manteniendo códigos originales y resultados por subtipo para conocer limitaciones.
- Alternativa descartada y motivo: tratar los códigos como números ordinales o afirmar clasificación de tipos/barras, porque no corresponde al objetivo ni a la evidencia de este experimento.
""")
# Extensión solicitada por el asesor: CNN/ViT individuales en Avance 4.
vision_md = """## 3B. CNN y Vision Transformer — ampliación del Avance 4

Se conservan los seis modelos tabulares y se agregan **CNN ResNet-18** y **Vision Transformer ViT-B/16**, ambos preentrenados en ImageNet. Cada alternativa usa un extractor congelado y una cabeza lineal binaria (regresión logística); se ajustan regularización, solver y ponderación. Es transferencia de aprendizaje con **cabeza entrenable**, no fine-tuning de todas las capas. Cada modelo produce su propia predicción; no se combinan votos ni probabilidades.

Con esta sección activa se comparan **ocho modelos individuales** con las mismas galaxias, partición y cinco folds. Se eligen los dos mejores entre los ocho por AP de CV y se exploran 24 configuraciones de cada finalista. Si CNN/ViT no quedan entre los dos mejores, se reportan sus resultados sin forzar su selección. Con ocho modelos hay 280 ajustes de CV más el ajuste final, además de extracción neuronal y trabajo interno de SVM.

Las redes reciben FITS derivados existentes: `NORMALIZED` + `MASK`, bandas grz en ese orden. Por imagen y banda se escala por percentiles 1–99, se redimensiona TODO el campo a 224×224 y se aplica la normalización numérica de ImageNet. Esto **no convierte grz en RGB físico**, pierde información fotométrica absoluta y difiere del recorte central estándar: se evita recortar anillos externos. Los pesos de fotografías naturales pueden no transferirse bien a galaxias; la mejora debe medirse. ResNet tiene sesgo local convolucional; ViT usa atención entre parches y demanda más memoria/cómputo.

Se calculan representaciones de todas las imágenes con redes congeladas y sin etiquetas. No se aprende ninguna transformación de la población completa; imputación, escalado de representaciones y cabeza se ajustan dentro de cada fold. Las filas excluidas por QC y las 23 imágenes faltantes siguen excluidas. SHA-256 de cada FITS debe coincidir con el checkpoint de features. La caché local está ligada al hash de imagen, versiones, pesos y receta; permite reanudar extracción. La búsqueda de cabezas, como antes, no tiene reanudación parcial.

**Coste y autorización:** todo está desactivado por defecto. Activar la celda permite instalar dependencias y hacer cómputo local/Colab. La descarga de pesos (~375 MB entre ambos modelos) y lectura de FITS en GCP tienen casillas separadas. CPU funciona, pero GPU puede reducir el tiempo de extracción; el notebook no provisiona GPU ni recursos de nube. No se escriben objetos en GCP en esta etapa. Conservar la caché si cambia el runtime. Los segundos de CV reflejan la cabeza sobre representaciones cacheadas, **no latencia completa de las redes**; el coste de extracción se reporta por separado en provenance y en la salida de preparación.

**Test ya inspeccionado:** las curvas del experimento previo ya fueron vistas. Mantener el mismo test permite una comparación retrospectiva, pero no constituye una nueva prueba ciega. Seleccionar modelos sólo por CV; para una afirmación confirmatoria se requiere otro conjunto externo nunca inspeccionado. Cambiar la semilla no hace que las galaxias ya vistas vuelvan a ser independientes.

Para activar: cargar primero el checkpoint completo; establecer `PREPARAR_IMAGENES=True`, autorizar pesos si no están cacheados y elegir FITS locales (carpeta que contiene `processed/v1/...`) o autorizar lectura GCP. Después ejecutar la celda de entrenamiento. Los controles de entrenamiento y exportación siguen siendo independientes.

Referencias: [ResNet-18, Torchvision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html), [ViT-B/16, Torchvision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.vit_b_16.html). La extracción modifica explícitamente el preprocesamiento espacial estándar para conservar el campo.
"""
idx=next(i for i,c in enumerate(cells) if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 4.'))
vision_cells=[dict(cell_type='markdown',metadata={},source=vision_md.splitlines(True))]
for path,tag in [('modelado/vision.py','vision_core'),('modelado/vision_celda.py','vision_controls')]:
    vision_cells.append(dict(cell_type='code',metadata={'tags':[tag]},source=(root/path).read_text().splitlines(True),execution_count=None,outputs=[]))
cells[idx:idx]=vision_cells
# Incorporar orientación del asesor y mantener declaración IA como última celda.
for c in cells:
    if c['cell_type']!='markdown':continue
    text=''.join(c['source']).replace('versión 2.0.0','versión 2.1.0')
    if text.startswith('# Declaración de uso de IA'):
        text=text.replace('seis clasificadores, comparación','seis clasificadores tabulares y extensión CNN/ViT con extractores congelados, comparación')
        text=text.replace('**Decisión 1: comparar seis algoritmos individuales.**','**Decisión 1: comparar modelos individuales e incorporar CNN/ViT por indicación del asesor.**')
        text=text.replace('porque son ensambles y no cumplen esta entrega.','porque son ensambles y se reservan para el avance 5. Se incorporan CNN y ViT con transferencia de aprendizaje; su ajuste se limita a la cabeza, no a las capas del extractor.')
    c['source']=text.splitlines(True)
plan_avance5="""## Orientación para el Avance 5: comprobar ensambles

Conservar los resultados individuales del Avance 4 como referencia. En Avance 5, evaluar si combinar modelos mejora AP, sensibilidad, F1 y coste. Ajustar pesos de votación con validación de entrenamiento; cualquier stacking debe entrenarse con predicciones OOF, nunca predicciones de los mismos datos usados para ajustar cada modelo base. Usar las mismas galaxias y un protocolo previamente fijado. Si no hay mejora, reportar explícitamente el resultado y conservar el modelo individual. No afirmar superioridad por una diferencia pequeña sin analizar incertidumbre y coste.

Esta libreta **no implementa ni ejecuta ensambles**. La siguiente etapa será otro experimento; no reutilizar el test ya inspeccionado para escoger pesos ni volver a presentar su resultado como confirmación independiente. No se presupone que una red profunda o un ensamble vaya a mejorar.
"""
cells.insert(len(cells)-1,dict(cell_type='markdown',metadata={},source=plan_avance5.splitlines(True)))
# Tablas autónomas junto a las gráficas, sin repetir entrenamiento.
indice_tablas = next(i for i,c in enumerate(cells) if 'plots' in c.get('metadata',{}).get('tags',[])) + 1
cells.insert(indice_tablas, dict(cell_type='code', metadata={'tags':['result_tables']},
    source=(root/'modelado/tablas_resultados.py').read_text().splitlines(True), execution_count=None, outputs=[]))
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'03_modelado.ipynb','provenance':[]}},cells=cells)
for i,c in enumerate(cells):
 c['id']=f'gm-model-{i:03d}'
 if c['cell_type']=='code':ast.parse(''.join(c['source']))
(root/'03_modelado.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
print(len(cells),'celdas')
