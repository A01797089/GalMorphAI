# GalMorphAI — Revisión de Semana 6 y preparación de Semana 7

Fuente primaria: `Modelos_Alternativos_Galaxias_Anillos.ipynb`, copia íntegra preservada en esta carpeta. Celdas citadas con numeración humana, desde 1. Requisitos recuperados de la conversación «Modelos de ensamble finales», mensaje del usuario sobre Semana 7; no se dispuso de una rúbrica adicional con ponderaciones. No se ejecutó de nuevo Semana 6 ni se accedió a GCP.

## Dictamen

La base es utilizable: hay evidencia de ocho modelos individuales entrenados, búsqueda sobre MLP y SVM y evaluación histórica de MLP. La principal limitación es explícita: `test_previamente_inspeccionado=true`. No presentar su test como una evaluación independiente nueva. La mejora de AP de MLP es descriptiva; no demuestra significación estadística.

Mantener **Average Precision (AP)** como métrica principal, porque así se seleccionaron los modelos de Semana 6. La propuesta anterior de F1 como principal no refleja el protocolo efectivamente ejecutado. F1 se usa para elegir el umbral OOF; precisión, sensibilidad, F1, ROC AUC y exactitud balanceada son complementarias. AP no es el área trapezoidal bajo la curva PR.

## Resultados extraídos

Celdas 15 y 17. Valores redondeados a partir de salidas persistidas; CSV adjuntos conservan la precisión visible de seis decimales. Las métricas CV de clasificación usan umbral 0.5; tiempos son medias por fold, no entrenamiento total.

| Modelo inicial | AP CV | ROC AUC | Precisión | Recall | F1 | Fit s/fold | Inferencia s/fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.562697 | 0.810924 | 0.574494 | 0.492937 | 0.528893 | 13.379517 | 0.011457 |
| SVM | 0.560704 | 0.825072 | 0.605437 | 0.434944 | 0.504704 | 7.583515 | 0.434863 |
| Regresión logística | 0.547839 | 0.810890 | 0.438855 | 0.769517 | 0.558860 | 0.750886 | 0.026128 |
| KNN | 0.487864 | 0.785304 | 0.587217 | 0.354647 | 0.441468 | 0.091354 | 0.147139 |
| ViT B16 + cabeza logística | 0.462416 | 0.738480 | 0.399967 | 0.597026 | 0.478925 | 2.297461 | 0.027583 |
| ResNet18 + cabeza logística | 0.440797 | 0.714658 | 0.373840 | 0.597770 | 0.459724 | 1.197214 | 0.025149 |
| Árbol de decisión | 0.419894 | 0.720307 | 0.428991 | 0.679554 | 0.525741 | 0.668875 | 0.016807 |
| GaussianNB | 0.299821 | 0.647037 | 0.264033 | 0.934572 | 0.411720 | 0.094426 | 0.016340 |

No son ocho redes entrenadas desde cero: ResNet18 y ViT usan pesos ImageNet congelados y ajustan sólo una cabeza logística. Dimensiones: 512 y 768. Tiempos de extracción: 17.8112 s y 112.4490 s; preparación completa de visión: 10379.0104 s (~2.88 h), con lecturas y preparación. No sumar ese tiempo completo a cada cabeza ni confundirlo con entrenamiento por fold.

Configuraciones iniciales (celda 4): logística `max_iter=2000,class_weight=balanced`; SVC `probability=True,class_weight=balanced`, resto por defecto (RBF); árbol profundidad 8, mínimo 3 por hoja y ponderación balanceada; KNN 9 vecinos; GaussianNB por defecto; MLP una capa de 64 y máximo 500 iteraciones. Las cabezas visuales son logísticas balanceadas. Semilla 42 donde aplica. Imputación mediana con indicadores y escalado dentro de Pipeline; selección explícita de columnas.

Se exploraron 24 configuraciones por finalista más la inicial (50 filas de búsqueda; una combinación muestreada puede repetir la inicial). MLP ajustado: AP=0.586564, desviación entre folds=0.067372, ROC AUC=0.828290, precisión=0.634329, recall=0.431227, F1=0.511825 a 0.5; 15.019398 s/fold. Parámetros: capa `(64,)`, ReLU, alpha=0.001, learning_rate_init=0.0001; máximo 500 iteraciones. Mejora AP=0.023867, unos 2.39 puntos porcentuales. SVM conservó la configuración inicial, mejora cero.

El MLP ajustado registra advertencias en los cinco folds y advertencia de falta de convergencia en el ajuste final. SVM registra advertencias en cinco folds; el texto concreto no aparece en las tablas mostradas: recuperar `cv.csv`, no suponer que son de convergencia. Revisar antes de concluir.

### Evaluación histórica del MLP

Umbral 0.31 elegido maximizando F1 OOF (0.583575). Fit final 18.540289 s; inferencia test 0.012434 s. AP=0.588998, ROC AUC=0.839404, precisión=0.502183, recall=0.684524, F1=0.579345 y exactitud balanceada=0.743646. Prevalencia positiva=0.225201. Matriz: TN=928, FP=228, FN=106, TP=230. Unos 50% de candidatos detectados son positivos verdaderos; se omite ~31.5% de anillos en esta muestra histórica.

| Tipo verdadero | n test | Fracción detectada con anillo |
|---|---:|---:|
| Ninguno | 1156 | 0.197232 (tasa de falsos positivos) |
| Nuclear | 24 | 0.416667 |
| Interno | 151 | 0.688742 |
| Externo | 38 | 0.894737 |
| Interno+externo | 69 | 0.797101 |
| Parcial | 54 | 0.500000 |

Son sensibilidades por subtipo verdadero, no precisión ni clasificación de seis tipos. Núcleos y anillos parciales requieren atención; tamaños pequeños impiden conclusiones firmes sin intervalos.

## Datos, etiquetas y particiones

8,527 filas originales; 7,460 objetos elegibles y 1,067 filas excluidas (1,044 `revisar_features` y 23 `sin_imagen_aprobada`). Elegibles: 5,779 sin anillo y 1,681 con anillo. Por subtipo: 98 nuclear, 768 interno, 171 externo, 335 combinado y 309 parcial. La suma de filas `extraido` coincide con objetos elegibles: no se observa reducción por duplicados en esta ejecución.

Se exige `extraido` y preprocesamiento `aprobado`. Orden por `objeto_id`, duplicados idénticos colapsados y contradicciones rechazadas. Split estratificado binario 80/20, semilla 42: 5,968 train (4,623 negativos y 1,345 positivos) y 1,492 test (1,156 negativos y 336 positivos). Cinco folds estratificados dentro de train, barajados con semilla 42. No hay validación separada. Guardar/reutilizar `split.csv`; semilla sola no garantiza identidad si cambian los datos o su orden.

84 predictores de forma: 28 por banda g/r/z, incluyendo concentración, Gini, asimetría, momentos, fracciones y perfil radial. Los modelos visuales usan embeddings separados. Se excluyen de X etiquetas, ID, coordenadas y estados QC.

Codificación confirmada: 0=ninguno, 2=nuclear, 4=interno, 8=externo, 12=interno+externo, 16=parcial. El campo leído es `etiqueta_original`, convertido con validación estricta a `anillos_codigo`. `target_binario=(anillos_codigo!=0).astype(int)`. Faltantes/desconocidos se rechazan; no se convierten a negativos. Los códigos no son una escala ordinal. `etiqueta_original`, `anillos_codigo`, `tipo_anillo` y `target_binario` nunca deben aparecer en predictores.

## Fuga y sesgos: evidencia versus riesgo

- **Confirmado:** el test fue inspeccionado previamente (celda 12 y resumen de celda 15). La implementación actual no lo usa para ranking o umbral, pero su historia impide afirmar independencia de las decisiones humanas. Cambiar de semilla no lo repara.
- **Confirmado:** se reutilizan cinco folds para selección y búsqueda; AP del ganador puede ser optimista. El máximo F1 OOF usado para umbral también es una estimación de ajuste. CV anidada debe incluir toda selección y búsqueda dentro de los folds externos.
- **Bien protegido en código:** imputación y escala dentro de cada fold, lista explícita de predictores, validación de etiquetas y ausencia de un ID en ambos conjuntos. No se observa fuga directa de etiqueta en X.
- **Riesgo no descartado:** una misma galaxia con identificadores distintos, recortes superpuestos y vecindad espacial. Se necesitan coordenadas/identidad cruzada y grupos espaciales para evaluar independencia física; el control por ID no basta.
- **No constituye por sí solo fuga:** extraer embeddings de todas las imágenes con redes congeladas e inferencia por imagen. Debe verificarse que no se ajustaron pesos, normalización poblacional ni reglas QC usando etiquetas/test. La auditoría del upstream y de sus datos completos queda pendiente.
- **Sesgo confirmado de población:** exclusiones QC y apertura fija; resultados aplican a galaxias elegibles, no a todo el catálogo. Desbalance de subtipos y resolución/PSF afectan detectabilidad.
- **Interpretación:** importancia por permutación en Semana 6 se calculó sobre train; no es evidencia de importancia fuera de muestra y predictores correlacionados pueden distribuirla.

## Contraste con Semana 7 Avance 5

| Requisito del usuario | Evidencia actual | Acción preparada / pendiente |
|---|---|---|
| Ensambles homogéneos y heterogéneos | Semana 6 contiene individuos | RF, Extra Trees, AdaBoost; voting y stacking MLP+SVM implementados |
| Optimizar modelos relevantes | MLP y SVM buscados en S6 | Búsquedas reproducibles para ensambles, pesos de voting y regularización del metamodelo |
| Stacking/blending con mejores individuales previos | MLP y SVM por AP | Pipelines completos de ambos dentro de stacking, metamodelo logístico con OOF interno |
| Tabla con modelos previos, orden por métrica principal | Ocho resultados recuperados | CSV histórico y tabla unificada con origen; comparación actual tabular por AP |
| Otras métricas y tiempos | Disponibles por fold | Registrar AP, desviación, ROC AUC, precisión, recall, F1, balanced accuracy, fit/inferencia y búsqueda total |
| Elegir según necesidades del proyecto | Ranking de candidatos para revisión | AP como prioridad; revisar recall, convergencia y carga FP. Presupuesto de revisión/coste FN no especificado |
| Objetivo 3.5: mejorar rendimiento | Mejora descriptiva MLP; no ensambles reales aún | Ejecutar y comparar; no garantizar que el ensamble gane ni afirmar significación |
| Objetivo 3.6: datos no vistos | Test histórico ya inspeccionado | Checkpoint externo independiente pendiente; el notebook deja esta etapa sin resultados |
| Gráficos e interpretación final | ROC, PR y matriz históricos | Curvas, matriz, importancia y tabla de subtipos externos implementados; interpretar tras ejecución |

## Acciones concretas, en orden

1. Recuperar el checkpoint JSON/CSV exacto y `split.csv`, `provenance.json`, `cv.csv`, `comparativa.csv`, `ajustados.csv`, `busqueda.csv`, `oof.csv` y `test_predictions.csv` del directorio de resultados de GCP indicado en el notebook. Verificar hashes y versiones.
2. Resolver las advertencias. Se compara una variante MLP de 1500 iteraciones; si sigue sin converger, estudiar escala/tolerancia/tasa de aprendizaje usando sólo desarrollo. No afirmar que aumentar iteraciones garantiza solución.
3. Ejecutar los seis baselines tabulares y los ensambles sobre el mismo train y folds. El notebook preserva las ocho filas históricas; CNN/ViT no se reentrenan porque no son los mejores y faltan embeddings/FITS. No confundir tiempos de equipos distintos.
4. Comparar las alternativas y fijar modelo, hiperparámetros y umbral antes de evaluación externa. Voting usa scores no necesariamente calibrados: estudiar calibración interna si se desea interpretar probabilidades, sin ajustar un calibrador sobre test.
5. Obtener galaxias nuevas, con QC y receta comparables, sin solapamiento por identidad/imagen/región. Si no hay datos nuevos, presentar resultados exploratorios y considerar CV anidada como evaluación interna; decisiones ya tomadas con los datos históricos limitan su independencia.
6. Evaluar una sola vez y redactar interpretación de FP/FN, prevalencia, sensibilidad nuclear/parcial y límites de generalización. Para afirmar mejora significativa, predefinir también MLP baseline, evaluarlo en el mismo test nuevo y calcular diferencia AP con bootstrap pareado por objeto/grupo; esta extensión no está implementada.

## Entregables y faltantes

Notebook `Semana7_Avance5_GalMorphAI.ipynb` autocontenido: reutiliza el núcleo de Semana 6 sin ejecutar sus celdas de entrenamiento o exportación GCP. Solicita rutas locales de los checkpoints, conserva split, incorpora históricos y genera comparaciones, búsquedas, advertencias, OOF, modelo y selección. La evaluación externa se omite con mensaje explícito mientras no haya checkpoint externo. La búsqueda CV sigue siendo exploratoria, no anidada.

Faltan los archivos originales de datos/partición/procedencia, texto de alertas SVM, embeddings/FITS si se quieren repetir modelos visuales, datos externos, información espacial para agrupar y criterio operativo (capacidad de revisión o coste de falsos negativos). Falta una rúbrica detallada si existe otra distinta del enunciado recuperado. No hay métricas reales de ensambles ni ganador Semana 7 todavía.

Referencias metodológicas: [StackingClassifier: metamodelo con predicciones cruzadas](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html), [CV anidada y sesgo por selección](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Las cifras de este informe proceden del notebook adjunto, no de estas referencias.

## Verificación del entregable

Esquema nbformat y sintaxis validados; prueba sintética de los 13 candidatos con nulos, CV y predicciones OOF, incluidos voting y stacking, satisfactoria. Se redujeron iteraciones/árboles para esta prueba. No equivale a ejecutar entrenamiento completo, carga de checkpoints reales ni evaluación externa. Versiones de prueba: Python 3.13, scikit-learn 1.9.1, pandas 2.3.3 y NumPy 2.5.4. El entorno emitió un aviso al detectar núcleos físicos; los candidatos terminaron correctamente.

`busqueda_semana6.csv` recupera métricas de los 50 ensayos, pero algunas cadenas de parámetros estaban truncadas en la salida HTML original. No son configuraciones completas reutilizables: recuperar `busqueda.csv` original de GCP. En `ajustados_semana6.csv` se reconstruyeron los parámetros completos del ganador desde el JSON persistido. La configuración SVM elegida es la inicial (`{}`).
