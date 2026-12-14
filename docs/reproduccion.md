# Reproducción y resultados de GalMorphAI

## Datos y artefactos

- El [catálogo de anillos de origen](../data/catalogos/dataset_ring.csv) contiene 8,528 filas con `objID`, `ra`, `dec`, `z` y `anillos`. El flujo completo espera la versión limpia de 8,527 filas almacenada en `gs://galmorphai-science/metadata/catalogs/dataset_ring_clean.csv`. Carga ese archivo en `CATALOGO_LOCAL` para una prueba local del notebook 01.
- El [catálogo usado en la exploración de barras](../eda/BarGalaxiesAnalysis/data_download/dataset.csv) y los [insumos históricos de características](../fe/BarGalaxiesAnalysis/) están en Git. Para repetir los experimentos, ajusta las rutas de FITS, tablas y pesos a los artefactos de tu ejecución. Los paths locales conservados en los notebooks de barras y MaNGA deben adaptarse al entorno.
- Los recortes del catálogo completo, checkpoints y pesos de entrenamiento se administran fuera de Git. La [guía del catálogo](guias/GUIA_CATALOGO_COMPLETO.md) documenta los prefijos GCS. El notebook de ensambles de anillos identifica los tres archivos históricos que consume. Conserva juntos el CSV y JSON de características y usa la partición del mismo experimento.
- Conserva las etiquetas originales para auditar exclusiones y subtipos. El modelo de anillos evalúa presencia binaria. Las mediciones geométricas y la identificación de subtipos requieren validación científica específica.

## Validación local

Desde la raíz del repositorio, crea un entorno virtual con Python 3.13 e instala las dependencias de la etapa que vas a comprobar. Las listas `requirements_validacion.txt` registran las versiones del entorno de cada etapa. Los validadores ejecutan código de los notebooks con entradas sintéticas y con los controles operativos desactivados.

| Etapa | Dependencias | Validación |
| --- | --- | --- |
| Catálogo completo | [Lista](../notebooks/catalogo_completo/requirements_validacion.txt) | `python notebooks/catalogo_completo/validar_entrega.py` |
| Características | [Lista](../notebooks/feature_engineering/requirements_validacion.txt) | `python notebooks/feature_engineering/validar_notebook.py` |
| Modelado | [Lista](../notebooks/modelado/requirements_validacion.txt) | `python notebooks/modelado/validar_notebook.py` |

Los archivos `crear_notebook.py` regeneran los notebooks desde el código auxiliar. Revisa los cambios antes de regenerar una libreta con resultados guardados. Las guías de validación existentes se archivan en [guias/](guias/).

## Evidencia y alcance

| Experimento | Resultado registrado | Interpretación |
| --- | --- | --- |
| Barras | AP de 0.8062 con CNN y 0.8243 con el híbrido. El híbrido reportó precisión de 0.6633 y sensibilidad de 0.8172. | Evaluación histórica en una prueba reutilizada. |
| Anillos, modelo individual | MLP con AP de 0.5890 en la evaluación histórica. | El conjunto de prueba ya había sido inspeccionado. |
| Anillos, ensamble | Voting con AP de 0.5993. | Validación cruzada exploratoria. Queda pendiente la evaluación externa. |

Las cifras de barras y del ensamble se recogen en el [póster](difusion/poster-overleaf/LEEME.md). El [informe de experimentos de anillos](../notebooks/semana7/Revision_Semana6_y_Plan_Semana7.md) documenta los datos del MLP, la selección por AP y el umbral ajustado con predicciones fuera de fold.

La coordinación del flujo se realiza mediante notebooks, checkpoints y revisión humana del lote. Antes de un despliegue científico quedan por verificar el desempeño en una cohorte independiente, las barras débiles, los subtipos de anillos y la calidad de las mediciones frente a referencias expertas.
