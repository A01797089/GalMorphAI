# GalMorphAI — Avance 4: modelos alternativos

Archivo: `03_modelado.ipynb`, versión 2.1.0. Adaptación a la rúbrica del 25 de octubre de 2026. La versión anterior se conserva en `modelado/respaldo_v1/03_modelado.ipynb`.

## Ampliación del asesor

La sección 3B añade CNN ResNet-18 y ViT-B/16 con extractores congelados y cabeza entrenable. Para comparar ocho modelos y ajustar los dos mejores, seguir `GUIA_VISION_AVANCE4.md`. Sin activarla se mantiene el experimento de seis modelos. Los ensambles se reservan para Avance 5. El test ya inspeccionado sólo permite evaluación retrospectiva; no una nueva prueba ciega.

## Ejecución en Google Colab

1. Completar la extracción del notebook 02 con `LIMITE=0`. Utilizar el CSV y JSON del mismo checkpoint final de features. El notebook rechaza extracciones pendientes.
2. Subir el notebook 03 a Colab y ejecutar instalación, definición del código y pruebas sintéticas. Sus resultados sólo validan software.
3. Elegir entrada local o GCP y establecer `CHECKPOINT_FEATURES_JSON`. Activar `CARGAR_DATOS` y revisar cobertura, exclusiones y distribución de etiquetas.
4. Revisar el protocolo antes de entrenar. La configuración de entrega usa cinco folds y 24 configuraciones por finalista. Activar `ENTRENAR` y ejecutar la celda de comparación. Se realizan 270 ajustes de CV y uno final; SVM incluye trabajo interno adicional. El tiempo depende del runtime y el catálogo; cada candidato informa progreso. Si se interrumpe, esta etapa de modelado debe repetirse; no tiene reanudación de búsqueda parcial.
5. Revisar comparativa, ajuste, advertencias de convergencia y justificación. Ejecutar gráficas de test. Conservar salidas de las celdas. No modificar el protocolo después de inspeccionar test y presentar luego ese mismo test como independiente.
6. Descargar el directorio local de resultados. Opcionalmente activar `GUARDAR_MODELO_GCP` para exportar, con autorización explícita mediante la casilla y sin sobrescribir objetos existentes.
7. Completar las contribuciones individuales y las validaciones humanas pendientes en la última celda Markdown; guardar la libreta ejecutada para la entrega.

## Cómo satisface la rúbrica

- **Comparativa:** seis algoritmos individuales: regresión logística, SVM, árbol de decisión, KNN, GaussianNB y MLP. La tabla está ordenada por AP media e incluye desviación de AP, ROC AUC, F1, precisión, sensibilidad, balanced accuracy y tiempos medios por fold. Random Forest y XGBoost no participan porque son ensambles.
- **Ajuste fino:** se seleccionan los dos primeros modelos según CV inicial y se exploran 24 configuraciones de cada uno con semilla fija y folds comunes. La configuración inicial se conserva como candidata. Se registra cada ensayo y el cambio de AP. Una mejora no está garantizada.
- **Modelo individual final:** elección por AP, con desempate exacto por tiempo de inferencia y nombre. Se informa sensibilidad, F1, coste, interpretabilidad y limitaciones. El umbral se fija con OOF de entrenamiento antes de evaluar test.
- **Declaración IA:** última celda con herramienta y alcance reales, nombres del equipo y tres decisiones documentadas. El documento general confirma identidades, pero no aportaciones individuales al avance: deben completarse sin inventarlas.

## Resultados exportados

`comparativa.csv`: seis modelos iniciales ordenados; `ajustados.csv`: dos finalistas y antes/después; `busqueda.csv`: candidatos y parámetros; `cv.csv`: folds, métricas, tiempos y advertencias; `metricas.json`: ganador, justificación, umbral y evaluación de test. También se conservan predicciones OOF/test, partición por objeto, cobertura/exclusiones, importancia descriptiva de entrenamiento, modelo, provenance y checksums.

## Límites de interpretación

La clasificación es binaria (presencia de anillos), preservando los seis códigos originales. No se clasifican barras ni tipos de anillo. CV se reutiliza para selección y ajuste, por lo que sus puntuaciones son optimistas. Sólo el test reservado proporciona evaluación independiente dentro de esta partición. No se garantiza independencia espacial. Los casos excluidos por QC y la falta de representación de ciertos tipos limitan generalización. Las probabilidades no están garantizadas como calibradas.

GaussianNB, KNN y MLP no reciben ponderación de clases en esta implementación. Regresión logística, SVM y árbol permiten ajustarla. La imputación y el escalado se aprenden dentro de cada fold mediante Pipeline, siguiendo la documentación oficial: https://scikit-learn.org/stable/common_pitfalls.html

La libreta preparada no contiene resultados del catálogo real. Para una entrega evaluable hay que ejecutar el experimento y revisar sus conclusiones; ninguna prueba sintética sustituye este paso.
