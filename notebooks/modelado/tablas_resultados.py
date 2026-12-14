#@title Tablas para la entrega (no vuelve a entrenar)
# Si reiniciaste Colab, sube comparativa.csv, ajustados.csv y metricas.json
# de la MISMA ejecución a una carpeta e indica aquí su ruta.
CARPETA_RESULTADOS_TABLAS = '' #@param {type:"string"}
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown

if globals().get('resultado_modelo') is not None:
    comparativa_tabla = resultado_modelo['comparativa'].copy()
    ajustados_tabla = resultado_modelo['ajustados'].copy()
    resumen_tablas = resultado_modelo['summary']
elif CARPETA_RESULTADOS_TABLAS.strip():
    ruta_tablas = Path(CARPETA_RESULTADOS_TABLAS)
    comparativa_tabla = pd.read_csv(ruta_tablas/'comparativa.csv')
    ajustados_tabla = pd.read_csv(ruta_tablas/'ajustados.csv')
    resumen_tablas = json.loads((ruta_tablas/'metricas.json').read_text())
else:
    comparativa_tabla = None
    print('Ejecuta esta celda después de entrenar, o indica una carpeta con los tres reportes de la misma ejecución. No se inicia entrenamiento.')

if comparativa_tabla is not None:
    nombres_tablas = {
        'modelo':'Modelo','average_precision':'AP media CV','ap_std':'Desviación AP',
        'roc_auc':'ROC AUC CV','precision':'Precisión CV','recall':'Sensibilidad CV',
        'f1':'F1 CV','balanced_accuracy':'Exactitud balanceada CV',
        'fit_seconds':'Entrenamiento medio/fold (s)',
        'predict_seconds':'Predicción media/fold (s)',
        'warnings_count':'Folds con advertencias','ap_inicial':'AP inicial CV',
        'mejora_ap':'Cambio AP','parametros':'Parámetros elegidos',
        'consideraciones':'Interpretabilidad y limitaciones'}
    def mostrar_tabla_modelos(titulo, tabla):
        display(Markdown('### '+titulo))
        vista = tabla.rename(columns=nombres_tablas)
        formato = {c:'{:.4f}' for c in vista.select_dtypes(include='floating').columns}
        display(vista.style.format(formato, na_rep='No disponible').hide(axis='index'))

    orden = ['average_precision','predict_seconds','modelo']
    comparativa_tabla = comparativa_tabla.sort_values(orden,ascending=[False,True,True])
    columnas = ['modelo','average_precision','ap_std','roc_auc','precision','recall','f1',
                'balanced_accuracy','fit_seconds','predict_seconds','warnings_count']
    mostrar_tabla_modelos('Tabla 1. Comparación de los modelos individuales',comparativa_tabla[columnas])
    display(Markdown('Métricas de validación cruzada de entrenamiento, con umbral 0.5. '
                    'Los tiempos corresponden a un fold completo. La desviación entre folds no es un intervalo de confianza.'))

    ajustados_tabla = ajustados_tabla.sort_values(orden,ascending=[False,True,True])
    mostrar_tabla_modelos('Tabla 2. Los dos finalistas antes y después del ajuste',
        ajustados_tabla[['modelo','ap_inicial','average_precision','mejora_ap','ap_std',
                         'roc_auc','f1','recall','fit_seconds','predict_seconds','warnings_count']])
    mostrar_tabla_modelos('Tabla 3. Configuración y limitaciones de los finalistas',
                         ajustados_tabla[['modelo','parametros','consideraciones']])
    display(Markdown('El cambio de AP se calcula con los mismos folds usados para buscar parámetros: '
                    'es descriptivo y puede ser optimista. Un cambio de cero significa que no se encontró mejora.'))

    valores_test = resumen_tablas['metricas_test']
    filas_test = [('Average Precision','average_precision'),('ROC AUC','roc_auc'),
                 ('Precisión','precision'),('Sensibilidad','recall'),('F1','f1'),
                 ('Exactitud balanceada','balanced_accuracy'),('Proporción con anillo','prevalencia_positiva')]
    tabla_test = pd.DataFrame([{'Métrica':etiqueta,'Valor':valores_test[clave]} for etiqueta,clave in filas_test])
    mostrar_tabla_modelos('Tabla 4. Evaluación del modelo individual final en test',tabla_test)
    display(Markdown(f"**Modelo final:** {resumen_tablas['modelo_elegido']} · "
                     f"**Umbral:** {resumen_tablas['umbral']:.4f} · **Galaxias de prueba:** {resumen_tablas['n_test']}.\n\n"
                     +resumen_tablas['justificacion']))
    display(Markdown('La tabla de test corresponde únicamente al modelo elegido; no se utiliza para volver a seleccionar entre los algoritmos.'))
