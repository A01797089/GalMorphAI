# Validación de 02_feature_engineering.ipynb

17 de octubre de 2026. **16 pruebas locales aprobadas**, esquema nbformat validado, sintaxis de todas las celdas y ejecución de todas las celdas excepto instalación. Los controles predeterminados no autentican ni acceden a GCP. El código probado fue extraído del notebook entregado.

Las pruebas cubren geometría simétrica, anillo sintético, asimetría, máscaras/NaN, ausencia de señal, checksums de origen, determinismo, dimensiones, correspondencia catálogo/checkpoint, preservación de 8,527 filas y etiquetas decimales, selección exclusiva de aprobados, caché local/remota simulada, ampliación del checkpoint y fallo de integridad.

La demostración sintética se ejecutó y se inspeccionó visualmente. PNG: `feature_engineering/demostracion_sintetica.png`. Los avisos locales de caché de fuentes/fontconfig y backend gráfico sin ventana no impidieron generar el gráfico; no corresponden al procesamiento astronómico.

Se ensayaron tres FITS históricos locales. Sus imágenes originales de 800² no cumplen el tamaño configurado para esta etapa; se ensayaron posteriormente recortes centrales 256² en memoria, ajustando CRPIX y generando derivados con el preprocesador 1.0.2. Los tres generaron 105 valores sin alertas de features. Registro: `feature_engineering/prueba_fits_locales_recortados.json`. Esto no constituye prueba sobre los productos remotos ni validación de su cobertura científica.

No se leyó ni escribió GCP durante esta preparación. La validación con una muestra real de derivados aprobados queda pendiente del primer lote autorizado en Colab. Los descriptores son exploratorios de apertura fija, no equivalentes a medidas CAS/Statmorph con segmentación y correcciones de ruido/PSF.

No se entrenaron modelos, imputaron nulos, seleccionaron variables por etiquetas, ajustaron escaladores ni transformaron etiquetas a binario. Esas decisiones pertenecen a una etapa posterior con objetivo y particiones definidos.

Para repetir: `python feature_engineering/validar_notebook.py` con las dependencias de instalación del notebook y nbformat. Fuentes mantenibles: `feature_engineering/core.py`, `tests.py` y `crear_notebook.py`; el notebook no requiere estos archivos en Colab.
