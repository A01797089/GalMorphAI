# Contribuir a GalMorphAI

Abre una rama y presenta los cambios en un pull request. Indica la etapa afectada, las entradas requeridas y las pruebas ejecutadas. Cuando cambies un notebook generado, actualiza también el código auxiliar del que se genera.

Al reportar un experimento, conserva la semilla, la partición por objeto, la definición de la etiqueta y la procedencia del catálogo. Registra si las métricas proceden de validación cruzada, una prueba histórica o una cohorte externa. Usa [la guía de reproducción](docs/reproduccion.md) para localizar los validadores y los artefactos de GCS.

Mantén credenciales, pesos y descargas masivas de FITS fuera de los commits. Revisa las salidas guardadas de los notebooks antes de abrir el pull request.
