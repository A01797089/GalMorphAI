# GalMorphAI

GalMorphAI es un proyecto del Equipo 38 de la Maestría en Inteligencia Artificial del Tecnológico de Monterrey. Usa imágenes astronómicas y aprendizaje automático para priorizar galaxias candidatas con barras o anillos y facilitar su revisión visual. La aplicación a datos del Observatorio Vera C. Rubin (LSST) es una línea futura.

## Cómo ejecutar el flujo

```bash
git clone https://github.com/A01797089/GalMorphAI.git
cd GalMorphAI
```

Abre los notebooks en Google Colab o Jupyter. Los notebooks principales de anillos traen sus celdas de instalación. Ejecuta primero las definiciones y pruebas sintéticas. Para trabajar con datos reales, usa una cuenta autorizada en Google Cloud Storage (GCS) y configura las rutas de tu entorno.

| Etapa | Punto de entrada | Entradas y resultados |
| --- | --- | --- |
| Piloto de anillos | [Preprocesamiento corregido](notebooks/01_preprocesamiento_corregido.ipynb) | Diez objetos para revisar descarga, FITS y etiquetas. |
| Catálogo completo | [Preprocesamiento](notebooks/01_preprocesamiento_catalogo_completo.ipynb) · [Guía](docs/guias/GUIA_CATALOGO_COMPLETO.md) | Catálogo limpio, recortes FITS grz, validación WCS y manifiestos. Revisa el primer lote antes de activar la corrida completa. |
| Características | [Extracción](notebooks/02_feature_engineering.ipynb) · [Guía](docs/guias/GUIA_FEATURE_ENGINEERING.md) | Checkpoint de preprocesamiento → CSV y JSON de descriptores y control de calidad. |
| Modelado de anillos | [Comparación individual](notebooks/03_modelado.ipynb) · [Guía](docs/guias/GUIA_MODELADO.md) · [Ensambles](notebooks/semana7/Ensambles_Galaxias_Anillos.ipynb) | CSV y JSON de características de la misma corrida. Los ensambles reutilizan el archivo de partición `split.csv`. |
| Modelado de barras | [CNN](notebooks/barras/V2_Clasificacion_Galaxias_Barras_CNN.ipynb) · [Modelos alternativos](notebooks/barras/Modelos_Alternativos_Galaxias_Barras.ipynb) · [Ensambles](notebooks/barras/Ensambles_Galaxias_Barras.ipynb) | Catálogo, FITS, características y artefactos del modelo. Ajusta las rutas de entrada de cada notebook. |
| Revisión científica | [Medir barras](notebooks/barras/Medir_Barras.ipynb) · [Explorar MaNGA](notebooks/revision/Manga2_Equipo38.ipynb) | Inspección de casos y mediciones para revisión humana. |

Consulta la [guía de reproducción y resultados](docs/reproduccion.md) para localizar los datos, entender el alcance de las métricas y ejecutar las validaciones locales.

## Difusión

- [Artículo](docs/difusion/articulo_Equipo38.pdf) y [resumen ejecutivo](docs/difusion/resumen_ejecutivo_Equipo38.pdf).
- [Póster](docs/difusion/GalMorphAI_poster_una_hoja.pdf), [fuentes editables para Overleaf](docs/difusion/poster-overleaf/) y [presentación](docs/difusion/GalMorphAI_presentacion_revisada.pptx).
- [Infografía de medición de barras](docs/difusion/GalMorphAI_funcionamiento_Medir_Barras.pdf) y [manual visual de MaNGA](docs/difusion/Infografia_Manual_Manga2_Equipo38.pdf).

## Equipo y licencia

Valente Cortés Aceves, Rogelio Geovanni Licona Hernández y Francisco Vázquez Martínez. Consulta [CITATION.cff](CITATION.cff) para citar el repositorio y [LICENSE](LICENSE) para la licencia del código.
