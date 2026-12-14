# Póster GalMorphAI
Subir este ZIP a Overleaf y seleccionar main.tex. Compilar con XeLaTeX.
Formato A1 horizontal, 84.1 × 59.4 cm. Tipografía, tamaños, encabezado y paleta proceden de poster.38.tex. Se usa TeX Gyre Pagella, alternativa prevista por la plantilla.

## Evidencia
- Barras: AP CNN 0.8062, híbrido 0.8243, precisión 0.6633 y recuperación 0.8172. Proceden del archivo de métricas verificadas del artículo, referencia EB celda 24. Prueba histórica reutilizada.
- Anillos: Voting AP 0.599323. Salida de comparación del notebook Ensambles_Galaxias_Anillos.ipynb adjunto. Validación cruzada exploratoria, evaluación externa pendiente.
- Imagen y perfil: salida guardada de Medir_Barras.ipynb, celda de gráficas MED-4, MaNGA 9027-12704. Se recortaron dos paneles para facilitar la lectura, sin modificar los valores.
- Revisión de anillos: código RingEditor en revisar_anillos_v2.ipynb. Ajusta elipse, recalcula perfil y guarda CSV. El esquema del póster representa ese flujo.
- Beneficio mensual y TCO: escenarios del resumen ejecutivo. 80 × 0.6633 ≈ 53 hallazgos frente a 80 × 0.333 ≈ 27 al azar. Sin comparación medida contra expertos.
- La medición geométrica requiere validación con referencias expertas.

## Exposición sugerida de 15 minutos
- 0–2 minutos. Necesidad del Instituto y propuesta de selección asistida.
- 2–5. Datos, preparación, modelos y razones para combinar imagen y características.
- 5–8. Interpretar precisión, recuperación y AP. Explicar la reutilización de prueba histórica.
- 8–11. Ejemplo de MaNGA 9027-12704 y revisión interactiva de anillos. Aclarar el alcance de la medición.
- 11–13. Beneficio estimado, inversión y condiciones de aceptación del piloto.
- 13–15. Compartir el resumen ejecutivo con el sponsor, explicar los entregables y quién podría reproducir un lote.

## Preparación para preguntas
Explicar cómo se seleccionará la cohorte independiente, cómo se tratarán barras débiles y anillos internos, y cómo se medirá productividad contra el método habitual. La precisión de clasificación y la exactitud geométrica necesitan evaluaciones propias.

Actualización del ejemplo: se muestran el panel de color del JPEG y el perfil de elipticidad del PNG proporcionados por el usuario. Los originales completos se incluyen en el paquete. Semieje 13.6 segundos de arco y elipticidad 0.67 leídos de la imagen suministrada. Pie, etiquetas Bars=1.0 y anillos=12, bandas y contraste según información del usuario. Referencia de Costa reproducida con los datos bibliográficos proporcionados. Fundamental Astronomy contrastado con Springer, DOI 10.1007/978-3-662-53045-0.
