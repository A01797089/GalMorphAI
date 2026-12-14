"""Ejecuta exactamente las funciones y pruebas incorporadas al notebook, sin red."""
import ast, json
from pathlib import Path
import nbformat
p=Path(__file__).resolve().parent.parent/'01_preprocesamiento_catalogo_completo.ipynb'
nb=nbformat.read(p,as_version=4); nbformat.validate(nb)
ns={'__name__':'galmorphai_notebook_test'}
for i,c in enumerate(nb.cells):
    if c.cell_type=='code':
        ast.parse(c.source)
        if set(c.metadata.get('tags',[])) & {'core','tests'}:
            exec(compile(c.source,f'{p.name}:celda{i}','exec'),ns)
print('OK: esquema nbformat, sintaxis de todas las celdas y pruebas del código incrustado.')
# Las celdas operativas con los valores de entrega deben permanecer inactivas.
ns['display']=lambda *args: None
for c in nb.cells:
    if c.cell_type=='code' and set(c.metadata.get('tags',[])) & {'controls','read_catalog','execute','approve','execute_full'}:
        exec(compile(c.source,'controles_por_defecto','exec'),ns)
assert ns['pipeline'] is None and ns['store'] is None
print('OK: controles por defecto sin autenticación, lecturas ni ejecución remota.')
