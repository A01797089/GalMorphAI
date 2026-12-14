import ast
from pathlib import Path
import nbformat
root=Path(__file__).resolve().parent.parent
nb=nbformat.read(root/'03_modelado.ipynb',as_version=4);nbformat.validate(nb)
ns={'__name__':'model_notebook_validation','display':lambda *a:None}
for i,c in enumerate(nb.cells):
 if c.cell_type!='code':continue
 ast.parse(c.source)
 if 'setup' not in c.metadata.get('tags',[]):exec(compile(c.source,f'celda-{i}','exec'),ns)
assert ns['datos_modelo'] is None and ns['resultado_modelo'] is None and ns['cliente_modelo'] is None
print('OK: notebook, pruebas sintéticas y controles reales desactivados; sin GCP.')

assert nb.cells[-1].cell_type == 'markdown' and 'Declaración de uso de IA' in nb.cells[-1].source
assert len(ns['MODEL_NAMES']) == 6
print('OK: seis modelos individuales y declaración IA en última celda.')
