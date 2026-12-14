import ast,os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/galmorphai-mpl')
from pathlib import Path
import nbformat
root=Path(__file__).resolve().parent.parent
nb=nbformat.read(root/'02_feature_engineering.ipynb',as_version=4);nbformat.validate(nb)
ns={'__name__':'feature_notebook_validation','display':lambda *a:None}
for i,c in enumerate(nb.cells):
    if c.cell_type!='code':continue
    ast.parse(c.source)
    if 'setup' not in c.metadata.get('tags',[]):
        exec(compile(c.source,f'celda-{i}','exec'),ns)
assert ns['runner_features'] is None
ns['plt'].figure(1).savefig(root/'feature_engineering/demostracion_sintetica.png',dpi=140)
print('OK: nbformat, sintaxis, pruebas, gráficos y controles de nube desactivados.')
