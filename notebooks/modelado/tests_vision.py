"""Pruebas locales sintéticas; sin pesos preentrenados, red ni GCP."""
import unittest,tempfile,io,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from astropy.io import fits
import torch
from torchvision.models import resnet18,vit_b_16
from modelado import vision as v
from modelado import core as c

torch.set_num_threads(2)

def fake_fits():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(3,256,256)).astype('float32')
    h=fits.PrimaryHDU(a)
    for i,b in enumerate('grz'):h.header[f'BAND{i}']=b
    output=io.BytesIO()
    fits.HDUList([h,fits.ImageHDU(np.zeros_like(a,dtype='uint8'),name='MASK'),
                  fits.ImageHDU(a,name='NORMALIZED')]).writeto(output,checksum=True)
    return output.getvalue()

class TestVision(unittest.TestCase):
    def test_fits_tensor(self):
        image=v.vision_image(fake_fits());self.assertEqual(image.shape,(3,256,256))
        self.assertTrue(np.isfinite(image).all());self.assertGreaterEqual(image.min(),0);self.assertLessEqual(image.max(),1)
        x=v.vision_tensor([image],torch,'cpu');self.assertEqual(tuple(x.shape),(1,3,224,224))
    def test_fits_wrong_band(self):
        with fits.open(io.BytesIO(fake_fits())) as h:
            h[0].header['BAND0']='u';out=io.BytesIO();h.writeto(out,checksum=True)
        with self.assertRaisesRegex(ValueError,'Bandas'):v.vision_image(out.getvalue())
    def test_align_reordered_ids(self):
        df=pd.DataFrame({'objeto_id':['b','a']})
        records={oid:{n:np.full(dim,value) for n,dim in v.VISION_NAMES.items()} for oid,value in [('a',1),('b',2)]}
        enriched,cols=v.assemble_embeddings(df,records)
        self.assertEqual(enriched[cols['CNN_ResNet18'][0]].tolist(),[2,1])
        with self.assertRaises(ValueError):v.assemble_embeddings(df,{'a':records['a']})
    def test_real_architectures_random_weights(self):
        # Verifica forward real de ambas arquitecturas; no descarga pesos ni mide desempeño científico.
        x=v.vision_tensor([v.vision_image(fake_fits())],torch,'cpu')
        for name,constructor,dim in [('CNN_ResNet18',resnet18,512),('ViT_B16',vit_b_16,768)]:
            model=constructor(weights=None).eval().requires_grad_(False)
            if name=='CNN_ResNet18':model.fc=torch.nn.Identity()
            else:model.heads=torch.nn.Identity()
            with torch.inference_mode():out=model(x)
            self.assertEqual(tuple(out.shape),(1,dim));self.assertTrue(torch.isfinite(out).all())
            del model
    def test_no_weights_permission(self):
        with tempfile.TemporaryDirectory() as tmp,patch('torch.hub.get_dir',return_value=tmp):
            with self.assertRaisesRegex(ValueError,'autorizar'):v.load_vision_backbones(False,'cpu')
    def test_cache_and_checksum(self):
        class Dummy(torch.nn.Module):
            def __init__(self,dim):super().__init__();self.dim=dim
            def forward(self,x):return x.mean((1,2,3))[:,None].repeat(1,self.dim)
        fake_models={n:Dummy(dim) for n,dim in v.VISION_NAMES.items()}
        data=fake_fits();df=pd.DataFrame({'objeto_id':['a','b']})
        report={'resultados':{oid:dict(estado='extraido',source_key='processed/v1/p/'+oid+'.fits',source_sha256=v.vision_sha(data)) for oid in df.objeto_id}}
        with tempfile.TemporaryDirectory() as tmp,patch.object(v,'load_vision_backbones',return_value=(torch,fake_models,{})):
            enriched,cols,prov=v.prepare_vision(df,report,lambda key:data,tmp,batch_size=2)
            self.assertEqual(prov['uncached_objects'],2)
            def forbidden(key):raise AssertionError('No volver a leer FITS cacheados')
            _,_,p2=v.prepare_vision(df,report,forbidden,tmp,batch_size=2)
            self.assertEqual(p2['uncached_objects'],0)
            file=next(Path(tmp).rglob('*.npz'));file.write_bytes(b'corrupto')
            with self.assertRaisesRegex(ValueError,'corrupta'):v.prepare_vision(df,report,forbidden,tmp)
    def test_image_head_separates_inputs_and_persists(self):
        cfg=dict(c.MODEL_CFG,image_features={'CNN_ResNet18':['cnn0','cnn1']})
        X=pd.DataFrame({k:np.arange(20,dtype=float) for k in c.PREDICTORS})
        X['cnn0']=np.arange(20)%2;X['cnn1']=np.arange(20)/20
        y=np.arange(20)%2
        m=c.fit_balanced(c.make_model('CNN_ResNet18',cfg),X,y)
        p=m.predict_proba(X)
        X[c.PREDICTORS]=99999
        np.testing.assert_allclose(p,m.predict_proba(X))
        self.assertEqual(m['imputer'].n_features_in_,2)
        data=io.BytesIO();c.joblib.dump(m,data);data.seek(0)
        np.testing.assert_allclose(p,c.joblib.load(data).predict_proba(X))
    def test_eight_model_comparison(self):
        rng=np.random.default_rng(42);n=80;y=np.arange(n)%2
        df=pd.DataFrame(rng.normal(size=(n,len(c.PREDICTORS))),columns=c.PREDICTORS)
        df['objeto_id']=[str(i) for i in range(n)];df['target_binario']=y
        df['etiqueta_original']=np.where(y,'4','0');df['anillos_codigo']=y*4;df['tipo_anillo']=np.where(y,'interno','ninguno')
        # Representación sintética predictiva para forzar prueba de ajuste de cabeza neuronal.
        df['cnn0']=y;df['cnn1']=rng.normal(size=n);df['vit0']=y;df['vit1']=rng.normal(size=n)
        cfg=dict(c.MODEL_CFG,folds=3,search_iterations=1,mlp_max_iter=10,
            image_features={'CNN_ResNet18':['cnn0','cnn1'],'ViT_B16':['vit0','vit1']})
        result=c.train_baselines(df,cfg)
        self.assertEqual(len(result['comparativa']),8);self.assertEqual(len(result['ajustados']),2)
        self.assertTrue(set(result['summary']['top2'])=={'CNN_ResNet18','ViT_B16'})
        self.assertEqual(len(result['test_predictions']),16)
        self.assertEqual(set(result['importance'].feature),set(c.model_features(result['summary']['modelo_elegido'],cfg)))

if __name__=='__main__':unittest.main(verbosity=2)
