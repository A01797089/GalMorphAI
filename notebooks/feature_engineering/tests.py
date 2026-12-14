import unittest,tempfile
from unittest.mock import patch

class FakeFeatureStore:
    def __init__(self,data=None):self.data=data or {};self.reads=[];self.writes=[]
    def get(self,key):self.reads.append(key);return self.data.get(key)
    def put(self,key,data,content_type='application/json'):
        if key in self.data and self.data[key]!=data:raise ValueError('conflicto')
        self.data[key]=data;self.writes.append(key)


def mock_fits(cfg,kind='gaussian'):
    n=cfg['size']; y,x=np.indices((n,n));r=np.hypot(x-(n-1)/2,y-(n-1)/2)
    img=np.exp(-r*r/(2*(n*.08)**2))
    if kind=='ring':img=np.exp(-(r-n*.23)**2/(2*(n*.025)**2))
    if kind=='asymmetric':img+=np.exp(-((x-n*.72)**2+(y-n*.5)**2)/(2*(n*.04)**2))
    if kind=='constant':img=np.ones_like(img)
    # Determinista y simétrico, con ruido de fondo no nulo.
    rng=np.random.default_rng(32);noise=rng.normal(0,.00001,img.shape);noise=(noise+noise[::-1,::-1])/2
    if kind!='constant':img=img+noise
    cube=np.array([img*.7,img,img*1.2],dtype='float32')
    mask=np.zeros_like(cube,dtype='uint8')
    if kind=='nan':cube[0,:n//2]=np.nan;mask[0,:n//2]=1
    w=WCS(naxis=2);w.wcs.crpix=[(n+1)/2]*2;w.wcs.crval=[120,10]
    w.wcs.cdelt=[-.262/3600,.262/3600];w.wcs.ctype=['RA---TAN','DEC--TAN']
    h=w.to_header()
    for i,b in enumerate('grz'):h[f'BAND{i}']=b
    h['HIERARCH GM RAW SHA256']='a'*64
    out=io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(cube,header=h),fits.ImageHDU(mask,name='MASK'),
                  fits.ImageHDU(np.full_like(cube,12345),name='NORMALIZED')]).writeto(out,checksum=True)
    return out.getvalue()

class TestFeatures(unittest.TestCase):
    def setUp(self):self.cfg=dict(FEATURE_CFG,size=64)
    def test_gaussian(self):
        r=features_from_fits(mock_fits(self.cfg),self.cfg,'a'*64);f=r['features']
        self.assertEqual(r['estado'],'extraido')
        self.assertLess(f['r_asymmetry_fixed'],1e-6)
        self.assertAlmostEqual(f['r_axis_ratio_moments'],1,places=3)
        self.assertLess(f['r_r20_over_R'],f['r_r50_over_R'])
        self.assertLess(f['r_r50_over_R'],f['r_r80_over_R'])
        self.assertTrue(0<=f['r_gini_fixed']<=1)
        self.assertEqual(len(f),105)
        fjson(r)
    def test_radial_ring(self):
        a=features_from_fits(mock_fits(self.cfg),self.cfg)['features']
        b=features_from_fits(mock_fits(self.cfg,'ring'),self.cfg)['features']
        self.assertGreater(b['r_radial_peak_over_R'],a['r_radial_peak_over_R'])
        self.assertGreater(b['r_radial_peak_contrast'],a['r_radial_peak_contrast'])
    def test_asymmetry(self):
        r=features_from_fits(mock_fits(self.cfg,'asymmetric'),self.cfg)
        self.assertGreater(r['features']['r_asymmetry_fixed'],.1)
    def test_mask_nan(self):
        r=features_from_fits(mock_fits(self.cfg,'nan'),self.cfg)
        self.assertEqual(r['estado'],'revisar_features')
        self.assertIn('g: exceso_no_finitos',r['qc']['avisos'])
        fjson(r)
    def test_constant_fails(self):
        with self.assertRaises(ValueError):features_from_fits(mock_fits(self.cfg,'constant'),self.cfg)
    def test_raw_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError,'original esperado'):
            features_from_fits(mock_fits(self.cfg),self.cfg,'b'*64)
    def test_deterministic(self):
        data=mock_fits(self.cfg)
        self.assertEqual(features_from_fits(data,self.cfg),features_from_fits(data,self.cfg))
    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):features_from_fits(mock_fits(self.cfg),FEATURE_CFG)

class TestFeatureRunner(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(FEATURE_CFG,size=64)
        self.catalog=('ra,dec,anillos\n'+'\n'.join(f'{120+i/1000:.3f},10,16.0' for i in range(8527))).encode()
        self.oid=fsha(b'120,10')[:24];self.data=mock_fits(self.cfg)
        self.key=f'processed/v1/test/{self.oid}.fits'
        self.checkpoint=dict(estadisticas={'filas':8527},objetos={self.oid:dict(objeto_id=self.oid,
            pipeline='test',estado='aprobado',catalogo_sha256=fsha(self.catalog),artefactos=[
            dict(key='raw/a.fits',bytes=1,sha256='a'*64),
            dict(key=self.key,bytes=len(self.data),sha256=fsha(self.data))])})
        self.input_cfg=dict(columnas={'ra':'ra','dec':'dec','label':'anillos'})
        self.store=FakeFeatureStore({self.key:self.data});self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runner=FeatureRunner(self.store,self.checkpoint,self.catalog,self.input_cfg,self.tmp.name,self.cfg)
    def test_no_io_dry_run(self):
        self.runner.run();self.assertFalse(self.store.reads);self.assertFalse(self.store.writes)
    def test_full_rows_and_label(self):
        table,_,_=self.runner.run(authorized=True)
        self.assertEqual(len(table),8527)
        self.assertEqual(table.etiqueta_original.unique().tolist(),['16.0'])
        self.assertEqual(table.estado_features.value_counts()['extraido'],1)
        self.assertEqual(table.estado_features.value_counts()['sin_imagen_aprobada'],8526)
        self.assertFalse(self.store.writes)
    def test_local_resume(self):
        self.runner.run(authorized=True);self.store.reads=[]
        self.runner.run(authorized=True);self.assertEqual(self.store.reads,[])
    def test_gcs_cache_resume(self):
        self.runner.run(authorized=True,persist=True)
        with tempfile.TemporaryDirectory() as directory:
            new=FeatureRunner(self.store,self.checkpoint,self.catalog,self.input_cfg,directory,self.cfg)
            self.store.reads=[];new.run(authorized=True,persist=True)
            self.assertNotIn(self.key,self.store.reads)
    def test_source_checksum_failure(self):
        self.store.data[self.key]=b'corrupt'
        table,_,_=self.runner.run(authorized=True)
        self.assertEqual(table.iloc[0].estado_features,'error_features')
    def test_catalog_mismatch(self):
        with self.assertRaises(ValueError):
            FeatureRunner(self.store,self.checkpoint,self.catalog+b'\n',self.input_cfg,self.tmp.name,self.cfg)
    def test_only_approved(self):
        self.checkpoint['objetos'][self.oid]['estado']='error'
        self.assertEqual(select_inputs(self.checkpoint,'test'),{})
    def test_new_checkpoint_same_cache(self):
        import copy
        newer=copy.deepcopy(self.checkpoint);newer['estadisticas']['otro']='nuevo snapshot'
        p=FeatureRunner(self.store,newer,self.catalog,self.input_cfg,self.tmp.name,self.cfg)
        self.assertEqual(self.runner.feature_id,p.feature_id)
        self.assertEqual(self.runner.cache_key(self.oid,self.runner.inputs[self.oid]),
                         p.cache_key(self.oid,p.inputs[self.oid]))


def feature_tests():
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (TestFeatures,TestFeatureRunner))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise AssertionError('Fallaron pruebas de features')
    return result
