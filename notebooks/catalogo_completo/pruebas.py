# Pruebas sin red: almacenamiento y HTTP simulados, FITS y WCS reales de Astropy.
import unittest
from unittest.mock import patch
import tempfile

class MemoryStore:
    def __init__(self): self.data, self.calls = {}, 0
    def get(self, key):
        self.calls += 1
        return self.data.get(key)
    def put(self, key, data, content_type='application/json'):
        self.calls += 1
        if key in self.data and self.data[key] != data: raise RuntimeError('conflicto')
        self.data[key] = data
        return dict(key=key,sha256=sha(data),bytes=len(data))


def synthetic(cfg, ra=120, dec=10, kind='normal'):
    n = cfg['tamano']
    w = WCS(naxis=2); w.wcs.crpix = [(n+1)/2]*2
    w.wcs.cdelt = [-cfg['escala']/3600,cfg['escala']/3600]
    w.wcs.crval = [ra,dec]; w.wcs.ctype = ['RA---TAN','DEC--TAN']
    h = w.to_header()
    for i,b in enumerate('grz'): h[f'BAND{i}'] = b
    data = np.random.default_rng(42).normal(size=(3,n,n)).astype('float32')
    if kind=='zero': data[0] = 0
    if kind=='nan': data[0,:n//2] = np.nan
    if kind=='one_nan': data[0,0,0] = np.nan
    if kind=='bands': h['BAND0'] = 'z'
    if kind=='wcs': h['CRVAL1'] = ra+1
    if kind=='scale': h['CDELT1'] *= 2
    buf=io.BytesIO(); fits.PrimaryHDU(data,header=h).writeto(buf,checksum=True)
    return buf.getvalue()

class TestCatalog(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(CIENCIA,tamano=16)
        self.csv = b'ra,dec,anillos,nombre\n120,10,0,A\n121,10,16,B\n'
        self.store = MemoryStore(); self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.downloads=0
        def download(row):
            self.downloads += 1
            return synthetic(self.cfg,row['ra'],row['dec']), {'url':'mock://synthetic'}
        self.p = Pipeline(self.store,self.cfg,self.csv,{'origen':'sintetico'},self.tmp.name,
                          download=download,expected=2,batch_size=1,workers=1)
    def initial(self): return self.p.run('inicial',f'AUTORIZO INICIAL {self.p.id}')
    def test_dry_run_no_io(self):
        self.p.run(); self.assertEqual(self.store.calls,0); self.assertEqual(self.downloads,0)
    def test_authorization(self):
        with self.assertRaises(PermissionError): self.p.run('completo')
        with self.assertRaises(PermissionError): self.p.run('completo',f'AUTORIZO COMPLETO {self.p.id}')
        self.assertEqual(self.downloads,0)
    def test_labels_and_duplicates(self):
        csv = ('ra,dec,anillos\n'+'\n'.join(f'{120+i},10,{v}' for i,v in enumerate(CIENCIA['etiquetas']))).encode()
        rows,_=preparar_catalogo(csv,self.cfg,6)
        self.assertEqual([r['etiqueta_original'] for r in rows],CIENCIA['etiquetas'])
        rows,summary=preparar_catalogo(b'ra,dec,anillos\n120,10,0\n120,10,0\n',self.cfg,2)
        self.assertEqual(len(rows),2); self.assertEqual(summary['objetos_unicos'],1)
    def test_decimal_labels_preserved(self):
        csv=b'ra,dec,anillos\n120,10,0.0\n121,10,16.00\n'
        rows,_=preparar_catalogo(csv,self.cfg,2)
        self.assertEqual([r['etiqueta_original'] for r in rows],['0.0','16.00'])
        self.assertEqual([r['codigo_etiqueta'] for r in rows],['0','16'])
        cfg=dict(self.cfg,etiquetas=[0,2,4,8,12,16])
        self.assertEqual(len(preparar_catalogo(csv,cfg,2)[0]),2)
    def test_decimal_labels_no_rounding(self):
        for value in ['0.000000000000000001','1','2.1','nan','inf','', 'True']:
            with self.assertRaises(ValueError): codigo_etiqueta(value)
    def test_equivalent_labels_same_coordinate(self):
        rows,summary=preparar_catalogo(b'ra,dec,anillos\n120,10,2\n120,10,2.0\n',self.cfg,2)
        self.assertEqual(summary['objetos_unicos'],1)
        self.assertEqual([r['etiqueta_original'] for r in rows],['2','2.0'])
    def test_catalog_diagnostic(self):
        with self.assertRaisesRegex(ValueError,'etiqueta_no_documentada'):
            preparar_catalogo(b'ra,dec,anillos\n120,10,3.5\n121,10,0\n',self.cfg,2)
    def test_catalog_rejections(self):
        for data in [b'ra,dec,anillos\n400,10,0\n121,10,16\n',
                     b'ra,dec,anillos\n120,10,0\n120,10,16\n',
                     b'ra,dec,anillos\n120,10,1\n121,10,16\n']:
            with self.assertRaises(ValueError): preparar_catalogo(data,self.cfg,2)
        with self.assertRaises(ValueError): preparar_catalogo(self.csv,self.cfg,8527)
    def test_fits_validation_and_masks(self):
        row=self.p.rows[0]
        data=synthetic(self.cfg,kind='one_nan')
        qc,out=validar_y_preprocesar(data,row,self.cfg)
        self.assertEqual(qc['estado'],'aprobado')
        with fits.open(io.BytesIO(out),checksum=True) as hdus:
            self.assertTrue(np.isnan(hdus[0].data[0,0,0]))
            self.assertEqual(hdus['MASK'].data[0,0,0],1)
            self.assertTrue(np.isfinite(hdus['NORMALIZED'].data).all())
            for h in hdus: self.assertEqual(h.verify_checksum(),1)
        with patch('time.time',return_value=time.time()+86400):
            self.assertEqual(out,validar_y_preprocesar(data,row,self.cfg)[1])
    def test_qc_and_bad_wcs(self):
        for kind in ('zero','nan'):
            qc,out=validar_y_preprocesar(synthetic(self.cfg,kind=kind),self.p.rows[0],self.cfg)
            self.assertNotEqual(qc['estado'],'aprobado'); self.assertIsNone(out)
        for kind in ('bands','wcs','scale'):
            with self.assertRaises(ValueError): validar_y_preprocesar(synthetic(self.cfg,kind=kind),self.p.rows[0],self.cfg)
        with self.assertRaises(Exception): validar_y_preprocesar(b'<html>bad</html>',self.p.rows[0],self.cfg)
    def test_corrupt_fits_checksum(self):
        data=bytearray(synthetic(self.cfg)); data[3000] ^= 1
        with self.assertRaises(ValueError): validar_y_preprocesar(bytes(data),self.p.rows[0],self.cfg)
    def test_resume_full_and_report(self):
        frame,stats=self.initial(); self.assertEqual(len(frame),2)
        self.assertEqual(self.downloads,1)
        self.initial(); self.assertEqual(self.downloads,1)
        key=self.p.approve_initial(f'REVISE LOTE INICIAL {self.p.id}')
        frame,stats=self.p.run('completo',f'AUTORIZO COMPLETO {self.p.id}',key)
        self.assertEqual(self.downloads,2); self.assertEqual(stats['estados_filas'],{'aprobado':2})
        self.p.run('completo',f'AUTORIZO COMPLETO {self.p.id}',key); self.assertEqual(self.downloads,2)
    def test_recovery_after_raw(self):
        with patch.dict(globals(),{'validar_y_preprocesar':lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())}):
            with self.assertRaises(KeyboardInterrupt): self.initial()
        self.assertEqual(self.downloads,1)
        self.initial(); self.assertEqual(self.downloads,1)
        self.assertIsNotNone(self.p.done(self.p.rows[0]))
    def test_missing_product_detected(self):
        self.initial()
        key=self.p.processed+self.p.rows[0]['objeto_id']+'.fits'
        self.store.data[key]=b'corrupted'
        with self.assertRaises(RuntimeError): self.initial()
    def test_error_persisted_and_retried(self):
        download=self.p.download
        self.p.download=lambda row: (_ for _ in ()).throw(DownloadError([{'http':503}]))
        _,s=self.initial(); self.assertEqual(s['estados_objetos'],{'error':1})
        self.assertTrue(any(b'503' in v for k,v in self.store.data.items() if 'eventos' in k))
        self.p.download=download; self.initial(); self.assertEqual(self.downloads,1)
    def test_recovery_after_derived_before_commit(self):
        original_put=self.store.put
        def put(key,data,content_type='application/json'):
            if '/objetos/' in key: raise RuntimeError('interrupción antes del commit')
            return original_put(key,data,content_type)
        self.store.put=put
        with self.assertRaises(RuntimeError): self.initial()
        self.assertTrue(any(k.endswith('.fits') and k.startswith('processed/') for k in self.store.data))
        time.sleep(1.1)  # Detecta fechas variables en checksum/cabeceras derivadas.
        self.store.put=original_put
        self.initial(); self.assertEqual(self.downloads,1)
    def test_complete_8527_dry_run(self):
        csv=('ra,dec,anillos\n'+'\n'.join(f'{i/100},10,{CIENCIA["etiquetas"][i%6]}' for i in range(8527))).encode()
        p=Pipeline(self.store,self.cfg,csv,{},self.tmp.name)
        result=p.run()
        self.assertEqual(result['resumen']['filas'],8527)
        self.assertEqual(result['lotes'],86)
        self.assertEqual(len(result['primer_lote']),100)
        self.assertEqual(self.store.calls,0)
    def test_changed_initial_batch_requires_review(self):
        self.initial()
        key=self.p.approve_initial(f'REVISE LOTE INICIAL {self.p.id}')
        self.p.batch_size=2
        with self.assertRaises(PermissionError):
            self.p.run('completo',f'AUTORIZO COMPLETO {self.p.id}',key)
    def test_namespace_changes(self):
        p=Pipeline(self.store,dict(self.cfg,tamano=32),self.csv,{},self.tmp.name,expected=2)
        self.assertNotEqual(self.p.id,p.id); self.assertNotEqual(self.p.raw,p.raw)

    def cd_fits(self, bad_center=False, nan=False):
        data=synthetic(self.cfg,kind='nan' if nan else 'normal')
        with fits.open(io.BytesIO(data)) as hdus:
            h=hdus[0].header.copy(); cube=hdus[0].data.copy()
        for key in ('CHECKSUM','DATASUM'): h.remove(key,ignore_missing=True)
        h['CD1_1']=h.pop('CDELT1'); h['CD2_2']=h.pop('CDELT2')
        if bad_center: h['CRVAL1']+=1
        out=io.BytesIO(); fits.PrimaryHDU(cube,header=h).writeto(out,checksum=True)
        return out.getvalue()
    def test_real_cdfix_informational(self):
        qc,product=validar_y_preprocesar(self.cd_fits(),self.p.rows[0],self.cfg)
        self.assertEqual(qc['estado'],'aprobado')
        self.assertEqual(qc['avisos'],[])
        self.assertIn("'cdfix' made the change 'Success'.",qc['avisos_informativos'])
        self.assertIsNotNone(product)
    def test_cdfix_does_not_override_bad_wcs(self):
        with self.assertRaises(ValueError):
            validar_y_preprocesar(self.cd_fits(bad_center=True),self.p.rows[0],self.cfg)
    def test_cdfix_does_not_override_nan(self):
        qc,product=validar_y_preprocesar(self.cd_fits(nan=True),self.p.rows[0],self.cfg)
        self.assertEqual(qc['estado'],'revisar'); self.assertIsNone(product)
    def test_other_warning_still_blocks(self):
        original=WCS
        def warned(*args,**kwargs):
            warnings.warn('Otra corrección desconocida',FITSFixedWarning)
            return original(*args,**kwargs)
        with patch.dict(globals(),{'WCS':warned}):
            qc,product=validar_y_preprocesar(self.cd_fits(),self.p.rows[0],self.cfg)
        self.assertEqual(qc['estado'],'revisar'); self.assertIsNone(product)
    def test_migrate_preserves_raw_and_old_manifest(self):
        old=Pipeline(self.store,dict(self.cfg,version='1.0.0'),self.csv,{},self.tmp.name,
                     expected=2,batch_size=1,workers=1)
        row=old.rows[0]; raw=self.cd_fits()
        self.store.put(old.raw+row['objeto_id']+'.fits',raw)
        key=old.meta+'objetos/'+row['objeto_id']+'.json'
        self.store.put(key,serializar({'estado':'revisar','objeto_id':row['objeto_id']}))
        saved=dict(self.store.data)
        self.assertEqual(old.raw,self.p.raw)
        self.assertNotEqual(old.meta,self.p.meta)
        self.initial()
        self.assertEqual(self.downloads,0)
        self.assertEqual(self.p.done(row)['estado'],'aprobado')
        for k,v in saved.items(): self.assertEqual(self.store.data[k],v)
        with self.assertRaises(PermissionError):
            self.p.run('completo',f'AUTORIZO COMPLETO {self.p.id}',old.meta+'aprobaciones/old.json')
    def test_parallel_cdfix_consistent(self):
        raw=self.cd_fits()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda _:validar_y_preprocesar(raw,self.p.rows[0],self.cfg),range(12)))
        self.assertTrue(all(q['estado']=='aprobado' and len(q['avisos_informativos'])==1 for q,_ in results))

class TestHTTP(unittest.TestCase):
    def test_retry_and_rate_limit(self):
        class Clock:
            t=0
            def now(self): return self.t
            def sleep(self,seconds): self.t+=seconds
        clock=Clock(); limiter=Limiter(clock=clock.now,sleep=clock.sleep)
        starts=[]; statuses=iter([429,503,200])
        class Response:
            headers={'Retry-After':'7'}; url='mock://fits'
            def __init__(self,status): self.status_code=status
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def raise_for_status(self):
                if self.status_code>=400: raise requests.HTTPError(str(self.status_code))
            def iter_content(self,n): yield b'SIMPLE  = mock'
        def get(*a,**kw): starts.append(clock.t); return Response(next(statuses))
        data,info=Downloader(CIENCIA,limiter,get)({'ra':120,'dec':10})
        self.assertEqual(len(info['intentos']),3)
        self.assertTrue(all(b-a>=7 for a,b in zip(starts,starts[1:])))
        clock.sleep(100); limiter.wait(); t=clock.t; limiter.wait(); self.assertGreaterEqual(clock.t-t,1)
    def test_permanent_404(self):
        class R:
            status_code=404; headers={}; url='mock://404'
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def raise_for_status(self): raise requests.HTTPError('404')
        with self.assertRaises(DownloadError) as cm:
            Downloader(CIENCIA,Limiter(interval=0),lambda *a,**k:R())({'ra':1,'dec':1})
        self.assertEqual(len(cm.exception.detalle),1)
    def test_retry_date(self):
        self.assertGreater(retry_after('Thu, 01 Jan 2099 00:00:00 GMT'),0)
        self.assertEqual(retry_after('invalid'),0)

class TestGCS(unittest.TestCase):
    def test_immutable_precondition(self):
        from google.api_core.exceptions import PreconditionFailed
        class Blob:
            generation=1; metadata={}
            def __init__(self): self.data=None
            def upload_from_string(self,data,**kw):
                assert kw['if_generation_match']==0
                if self.data is not None: raise PreconditionFailed('exists')
                self.data=data; self.saved_metadata=dict(self.metadata)
            def download_as_bytes(self,**kw):
                assert kw['if_generation_match']==1
                self.metadata=self.saved_metadata
                return self.data
        class Bucket:
            blob_obj=Blob()
            def blob(self,key): return self.blob_obj
            def get_blob(self,key,**kw): return self.blob_obj if self.blob_obj.data is not None else None
        bucket=Bucket(); store=GCSStore(bucket)
        store.put('a',b'a'); store.put('a',b'a')
        with self.assertRaises(RuntimeError): store.put('a',b'b')
        self.assertEqual(bucket.blob_obj.data,b'a')


class TestConnection(unittest.TestCase):
    def client(self, location='US-CENTRAL1', missing=False, permissions=None):
        from types import SimpleNamespace
        blob=SimpleNamespace(generation='42')
        def read(**kwargs):
            self.assertEqual(kwargs['if_generation_match'],42)
            self.assertEqual(kwargs['checksum'],'crc32c')
            return b'ra,dec,anillos\n120,10,0\n'
        blob.download_as_bytes=read
        bucket=SimpleNamespace(name='galmorphai-science',location=location)
        bucket.test_iam_permissions=lambda *a,**k: permissions if permissions is not None else ['storage.objects.get','storage.objects.create']
        bucket.get_blob=lambda *a,**k: None if missing else blob
        return SimpleNamespace(get_bucket=lambda *a,**k:bucket)
    def test_connect_and_generation(self):
        store,data,prov,diag=conectar_gcp('project','galmorphai-science','cat.csv',client=self.client())
        self.assertIsInstance(store,GCSStore)
        self.assertEqual(prov['generacion'],42)
        self.assertEqual(prov['sha256'],sha(data))
        self.assertTrue(diag['escritura_preautorizada'])
    def test_wrong_region(self):
        with self.assertRaises(ValueError):
            conectar_gcp('project','bucket','cat',client=self.client(location='EU'))
    def test_missing_catalog(self):
        with self.assertRaises(FileNotFoundError):
            conectar_gcp('project','bucket','cat',client=self.client(missing=True))
    def test_read_only_diagnosis(self):
        _,_,_,diag=conectar_gcp('project','bucket','cat',client=self.client(permissions=['storage.objects.get']))
        self.assertFalse(diag['escritura_preautorizada'])
    def test_forbidden_message(self):
        from google.api_core.exceptions import Forbidden
        client=self.client()
        client.get_bucket=lambda *a,**k: (_ for _ in ()).throw(Forbidden('403'))
        with self.assertRaisesRegex(PermissionError,'storage.objects.create'):
            conectar_gcp('project','bucket','cat',client=client)
    def test_execution_gate(self):
        self.assertIsNone(ejecutar_en_gcp(None,'completo',False))
        with self.assertRaises(RuntimeError): ejecutar_en_gcp(None,'inicial',True)
    def test_execution_routes_authorization(self):
        from types import SimpleNamespace
        calls=[]
        p=SimpleNamespace(store=GCSStore(SimpleNamespace(name='bucket')),id='id',meta='meta/',raw='raw/',processed='processed/',run_id='run')
        p.run=lambda *args: calls.append(args) or ('report','stats')
        self.assertEqual(ejecutar_en_gcp(p,'completo',True,'approval'),('report','stats'))
        self.assertEqual(calls,[('completo','AUTORIZO COMPLETO id','approval')])


def ejecutar_pruebas():
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c)
                             for c in (TestCatalog,TestHTTP,TestGCS,TestConnection))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise AssertionError('Falló la validación local')
    return result
