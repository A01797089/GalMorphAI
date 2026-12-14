"""Descriptores exploratorios por imagen; importar no consulta GCP."""
import io, json, hashlib, uuid, warnings, platform
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
from decimal import Decimal
from collections import Counter
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

FEATURE_CFG = dict(version='1.0.0', bands='grz', size=256,
    aperture_fraction=0.45, background_border_fraction=0.08,
    radial_bins=16, max_invalid_fraction=0.05, min_signal_proxy=5.0,
    center_offset_limit=0.15, outer_flux_fraction_limit=0.15)


def fsha(data): return hashlib.sha256(data).hexdigest()
def fjson(obj): return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
def fnow(): return datetime.now(timezone.utc).isoformat()


def validate_cfg(cfg):
    if cfg['bands']!='grz' or cfg['size']<32 or cfg['size']>512:
        raise ValueError('Bandas grz; tamaño entre 32 y 512')
    if not 0.2<=cfg['aperture_fraction']<0.5 or not 0<cfg['background_border_fraction']<0.2:
        raise ValueError('Apertura/borde fuera de límites')
    if not 4<=cfg['radial_bins']<=32 or not 0<=cfg['max_invalid_fraction']<1:
        raise ValueError('Bins o umbral inválido')


def join_catalog(catalog_bytes, checkpoint, columns):
    df=pd.read_csv(io.BytesIO(catalog_bytes),dtype=str,keep_default_na=False)
    if len(df)!=checkpoint['estadisticas']['filas'] or len(df)!=8527:
        raise ValueError('El catálogo y checkpoint deben describir 8527 filas')
    if not set(columns.values())<=set(df.columns): raise ValueError('Mapeo de columnas incompatible')
    records=checkpoint['objetos']
    if any(r.get('catalogo_sha256')!=fsha(catalog_bytes)
           for r in records.values() if r['estado']=='aprobado'):
        raise ValueError('El catálogo no coincide con el hash de los objetos aprobados')
    rows=[]
    for i,row in enumerate(df.to_dict('records')):
        ra,dec=float(row[columns['ra']]),float(row[columns['dec']])
        if not np.isfinite([ra,dec]).all() or not 0<=ra<360 or not -90<=dec<=90:
            raise ValueError('Coordenadas inválidas')
        label=row[columns['label']]
        if Decimal(label.strip()) not in map(Decimal,['0','2','4','8','12','16']):
            raise ValueError('Etiqueta desconocida: '+repr(label))
        oid=fsha(f'{ra:.17g},{dec:.17g}'.encode())[:24]
        rows.append(dict(indice_fila=i,objeto_id=oid,etiqueta_original=label,
                         estado_preprocesamiento=records.get(oid,{}).get('estado','pendiente'),
                         original_json=json.dumps(row,ensure_ascii=False)))
    return pd.DataFrame(rows)


def select_inputs(checkpoint, pipeline_id):
    """Aceptar sólo derivados aprobados, completos y pertenecientes al pipeline indicado."""
    selected={}
    for oid,r in checkpoint['objetos'].items():
        if r['estado']!='aprobado': continue
        if r['objeto_id']!=oid or r['pipeline']!=pipeline_id:
            raise ValueError('Identidad/pipeline inconsistente')
        expected=f'processed/v1/{pipeline_id}/{oid}.fits'
        products=[a for a in r['artefactos'] if a['key']==expected]
        raws=[a for a in r['artefactos'] if a['key'].startswith('raw/')]
        if len(products)!=1 or len(raws)!=1:
            raise ValueError('Objeto aprobado sin exactamente un original y derivado: '+oid)
        selected[oid]=dict(products[0],raw_sha256=raws[0]['sha256'])
    return selected


def features_from_fits(data, cfg, raw_sha=None):
    validate_cfg(cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with fits.open(io.BytesIO(data),memmap=False,checksum=True) as h:
            h.verify('exception')
            for ext in h:
                if 'CHECKSUM' in ext.header and ext.verify_checksum()!=1:
                    raise ValueError('FITS CHECKSUM inválido')
                if 'DATASUM' in ext.header and ext.verify_datasum()!=1:
                    raise ValueError('FITS DATASUM inválido')
            cube=np.asarray(h[0].data,dtype=float)
            n=cfg['size']
            if cube.shape!=(3,n,n): raise ValueError('Dimensiones de PRIMARY inesperadas')
            if [str(h[0].header.get(f'BAND{i}','')).strip() for i in range(3)]!=list('grz'):
                raise ValueError('Bandas no confirmadas por cabecera')
            if raw_sha is not None and h[0].header.get('GM RAW SHA256')!=raw_sha:
                raise ValueError('El derivado no referencia el SHA-256 del original esperado')
            mask=np.asarray(h['MASK'].data)
            if mask.shape!=cube.shape or not np.issubdtype(mask.dtype,np.integer):
                raise ValueError('Máscara ausente/incompatible')
            valid=np.isfinite(cube)&((mask&1)==0)
            # Bit 1 indica cero, no invalidez: no descartarlo automáticamente.
            w=WCS(h[0].header).celestial
            if not w.has_celestial: raise ValueError('WCS celeste ausente')
            scales=np.asarray(proj_plane_pixel_scales(w))*3600
            if not np.isfinite(scales).all() or np.any(scales<=0): raise ValueError('Escala inválida')
            unit=h[0].header.get('BUNIT','no declarada')
    features, flags, profiles={},[],{}
    notes=[str(a.message) for a in caught]
    blocking=[str(a.message) for a in caught if not (
        issubclass(a.category,FITSFixedWarning) and str(a.message)=="'cdfix' made the change 'Success'.")]
    flags.extend('fits_warning: '+x for x in blocking)
    y,x=np.indices((n,n)); cx=cy=(n-1)/2
    radius=np.hypot(x-cx,y-cy); R=cfg['aperture_fraction']*n
    aperture=radius<=R; border_width=max(1,int(n*cfg['background_border_fraction']))
    border=(x<border_width)|(x>=n-border_width)|(y<border_width)|(y>=n-border_width)
    edges=np.linspace(0,R,cfg['radial_bins']+1)
    for i,band in enumerate('grz'):
        prefix=f'{band}_'; good=valid[i]; image=cube[i]
        sky=image[border&good]
        if sky.size<max(10,int(border.sum()*.5)): raise ValueError(f'{band}: borde válido insuficiente')
        bg=float(np.median(sky)); noise=float(1.4826*np.median(np.abs(sky-bg)))
        use=good&aperture; finite=image[use]
        if not finite.size: raise ValueError(f'{band}: apertura sin píxeles válidos')
        invalid=float(1-use.sum()/aperture.sum())
        if invalid>cfg['max_invalid_fraction']: flags.append(f'{band}: exceso_no_finitos')
        corrected=np.where(good,image-bg,0)
        positive=np.where(use,np.maximum(corrected,0),0)
        total=float(positive.sum())
        if total<=0: raise ValueError(f'{band}: sin señal positiva tras restar fondo')
        signed=float(corrected[use].sum())
        snr=signed/(noise*np.sqrt(use.sum())) if noise>0 else None
        if noise==0: flags.append(f'{band}: ruido_borde_nulo')
        elif snr<cfg['min_signal_proxy']: flags.append(f'{band}: senal_debil_proxy')
        vals=positive[use]; ordered=np.sort(vals); count=len(ordered)
        gini=float(np.sum((2*np.arange(1,count+1)-count-1)*ordered)/((count-1)*total)) if count>1 else None
        # Radios acumulados de señal positiva en apertura FIJA; no son radios Petrosian.
        order=np.argsort(radius[use],kind='stable'); rr=radius[use][order]
        cumulative=np.cumsum(vals[order])/total
        r20,r50,r80=[float(rr[min(np.searchsorted(cumulative,f),len(rr)-1)]) for f in (.2,.5,.8)]
        conc=float(5*np.log10(r80/r20)) if r20>0 and r80>0 else None
        pair=use&use[::-1,::-1]
        denom=float(positive[pair].sum())
        asym=float(np.abs(positive-positive[::-1,::-1])[pair].sum()/denom) if denom>0 else None
        if pair.sum()/aperture.sum()<1-cfg['max_invalid_fraction']:
            flags.append(f'{band}: pares_rotacion_incompletos')
        wx=float((positive*x).sum()/total); wy=float((positive*y).sum()/total)
        dx=x-wx;dy=y-wy
        matrix=np.array([[(positive*dx*dx).sum(),(positive*dx*dy).sum()],
                         [(positive*dx*dy).sum(),(positive*dy*dy).sum()]])/total
        eigen=np.linalg.eigvalsh(matrix)
        axis=float(np.sqrt(max(0,eigen[0])/eigen[1])) if eigen[1]>0 else None
        offset=float(np.hypot(wx-cx,wy-cy)/R)
        if offset>cfg['center_offset_limit']: flags.append(f'{band}: centro_desplazado')
        outer=float(positive[(radius>0.85*R)&aperture].sum()/total)
        if outer>cfg['outer_flux_fraction_limit']: flags.append(f'{band}: posible_truncamiento_o_contaminacion')
        radial=[];radial_counts=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            ring=use&(radius>=lo)&(radius<hi)
            radial.append(float(corrected[ring].mean()) if ring.any() else None)
            radial_counts.append(int(ring.sum()))
        # Contraste descriptivo, no probabilidad de anillo.
        valid_profile=[(j,v) for j,v in enumerate(radial) if j>=2 and v is not None]
        peak_idx,peak=max(valid_profile,key=lambda p:p[1])
        radial_scale=float(np.max(np.abs([v for v in radial if v is not None])))
        central=[v for v in radial[:2] if v is not None]
        contrast=float((peak-np.mean(central))/radial_scale) if radial_scale>0 and central else None
        values=dict(background=bg,noise_border=noise,valid_fraction=1-invalid,
            signed_sum=signed,positive_sum=total,p99=float(np.percentile(finite,99)),
            signal_noise_proxy=snr,r20_over_R=r20/R,r50_over_R=r50/R,r80_over_R=r80/R,
            concentration_fixed=conc,gini_fixed=gini,asymmetry_fixed=asym,
            axis_ratio_moments=axis,centroid_offset_over_R=offset,
            inner_fraction=float(positive[radius<=.2*R].sum()/total),outer_edge_fraction=outer,
            radial_peak_over_R=float((edges[peak_idx]+edges[peak_idx+1])/(2*R)),
            radial_peak_contrast=contrast)
        values.update({f'radial_{j:02d}_relative':float(v/radial_scale) if v is not None and radial_scale>0 else None
                       for j,v in enumerate(radial)})
        for name,v in values.items():
            if v is not None and not np.isfinite(v): raise ValueError(f'Feature no finita: {band}_{name}')
            features[prefix+name]=v
        profiles[band]=dict(radius_over_R=((edges[:-1]+edges[1:])/(2*R)).tolist(),
                            mean_background_subtracted=radial,valid_counts=radial_counts)
    return dict(estado='revisar_features' if flags else 'extraido', features=features,
                qc=dict(avisos=flags,avisos_fits=notes,bunit=unit,escala_arcsec=scales.tolist(),
                        aperture_radius_px=R,metodo='descriptores_apertura_fija_no_CAS_estandar'),
                perfiles=profiles)


class FeatureStore:
    def __init__(self,bucket): self.bucket=bucket
    def get(self,key):
        b=self.bucket.get_blob(key,timeout=120)
        if b is None:return None
        data=b.download_as_bytes(if_generation_match=int(b.generation),checksum='crc32c',timeout=120)
        expected=(b.metadata or {}).get('sha256')
        if expected and expected!=fsha(data):raise ValueError('SHA metadato incorrecto: '+key)
        return data
    def put(self,key,data,content_type='application/json'):
        from google.api_core.exceptions import PreconditionFailed
        b=self.bucket.blob(key);b.metadata={'sha256':fsha(data)}
        try:b.upload_from_string(data,content_type=content_type,if_generation_match=0,checksum=None,timeout=120)
        except PreconditionFailed:pass
        if self.get(key)!=data:raise ValueError('Conflicto inmutable: '+key)


def immutable_local(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as f:f.write(data)
    except FileExistsError:
        if path.read_bytes()!=data:raise ValueError('Conflicto local: '+str(path))


class FeatureRunner:
    def __init__(self,store,checkpoint,catalog_bytes,input_cfg,local_dir,cfg=None,source_provenance=None):
        self.cfg=dict(cfg or FEATURE_CFG);validate_cfg(self.cfg)
        ids={r['pipeline'] for r in checkpoint['objetos'].values()}
        if len(ids)!=1:raise ValueError('Checkpoint con pipelines mezclados')
        self.pipeline=next(iter(ids));self.checkpoint=checkpoint
        self.rows=join_catalog(catalog_bytes,checkpoint,input_cfg['columnas'])
        self.inputs=select_inputs(checkpoint,self.pipeline)
        if not set(self.inputs)<=set(self.rows.objeto_id):
            raise ValueError('Objetos aprobados no presentes en el catálogo')
        self.source_provenance=source_provenance or {}
        self.versions={p:version(p) for p in ['numpy','pandas','astropy','google-cloud-storage']}
        self.feature_id=fsha(fjson(dict(config=self.cfg,numpy=self.versions['numpy'],astropy=self.versions['astropy'])))[:24]
        self.prefix=f'features/v1/{self.feature_id}/'
        self.store=store;self.root=Path(local_dir)/self.feature_id
        self.catalog_sha=fsha(catalog_bytes)

    def cache_key(self,oid,artifact):
        return self.prefix+f"objetos/{oid}/{artifact['sha256']}.json"

    def plan(self,limit=100):
        if limit<0:raise ValueError('Límite no negativo; cero significa todos')
        available=list(self.inputs)
        selected=available[:limit] if limit else available
        return dict(feature_id=self.feature_id,pipeline_origen=self.pipeline,
                    filas_catalogo=len(self.rows),aprobados_disponibles=len(available),
                    objetos_a_extraer=len(selected),destino=self.prefix,
                    bytes_entrada=sum(self.inputs[x]['bytes'] for x in selected),
                    estados_preprocesamiento=self.rows.estado_preprocesamiento.value_counts().to_dict())

    def run(self,limit=100,authorized=False,persist=False,batch=100):
        if not authorized:return self.plan(limit)
        if self.store is None:raise ValueError('Falta conexión GCS autorizada')
        if batch<1 or batch>1000:raise ValueError('Lote 1..1000')
        plan=self.plan(limit);selected=list(self.inputs)[:limit] if limit else list(self.inputs)
        results={};run=uuid.uuid4().hex
        run_dir=self.root/'ejecuciones'/run
        provenance=dict(fecha=fnow(),config=self.cfg,versions=self.versions,python=platform.python_version(),
                        plan=plan,catalogo_sha256=self.catalog_sha,checkpoint_sha256=fsha(fjson(self.checkpoint)),
                        persistencia_gcp=persist,origen=self.source_provenance)
        immutable_local(run_dir/'provenance.json',fjson(provenance))
        if persist:self.store.put(self.prefix+f'ejecuciones/{run}/provenance.json',fjson(provenance))
        for i,oid in enumerate(selected,1):
            artifact=self.inputs[oid];key=self.cache_key(oid,artifact);local=self.root/'objetos'/oid/(artifact['sha256']+'.json')
            cached=local.read_bytes() if local.exists() else (self.store.get(key) if persist else None)
            if cached:
                result=json.loads(cached)
                if (result['source_sha256']!=artifact['sha256'] or result['feature_id']!=self.feature_id
                    or result.get('objeto_id')!=oid or result.get('source_key')!=artifact['key']):
                    raise ValueError('Caché incompatible')
                immutable_local(local,cached)
            else:
                try:
                    data=self.store.get(artifact['key'])
                    if data is None or fsha(data)!=artifact['sha256'] or len(data)!=artifact['bytes']:
                        raise ValueError('FITS ausente o checksum/tamaño incompatible')
                    result=features_from_fits(data,self.cfg,artifact['raw_sha256'])
                    result.update(objeto_id=oid,feature_id=self.feature_id,source_key=artifact['key'],
                                  source_sha256=artifact['sha256'])
                except Exception as exc:
                    result=dict(objeto_id=oid,estado='error_features',error=str(exc),features={},
                                source_sha256=artifact['sha256'],feature_id=self.feature_id)
                if result['estado']!='error_features':immutable_local(local,fjson(result))
            if persist and result['estado']!='error_features':self.store.put(key,fjson(result))
            results[oid]=result
            if i%10==0 or i==len(selected):
                print(f'Features {i}/{len(selected)}:',dict(Counter(r['estado'] for r in results.values())),flush=True)
            if i%batch==0 or i==len(selected):
                self.save_report(results,run_dir,run,i,persist)
        if not selected:self.save_report(results,run_dir,run,0,persist)
        return self.make_table(results),run_dir,results

    def make_table(self,results):
        data=[]
        for row in self.rows.to_dict('records'):
            result=results.get(row['objeto_id'],{})
            status=result.get('estado','pendiente_features' if row['estado_preprocesamiento']=='aprobado' else 'sin_imagen_aprobada')
            data.append(dict(row,estado_features=status,error_features=result.get('error',''),
                             qc_features=json.dumps(result.get('qc',{}),ensure_ascii=False),
                             **result.get('features',{})))
        return pd.DataFrame(data)

    def save_report(self,results,run_dir,run,index,persist):
        df=self.make_table(results);name=f'checkpoint-{index:05d}'
        feature_columns=sorted({k for r in results.values() for k in r.get('features',{})})
        # Selección previa a modelado: sólo candidatos de forma, sin etiquetas/IDs/QC/coordenadas.
        excluded_suffixes=('background','noise_border','valid_fraction','signed_sum','positive_sum',
                           'p99','signal_noise_proxy')
        candidate=[c for c in feature_columns if not c.endswith(excluded_suffixes)]
        summary=dict(filas=len(df),estados=df.estado_features.value_counts().to_dict(),
                     por_etiqueta=pd.crosstab(df.etiqueta_original,df.estado_features).to_dict(),
                     nulos_features={c:int(df[c].isna().sum()) for c in feature_columns},
                     columnas_features=feature_columns,candidatas_forma=candidate,
                     advertencia='No se entrenó ni seleccionó por etiquetas; no se imputó ni escaló.')
        payloads={name+'.csv':df.to_csv(index=False).encode(),name+'.json':fjson(dict(resumen=summary,resultados=results))}
        for filename,data in payloads.items():
            immutable_local(run_dir/filename,data)
            if persist:self.store.put(self.prefix+f'ejecuciones/{run}/'+filename,data,
                                      'text/csv' if filename.endswith('.csv') else 'application/json')
