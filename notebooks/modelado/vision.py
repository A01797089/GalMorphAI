"""Transferencia CNN/ViT. No importa torch ni lee nube al cargar este módulo."""
import io
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd

VISION_RECIPE = dict(version='1.0.0',bands='grz',source='NORMALIZED',size=224,
    percentiles=[1,99],normalization='ImageNet mean/std sobre canales grz (no RGB físico)',
    cnn='ResNet18_Weights.IMAGENET1K_V1',vit='ViT_B_16_Weights.IMAGENET1K_V1',
    cnn_dim=512,vit_dim=768,training='backbone congelado; cabeza logística binaria ajustada por CV')
VISION_NAMES={'CNN_ResNet18':512,'ViT_B16':768}


def vision_sha(data):return hashlib.sha256(data).hexdigest()


def vision_image(data):
    from astropy.io import fits
    with fits.open(io.BytesIO(data),memmap=False,checksum=True) as h:
        h.verify('exception')
        for ext in h:
            if 'CHECKSUM' in ext.header and ext.verify_checksum()!=1:raise ValueError('CHECKSUM FITS inválido')
            if 'DATASUM' in ext.header and ext.verify_datasum()!=1:raise ValueError('DATASUM FITS inválido')
        if [h[0].header.get(f'BAND{i}') for i in range(3)]!=list('grz'):raise ValueError('Bandas distintas de grz')
        image=np.asarray(h['NORMALIZED'].data,dtype=np.float32).copy()
        mask=np.asarray(h['MASK'].data)
        if image.shape!=(3,256,256) or mask.shape!=image.shape:raise ValueError('Dimensiones FITS incompatibles')
        valid=np.isfinite(image)&((mask&1)==0)
    output=np.zeros_like(image)
    for c in range(3):
        values=image[c][valid[c]]
        if len(values)<.95*256*256:raise ValueError('Más de 5% inválido en banda')
        lo,hi=np.percentile(values,VISION_RECIPE['percentiles'])
        if not np.isfinite([lo,hi]).all() or hi<=lo:raise ValueError('Banda sin rango de señal')
        output[c][valid[c]]=np.clip((values-lo)/(hi-lo),0,1)
    return output


def vision_tensor(images,torch,device):
    # Redimensionar TODO el campo; no recortar anillos externos con center crop.
    x=torch.as_tensor(np.stack(images),dtype=torch.float32,device=device)
    x=torch.nn.functional.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std


def assemble_embeddings(df,records):
    if set(records)!=set(df.objeto_id) or df.objeto_id.duplicated().any():
        raise ValueError('Embeddings deben corresponder exactamente a los objetos elegibles, sin duplicados')
    columns={name:[f'{name}_{i:04}' for i in range(dim)] for name,dim in VISION_NAMES.items()}
    arrays=[]
    for name,dim in VISION_NAMES.items():
        a=np.stack([records[oid][name] for oid in df.objeto_id])
        if a.shape!=(len(df),dim) or not np.isfinite(a).all():raise ValueError('Embeddings inválidos: '+name)
        arrays.append(pd.DataFrame(a,columns=columns[name],index=df.index))
    # No concatenar columnas repetidas al volver a ejecutar.
    base=df.drop(columns=[c for names in columns.values() for c in names if c in df],errors='ignore')
    return pd.concat([base,*arrays],axis=1),columns


def load_vision_backbones(allow_download,device):
    import torch,torchvision
    torch.set_num_threads(2)
    from torchvision.models import resnet18,ResNet18_Weights,vit_b_16,ViT_B_16_Weights
    from urllib.parse import urlparse
    specs=[('CNN_ResNet18',resnet18,ResNet18_Weights.IMAGENET1K_V1),
           ('ViT_B16',vit_b_16,ViT_B_16_Weights.IMAGENET1K_V1)]
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('No hay GPU CUDA en este runtime')
    models={};hashes={}
    for name,builder,weights in specs:
        checkpoint=Path(torch.hub.get_dir())/'checkpoints'/Path(urlparse(weights.url).path).name
        if not checkpoint.exists() and not allow_download:
            raise ValueError('Faltan pesos preentrenados; autorizar descarga explícitamente: '+name)
        model=builder(weights=weights)
        if name=='CNN_ResNet18':model.fc=torch.nn.Identity()
        else:model.heads=torch.nn.Identity()
        model.requires_grad_(False);model.eval();model.to(device)
        models[name]=model;hashes[name]=vision_sha(checkpoint.read_bytes())
    return torch,models,dict(torch=torch.__version__,torchvision=torchvision.__version__,weights_sha256=hashes)


def prepare_vision(df,feature_report,read_fits,cache_root,allow_weights=False,device='cpu',batch_size=8):
    if batch_size<1:raise ValueError('batch_size debe ser positivo')
    torch,models,versions=load_vision_backbones(allow_weights,device)
    recipe=dict(VISION_RECIPE,**versions)
    recipe_id=vision_sha(json.dumps(recipe,sort_keys=True).encode())[:24]
    cache=Path(cache_root)/recipe_id;cache.mkdir(parents=True,exist_ok=True)
    records={};timings={name:0. for name in models};uncached=0;start=time.perf_counter()
    pending=[]
    def flush():
        nonlocal uncached
        if not pending:return
        x=vision_tensor([a[2] for a in pending],torch,device)
        arrays={}
        with torch.inference_mode():
            for name,model in models.items():
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter();arr=model(x).cpu().numpy()
                if device=='cuda':torch.cuda.synchronize()
                timings[name]+=time.perf_counter()-t;arrays[name]=arr
        for i,(oid,filename,_) in enumerate(pending):
            vectors={name:arr[i].astype(np.float32) for name,arr in arrays.items()}
            if any(v.shape!=(VISION_NAMES[n],) or not np.isfinite(v).all() for n,v in vectors.items()):
                raise ValueError('Salida de extractor inválida')
            buffer=io.BytesIO();np.savez_compressed(buffer,**vectors);data=buffer.getvalue()
            # Archivos terminados de forma atómica; caché derivada local, nunca modifica FITS.
            temp=filename.with_suffix('.partial');temp.write_bytes(data);temp.replace(filename)
            filename.with_suffix('.sha256').write_text(vision_sha(data))
            records[oid]=vectors;uncached+=1
        pending.clear()
    for i,oid in enumerate(df.objeto_id,1):
        record=feature_report['resultados'].get(oid,{})
        if record.get('estado')!='extraido':raise ValueError('Objeto no elegible en checkpoint: '+oid)
        key=record.get('source_key','');digest=record.get('source_sha256','')
        if not key.startswith('processed/v1/') or len(digest)!=64:raise ValueError('Provenance FITS incompleta')
        filename=cache/(vision_sha((oid+digest).encode())+'.npz')
        checksum=filename.with_suffix('.sha256')
        if filename.exists() and checksum.exists():
            data=filename.read_bytes()
            if vision_sha(data)!=checksum.read_text().strip():raise ValueError('Caché corrupta: '+str(filename))
            with np.load(io.BytesIO(data),allow_pickle=False) as z:records[oid]={n:z[n].copy() for n in models}
        else:
            data=read_fits(key)
            if vision_sha(data)!=digest:raise ValueError('SHA FITS no coincide con checkpoint: '+oid)
            pending.append((oid,filename,vision_image(data)))
            if len(pending)>=batch_size:flush()
        if i%100==0:print('CNN/ViT:',i,'/',len(df),'objetos',flush=True)
    flush()
    enriched,columns=assemble_embeddings(df,records)
    provenance=dict(recipe=recipe,cache_id=recipe_id,device=device,objects=len(df),
        uncached_objects=uncached,backbone_seconds=timings,wall_seconds=time.perf_counter()-start,
        nota_tiempos='Backbones medidos sólo para objetos no cacheados; no comparar con tiempos de cabeza como si fueran end-to-end.')
    (cache/'ultima_preparacion.json').write_text(json.dumps(provenance,indent=2))
    return enriched,columns,provenance


def predict_vision_fits(bundle,data,torch,models,device='cpu'):
    """Inferencia con un bundle propio y backbones cargados con la receta/weights guardados.

    Al cargar: comparar versions['weights_sha256'] de load_vision_backbones con
    bundle['vision']['recipe']['weights_sha256']; detenerse ante diferencias.
    No utilizar esta función para un ganador tabular.
    """
    name=bundle['model_name']
    if name not in VISION_NAMES:raise ValueError('El modelo guardado no es CNN/ViT')
    expected=bundle['vision']['recipe']
    if any(expected.get(k)!=v for k,v in VISION_RECIPE.items()):raise ValueError('Receta de imagen incompatible')
    tensor=vision_tensor([vision_image(data)],torch,device)
    with torch.inference_mode():vector=models[name](tensor).cpu().numpy()
    frame=pd.DataFrame(vector,columns=bundle['features'])
    score=float(bundle['pipeline'].predict_proba(frame)[0,1])
    return dict(score_con_anillo=score,prediccion_binaria=int(score>=bundle['threshold']))
