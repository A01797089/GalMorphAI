"""Auditoría de sólo lectura. Ejecutar en Colab ya autenticado.
No descarga imágenes salvo que VERIFICAR_CONTENIDO sea True.
"""
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from google.cloud import storage

PROYECTO = 'brave-server-511721-p7'
BUCKET = 'galmorphai-science'
CHECKPOINT = ('metadata/legacy_surveys/full/3b92cb48c2a042c0be14626d/'
              'ejecuciones/20261017T061453-57c4f72b169741c9b126cc7c3e8d3015/'
              'checkpoints/00085.json')
VERIFICAR_CONTENIDO = False  # True: leer ~20.44 GiB para recalcular SHA-256.


def auditar_gcp(cliente, esperado, checkpoint_sha, contenido=False):
    bucket = cliente.get_bucket(BUCKET, timeout=120)
    checkpoint = bucket.get_blob(CHECKPOINT, timeout=120)
    if checkpoint is None:
        raise FileNotFoundError('Checkpoint ausente en GCP')
    remoto = checkpoint.download_as_bytes(if_generation_match=int(checkpoint.generation),
                                         checksum='crc32c', timeout=120)
    if hashlib.sha256(remoto).hexdigest() != checkpoint_sha:
        raise ValueError('El checkpoint remoto difiere del archivo compartido; detener y revisar')
    issues, artifacts = [], {}
    for result in esperado['objetos'].values():
        for artifact in result.get('artefactos', []):
            key = artifact['key']
            if key in artifacts and artifacts[key] != artifact:
                raise ValueError('Artefacto contradictorio en manifiesto: '+key)
            artifacts[key] = artifact
    prefixes = sorted({key.rsplit('/',1)[0]+'/' for key in artifacts})
    found, extra = {}, []
    for prefix in prefixes:
        for blob in cliente.list_blobs(BUCKET, prefix=prefix, timeout=120):
            if blob.name in artifacts:
                found[blob.name] = blob
            else:
                extra.append(blob.name)  # Pueden pertenecer a otras ejecuciones; no borrar.
    verified = 0
    for i,(key,artifact) in enumerate(artifacts.items(),1):
        blob = found.get(key)
        if blob is None:
            issues.append({'key':key,'problema':'ausente'})
            continue
        if int(blob.size) != artifact['bytes']:
            issues.append({'key':key,'problema':'tamano_distinto','gcs':int(blob.size),
                           'manifiesto':artifact['bytes']})
        if (blob.metadata or {}).get('sha256') != artifact['sha256']:
            issues.append({'key':key,'problema':'sha256_metadato_distinto_o_ausente'})
        if not blob.crc32c:
            issues.append({'key':key,'problema':'crc32c_ausente'})
        if contenido:
            try:
                data=blob.download_as_bytes(if_generation_match=int(blob.generation),
                                            checksum='crc32c',timeout=120)
                if hashlib.sha256(data).hexdigest() != artifact['sha256']:
                    issues.append({'key':key,'problema':'sha256_contenido_distinto'})
                else:
                    verified += 1
            except Exception as exc:
                issues.append({'key':key,'problema':'fallo_lectura_integridad','detalle':str(exc)})
        if i % 1000 == 0:
            print(f'Comprobados {i}/{len(artifacts)}; incidencias: {len(issues)}',flush=True)
    return dict(fecha_utc=datetime.now(timezone.utc).isoformat(), bucket=BUCKET,
                region=bucket.location, region_correcta=bucket.location.lower()=='us-central1',
                checkpoint=CHECKPOINT, checkpoint_sha256=checkpoint_sha,
                checkpoint_coincide=True, modo='contenido_sha256_crc32c' if contenido else 'metadatos',
                esperados=len(artifacts), encontrados=len(found),
                conteo_por_prefijo=dict(Counter(k.split('/')[0] for k in found)),
                bytes_encontrados=sum(int(b.size) for b in found.values()),
                contenidos_verificados=verified, incidencias=issues,
                objetos_adicionales=extra,
                estados_catalogo=esperado['estadisticas']['estados_filas'],
                nota='Metadatos coincidentes no equivalen a recalcular checksum de contenido. '
                     'Lectura sin snapshot global; se fijan generaciones al descargar. '
                     'Objetos adicionales no son por sí mismos un error.')
