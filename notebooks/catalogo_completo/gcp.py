# Conexión real con Colab o credenciales de aplicación en un runtime GCP.
def conectar_gcp(proyecto, bucket_name, catalogo, region='us-central1',
                  entorno='Colab', client=None):
    from google.api_core.exceptions import Forbidden, NotFound, Unauthorized
    if client is None:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
        from google.cloud import storage
        if entorno == 'Colab':
            try:
                from google.colab import auth
            except ImportError as exc:
                raise RuntimeError('Este runtime no es Colab; seleccionar entorno ADC.') from exc
            auth.authenticate_user(project_id=proyecto)
        elif entorno != 'ADC':
            raise ValueError('Entorno debe ser Colab o ADC')
        try:
            credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
        except DefaultCredentialsError as exc:
            raise RuntimeError('Faltan credenciales ADC. En GCP usar una cuenta adjunta al runtime; '
                               'en Colab seleccionar Colab y completar el inicio de sesión.') from exc
        client = storage.Client(project=proyecto, credentials=credentials)
    try:
        bucket = client.get_bucket(bucket_name, timeout=120)
        if (bucket.location or '').lower() != region.lower():
            raise ValueError(f'Región del bucket: {bucket.location}; esperada: {region}')
        permissions = bucket.test_iam_permissions(
            ['storage.objects.get', 'storage.objects.create'], timeout=120)
        blob = bucket.get_blob(catalogo, timeout=120)
        if blob is None:
            raise FileNotFoundError(f'No existe gs://{bucket_name}/{catalogo}')
        generation = int(blob.generation)
        data = blob.download_as_bytes(if_generation_match=generation,
                                      checksum='crc32c', timeout=120)
    except (Forbidden, Unauthorized) as exc:
        raise PermissionError('GCP rechazó el acceso. Revisar la cuenta autenticada, '
            'storage.buckets.get, storage.objects.get y storage.objects.create en el bucket. '
            'No se modificaron permisos ni se creó infraestructura.') from exc
    except NotFound as exc:
        raise FileNotFoundError(f'Bucket o catálogo no encontrado: gs://{bucket_name}/{catalogo}') from exc
    provenance = dict(uri=f'gs://{bucket_name}/{catalogo}', generacion=generation,
                      sha256=sha(data), region=bucket.location, proyecto_cliente=proyecto)
    diagnosis = dict(bucket=bucket_name, region=bucket.location, bytes_catalogo=len(data),
                     permisos_confirmados=sorted(permissions),
                     escritura_preautorizada='storage.objects.create' in permissions,
                     nota='Comprobación IAM sin escritura de prueba; políticas condicionales pueden limitar operaciones.')
    return GCSStore(bucket), data, provenance, diagnosis


def ejecutar_en_gcp(pipeline, mode, authorized=False, approval_key=''):
    # Esta función sólo acepta un consentimiento explícito desde la celda del usuario.
    if authorized is not True:
        return None
    if pipeline is None or not isinstance(pipeline.store, GCSStore):
        raise RuntimeError('Primero conectar el bucket y validar el catálogo en la sección 7.')
    if mode not in ('inicial', 'completo'):
        raise ValueError('Modo de descarga no reconocido')
    result = pipeline.run(mode, f'AUTORIZO {mode.upper()} {pipeline.id}', approval_key)
    print('Reportes y checkpoints:', f'gs://{pipeline.store.bucket.name}/{pipeline.meta}ejecuciones/{pipeline.run_id}/checkpoints/')
    print('Originales:', f'gs://{pipeline.store.bucket.name}/{pipeline.raw}')
    print('Derivados:', f'gs://{pipeline.store.bucket.name}/{pipeline.processed}')
    return result
