#@title Preparar CNN y ViT para Avance 4 (opcional; ejecutar después de cargar las tablas)
PREPARAR_IMAGENES = False #@param {type:"boolean"}
AUTORIZAR_DESCARGA_PESOS = False #@param {type:"boolean"}
AUTORIZAR_LECTURA_FITS_GCP = False #@param {type:"boolean"}
DIRECTORIO_FITS_LOCAL = '' #@param {type:"string"}
CACHE_VISION = '/content/galmorphai_cache_vision' #@param {type:"string"}
DISPOSITIVO_VISION = 'cpu' #@param ["cpu", "cuda"]
LOTE_VISION = 8 #@param {type:"integer"}
# El test ya fue inspeccionado en el experimento previo: preservar esta advertencia.
CONFIG_MODELO['test_previamente_inspeccionado'] = True
if PREPARAR_IMAGENES:
    if datos_modelo is None:raise ValueError('Primero cargar el checkpoint completo de features')
    if not DIRECTORIO_FITS_LOCAL.strip() and not AUTORIZAR_LECTURA_FITS_GCP:
        raise ValueError('Indicar carpeta local de FITS o autorizar lectura GCP')
    import subprocess,sys
    subprocess.check_call([sys.executable,'-m','pip','install','-q','torch>=2.5,<3','torchvision>=0.20,<1','astropy>=6,<8'])
    if AUTORIZAR_LECTURA_FITS_GCP and not DIRECTORIO_FITS_LOCAL.strip():
        import google.auth
        from google.cloud import storage
        if cliente_modelo is None:
            if ENTORNO=='Colab':
                from google.colab import auth
                auth.authenticate_user(project_id=PROYECTO)
            credentials,_=google.auth.default()
            cliente_modelo=storage.Client(project=PROYECTO,credentials=credentials)
        bucket_vision=cliente_modelo.get_bucket(BUCKET,timeout=120)
        if bucket_vision.location.lower()!='us-central1':raise ValueError('Región inesperada')
    def leer_fits_vision(key):
        if not key.startswith('processed/v1/') or '..' in Path(key).parts:raise ValueError('Ruta FITS no permitida')
        if DIRECTORIO_FITS_LOCAL.strip():
            return (Path(DIRECTORIO_FITS_LOCAL)/key).read_bytes()
        blob=bucket_vision.get_blob(key,timeout=120)
        if blob is None:raise FileNotFoundError(key)
        return blob.download_as_bytes(if_generation_match=int(blob.generation),checksum='crc32c',timeout=120)
    datos_modelo,columnas_vision,procedencia_vision=prepare_vision(
        datos_modelo,json.loads(json_bytes),leer_fits_vision,CACHE_VISION,
        allow_weights=AUTORIZAR_DESCARGA_PESOS,device=DISPOSITIVO_VISION,batch_size=LOTE_VISION)
    CONFIG_MODELO['image_features']=columnas_vision
    CONFIG_MODELO['vision_provenance']=procedencia_vision
    print('Preparados ocho modelos individuales. La celda de entrenamiento seleccionará y ajustará los dos mejores entre los ocho.')
    display(pd.DataFrame([{'Modelo':name,'Dimensiones':len(cols),
        'Tiempo extractor en esta ejecución (s)':procedencia_vision['backbone_seconds'][name]}
        for name,cols in columnas_vision.items()]))
else:
    print('Preparación CNN/ViT desactivada; sin instalación adicional, lectura FITS ni descarga de pesos.')
