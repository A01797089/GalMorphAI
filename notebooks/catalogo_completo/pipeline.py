"""GalMorphAI: funciones incorporadas al notebook; importar no realiza E/S remota."""
import io, json, hashlib, time, uuid, warnings, threading, random, platform
from decimal import Decimal, InvalidOperation
from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from importlib.metadata import version
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.coordinates import SkyCoord
import astropy.units as u


def ahora():
    return datetime.now(timezone.utc).isoformat()


def serializar(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


# Configuración científica heredada del piloto corregido. Alterarla crea otro namespace.
CIENCIA = dict(version='1.0.2', capa='ls-dr10', bandas='grz', tamano=256,
               escala=0.262, max_no_finita=0.05, tol_centro=2.0,
               endpoint='https://www.legacysurvey.org/viewer/fits-cutout',
               columnas={'ra': 'ra', 'dec': 'dec', 'label': 'anillos'},
               etiquetas=['0', '2', '4', '8', '12', '16'], separador=',',
               normalizacion='asinh((x-mediana)/(1.4826*MAD)); sin clipping')


def codigo_etiqueta(value):
    # Comparar sólo el valor numérico exacto. Nunca redondear ni binarizar.
    # El texto original permanece intacto en etiqueta_original y original.
    try:
        number = Decimal(str(value).strip())
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError('Etiqueta no entera o no finita')
        if number not in {Decimal(v) for v in (0, 2, 4, 8, 12, 16)}:
            raise ValueError('Código de etiqueta no documentado')
        return str(int(number))
    except (InvalidOperation, TypeError) as exc:
        raise ValueError('Etiqueta no numérica') from exc


def preparar_catalogo(data, cfg, esperado=8527):
    # Leer como texto preserva TODOS los valores y códigos del CSV, sin binarización.
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False,
                     sep=cfg['separador'])
    if len(df) != esperado:
        raise ValueError(f'Se esperaban {esperado} filas; se encontraron {len(df)}')
    cols = cfg['columnas']
    if len(set(cols.values())) != 3 or not set(cols.values()) <= set(df.columns):
        raise ValueError(f'Revisar mapeo de columnas. Disponibles: {list(df.columns)}')
    records, errors = [], []
    for pos, row in enumerate(df.to_dict('records')):
        reasons = []
        try:
            ra, dec = float(row[cols['ra']]), float(row[cols['dec']])
            if not np.isfinite([ra, dec]).all() or not (0 <= ra < 360 and -90 <= dec <= 90):
                reasons.append('coordenadas_fuera_de_rango')
        except (ValueError, TypeError):
            ra, dec = None, None
            reasons.append('coordenadas_no_numericas')
        label = row[cols['label']]  # Texto exacto; no inferir bitmask ni ordinalidad.
        try:
            label_code = codigo_etiqueta(label)
            if label_code not in {codigo_etiqueta(v) for v in cfg['etiquetas']}:
                raise ValueError('Etiqueta fuera de configuración')
        except ValueError:
            reasons.append('etiqueta_no_documentada')
        if reasons:
            errors.append(dict(indice_fila=pos, motivos=reasons, original=row))
            continue
        obj = sha(f'{ra:.17g},{dec:.17g}'.encode())[:24]  # Mismo ID que el piloto.
        records.append(dict(indice_fila=pos, objeto_id=obj, ra=ra, dec=dec,
                            etiqueta_original=label, codigo_etiqueta=label_code, original=row))
    if errors:
        counts = dict(Counter(reason for e in errors for reason in e['motivos']))
        examples = [{**{k: e['original'][v] for k,v in cols.items()},
                     'motivos': e['motivos']} for e in errors[:3]]
        exc = ValueError(f'{len(errors)} filas inválidas. Causas: {counts}. '
                         f'Ejemplos: {examples}. No se omiten filas.')
        exc.detalle = errors
        raise exc
    groups = {}
    for r in records:
        groups.setdefault(r['objeto_id'], []).append(r)
    conflicts = [k for k, rows in groups.items() if len({r['codigo_etiqueta'] for r in rows}) > 1]
    if conflicts:
        raise ValueError(f'Coordenadas con etiquetas contradictorias: {conflicts[:20]}')
    # No eliminar filas: el reporte sigue teniendo 8527; sólo se comparte imagen por coordenadas.
    return records, dict(filas=len(records), objetos_unicos=len(groups),
                        filas_duplicadas=len(records)-len(groups),
                        etiquetas=dict(Counter(r['etiqueta_original'] for r in records)))


class GCSStore:
    """Creación exclusiva. Nunca reemplaza ni borra objetos, tampoco al detectar corrupción."""
    def __init__(self, bucket):
        self.bucket = bucket

    def get(self, key):
        blob = self.bucket.get_blob(key, timeout=120)
        if blob is None:
            return None
        data = blob.download_as_bytes(if_generation_match=int(blob.generation),
                                      timeout=120, checksum='crc32c')
        expected = (blob.metadata or {}).get('sha256')
        if expected and sha(data) != expected:
            raise ValueError(f'Checksum SHA-256 inválido: {key}')
        return data

    def put(self, key, data, content_type='application/json'):
        from google.api_core.exceptions import PreconditionFailed
        blob = self.bucket.blob(key)
        blob.metadata = {'sha256': sha(data)}
        try:
            # checksum=None evita que el SDK intente borrar un objeto si falla la
            # verificación resumable. Se verifica inmediatamente mediante lectura CRC32C+SHA.
            blob.upload_from_string(data, content_type=content_type, if_generation_match=0,
                                    checksum=None, timeout=120)
        except PreconditionFailed:
            pass
        if self.get(key) != data:
            raise RuntimeError(f'Conflicto/corrupción en objeto inmutable: {key}; conservar y revisar')
        return {'key': key, 'sha256': sha(data), 'bytes': len(data)}


class Limiter:
    """Límite GLOBAL entre hilos y pausa compartida tras 429/5xx."""
    def __init__(self, interval=1.0, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            self.sleep(max(0.0, self.next-self.clock()))
            self.next = self.clock()+self.interval

    def defer(self, seconds):
        with self.lock:
            self.next = max(self.next, self.clock()+seconds)


def retry_after(value):
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp()-time.time())
        except (ValueError, TypeError, OverflowError):
            return 0.0


class DownloadError(RuntimeError):
    def __init__(self, history):
        super().__init__('No se obtuvo un FITS tras los intentos permitidos')
        self.detalle = history


class Downloader:
    def __init__(self, cfg, limiter=None, get=requests.get, attempts=5):
        self.cfg, self.limiter, self.get, self.attempts = cfg, limiter or Limiter(), get, attempts

    def __call__(self, row):
        c = self.cfg
        url = requests.Request('GET', c['endpoint'], params=dict(
            ra=row['ra'], dec=row['dec'], layer=c['capa'], bands=c['bandas'],
            size=c['tamano'], pixscale=c['escala'])).prepare().url
        history = []
        for attempt in range(self.attempts):
            self.limiter.wait()
            status, pause = None, 0.0
            try:
                with self.get(url, stream=True, timeout=(15, 120),
                              headers={'User-Agent': 'GalMorphAI/1.0 scientific-catalog'}) as response:
                    status = response.status_code
                    pause = retry_after(response.headers.get('Retry-After'))
                    response.raise_for_status()
                    parts, size = [], 0
                    for part in response.iter_content(65536):
                        size += len(part)
                        if size > 25*1024**2:
                            raise ValueError('Respuesta mayor que 25 MiB')
                        parts.append(part)
                    data = b''.join(parts)
                    if not data.startswith(b'SIMPLE  ='):
                        raise ValueError('Respuesta no FITS: posible HTML/error; cobertura no confirmada')
                    history.append(dict(intento=attempt+1, http=status, resultado='recibido'))
                    return data, dict(url=url, url_final=response.url, recibido_utc=ahora(),
                                      intentos=history, sha256=sha(data))
            except (requests.RequestException, ValueError) as exc:
                history.append(dict(intento=attempt+1, http=status, error=str(exc)))
                if status is not None and 400 <= status < 500 and status not in (408, 429):
                    break
                if status in (408, 429) or (status is not None and status >= 500) or attempt+1 < self.attempts:
                    # No recortar Retry-After del servidor, incluso si es mayor que el backoff.
                    self.limiter.defer(max(pause, min(60, 2**(attempt+1))+random.uniform(0, 1)))
        raise DownloadError(history)


# En Python/Colab catch_warnings puede compartir estado global entre hilos.
# Serializar validación evita atribuir advertencias al objeto equivocado.
WCS_VALIDATION_LOCK = threading.RLock()


def validar_y_preprocesar(data, row, cfg):
    with WCS_VALIDATION_LOCK:
        return _validar_y_preprocesar(data, row, cfg)


def _validar_y_preprocesar(data, row, cfg):
    n = cfg['tamano']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with fits.open(io.BytesIO(data), memmap=False, checksum=True) as hdus:
            hdus.verify('exception')
            for h in hdus:
                if 'CHECKSUM' in h.header and h.verify_checksum() != 1:
                    raise ValueError('FITS CHECKSUM inválido')
                if 'DATASUM' in h.header and h.verify_datasum() != 1:
                    raise ValueError('FITS DATASUM inválido')
            cubes = [h for h in hdus if h.data is not None and h.data.ndim == 3]
            if len(cubes) != 1 or cubes[0].data.shape != (3, n, n):
                raise ValueError('Se requiere un cubo (3, tamaño, tamaño)')
            h = cubes[0]
            header = h.header.copy()
            cube = np.array(h.data, dtype=np.float32)
            bands = [str(header.get(f'BAND{i}', '')).strip().lower() for i in range(3)]
            if bands != list(cfg['bandas']):
                raise ValueError(f'BAND0..2 no confirman grz: {bands}')
            w = WCS(header).celestial
            if not w.has_celestial:
                raise ValueError('WCS celeste ausente')
            target = SkyCoord(row['ra']*u.deg, row['dec']*u.deg)
            x, y = w.world_to_pixel(target)
            sep = float(w.pixel_to_world((n-1)/2, (n-1)/2).separation(target).arcsec)
            scale = np.asarray(proj_plane_pixel_scales(w))*3600
            if (not np.isfinite([x,y,sep,*scale]).all() or
                not (-.5 <= x < n-.5 and -.5 <= y < n-.5) or
                sep > cfg['tol_centro'] or not np.allclose(scale, cfg['escala'], rtol=.05)):
                raise ValueError('WCS: centro/escala no coincide con la solicitud')
    # Sólo esta corrección conocida es informativa DESPUÉS de superar las
    # comprobaciones de WCS. Otras categorías/mensajes siguen bloqueando QC.
    informational, alerts = [], []
    for warning in caught:
        message = str(warning.message)
        if issubclass(warning.category, FITSFixedWarning) and message == "'cdfix' made the change 'Success'.":
            informational.append(message)
        else:
            alerts.append(message)
    stats, normalized = [], np.zeros_like(cube)
    mask = (~np.isfinite(cube)).astype(np.uint8)
    mask |= (cube == 0).astype(np.uint8)*2
    no_coverage = []
    for i, band in enumerate(bands):
        valid = np.isfinite(cube[i]); finite = cube[i][valid].astype(float)
        bad = float(1-valid.mean()); zeros = float(np.mean(cube[i] == 0))
        stat = dict(banda=band, fraccion_no_finita=bad, fraccion_cero=zeros,
                    nan=int(np.isnan(cube[i]).sum()), inf=int(np.isinf(cube[i]).sum()))
        if not finite.size or np.all(finite == 0):
            no_coverage.append(band)
        if bad > cfg['max_no_finita'] or zeros > .5 or not finite.size or np.ptp(finite) == 0:
            alerts.append(f'{band}: señal/cobertura insuficiente; revisar')
        if finite.size:
            median = float(np.median(finite)); mad = float(np.median(np.abs(finite-median)))
            denom = 1.4826*mad
            stat.update(mediana=median, mad=mad, p01=float(np.percentile(finite,1)),
                        p99=float(np.percentile(finite,99)), std=float(np.std(finite)))
            if denom > 0:
                normalized[i][valid] = np.arcsinh((finite-median)/denom).astype(np.float32)
            else:
                alerts.append(f'{band}: MAD nulo; normalización no utilizable')
        stats.append(stat)
    state = 'posible_sin_cobertura' if no_coverage else ('revisar' if alerts else 'aprobado')
    qc = dict(estado=state, bandas=stats, avisos=alerts, avisos_informativos=informational, bandas_sin_senal=no_coverage,
              cobertura='heurística; ceros no prueban ausencia, requiere invvar/nexp o inspección',
              wcs=dict(separacion_arcsec=sep, escala_arcsec=scale.tolist()),
              bunit=header.get('BUNIT', 'no declarada'))
    if state != 'aprobado':
        return qc, None
    header['HIERARCH GM RAW SHA256'] = sha(data)
    header['HIERARCH GM PIPELINE'] = cfg['version']
    header.add_history('GalMorphAI: float32; non-finite pixels retained; no resizing or background subtraction.')
    nh = w.to_header(); nh['BUNIT'] = 'dimensionless'
    for i, band in enumerate(bands): nh[f'BAND{i}'] = band
    nh['METHOD'] = 'ASINH_MAD'
    for i, st in enumerate(stats):
        nh[f'MED{i}'] = st['mediana']; nh[f'MAD{i}'] = st['mad']
    mh = w.to_header(); mh['BIT0'] = 'nonfinite'; mh['BIT1'] = 'zero (not necessarily invalid)'
    output = io.BytesIO()
    output_hdus = fits.HDUList([fits.PrimaryHDU(cube, header=header),
                  fits.ImageHDU(mask, header=mh, name='MASK'),
                  fits.ImageHDU(normalized, header=nh, name='NORMALIZED')])
    for hdu in output_hdus:
        hdu.add_checksum(when='GalMorphAI v1 deterministic')
    output_hdus.writeto(output, checksum=False)
    return qc, output.getvalue()


class Pipeline:
    def __init__(self, store, cfg, catalog_bytes, catalog_provenance, local_dir,
                 download=None, expected=8527, batch_size=100, workers=2):
        if not 1 <= workers <= 4 or not 1 <= batch_size <= 1000:
            raise ValueError('Concurrencia 1..4 y lote 1..1000')
        if not 1 <= cfg['tamano'] <= 512 or cfg['escala'] <= 0:
            raise ValueError('Tamaño 1..512; escala positiva')
        self.store, self.cfg, self.catalog = store, cfg, catalog_bytes
        self.rows, self.summary = preparar_catalogo(catalog_bytes, cfg, expected)
        self.provenance = catalog_provenance
        self.id = sha(serializar(dict(ciencia=cfg, catalogo_sha256=sha(catalog_bytes))))[:24]
        request_cfg = {k: cfg[k] for k in ('capa','bandas','tamano','escala','endpoint')}
        self.raw_id = sha(serializar(request_cfg))[:24]
        self.meta = f'metadata/legacy_surveys/full/{self.id}/'
        self.raw = f'raw/legacy_surveys/full/{self.raw_id}/'
        self.processed = f'processed/v1/{self.id}/'
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex
        self.local = Path(local_dir)/self.id/self.run_id
        self.download = download or Downloader(cfg)
        self.batch_size, self.workers = batch_size, workers

    def event(self, row, state, **fields):
        ev = dict(objeto_id=row['objeto_id'], estado=state, fecha_utc=ahora(),
                  ejecucion=self.run_id, pipeline=self.id, **fields)
        key = f"eventos/{row['objeto_id']}/{uuid.uuid4().hex}.json"
        data = serializar(ev)
        self.local.mkdir(parents=True, exist_ok=True)
        # Nombre único; no se sobrescribe ningún archivo local.
        with (self.local/(uuid.uuid4().hex+'.json')).open('xb') as f: f.write(data)
        self.store.put(self.meta+key, data)  # Fallar aquí detiene la planificación de lotes.
        return ev

    def done(self, row):
        data = self.store.get(self.meta+'objetos/'+row['objeto_id']+'.json')
        if data is None: return None
        result = json.loads(data)
        for artifact in result['artefactos']:
            content = self.store.get(artifact['key'])
            if content is None or sha(content) != artifact['sha256']:
                raise RuntimeError('Manifiesto sin artefacto íntegro: '+artifact['key'])
        return result

    def process(self, row):
        existing = self.done(row)
        if existing: return existing
        self.event(row, 'iniciado')
        artifacts = []
        try:
            key = self.raw+row['objeto_id']+'.fits'
            data = self.store.get(key)
            source = {'origen':'gcs_reanudado', 'key':key}
            if data is None:
                data, source = self.download(row)
                source['origen'] = 'legacy_surveys'
                # Persistir provenance ANTES del original para resistir interrupciones.
                self.event(row, 'descargado', transferencia=source, raw_sha256=sha(data))
                artifacts.append(self.store.put(key, data, 'application/fits'))
            else:
                artifacts.append(dict(key=key, sha256=sha(data), bytes=len(data)))
            qc, derived = validar_y_preprocesar(data, row, self.cfg)
            if derived is not None:
                artifacts.append(self.store.put(self.processed+row['objeto_id']+'.fits', derived, 'application/fits'))
            result = dict(objeto_id=row['objeto_id'], estado=qc['estado'], qc=qc,
                          artefactos=artifacts, transferencia=source,
                          pipeline=self.id, catalogo_sha256=sha(self.catalog))
        except Exception as exc:
            return self.event(row, 'error', tipo_error=type(exc).__name__, error=str(exc),
                              detalle=getattr(exc,'detalle',None), artefactos=artifacts)
        # Commit final inmutable, fuera del try: fallo de persistencia detiene ejecución.
        self.store.put(self.meta+'objetos/'+row['objeto_id']+'.json', serializar(result))
        return result

    def report(self, results, selected, completed_batches):
        rows = []
        for row in self.rows:
            r = results.get(row['objeto_id'], {})
            rows.append(dict(indice_fila=row['indice_fila'], objeto_id=row['objeto_id'],
                etiqueta_original=row['etiqueta_original'],
                estado=r.get('estado','pendiente'), error=r.get('error',''),
                original_json=json.dumps(row['original'],ensure_ascii=False)))
        frame = pd.DataFrame(rows)
        stats = dict(filas=len(rows), objetos_seleccionados=len(selected),
                     estados_filas=frame.estado.value_counts().to_dict(),
                     estados_objetos=dict(Counter(r['estado'] for r in results.values())),
                     lotes_completados=completed_batches,
                     bytes_artefactos=sum(a['bytes'] for r in results.values() for a in r.get('artefactos',[])))
        name = self.meta+f'ejecuciones/{self.run_id}/checkpoints/{completed_batches:05d}'
        self.store.put(name+'.json', serializar(dict(estadisticas=stats, objetos=results)))
        self.store.put(name+'.csv',frame.to_csv(index=False).encode(), 'text/csv')
        self.store.put(name+'-errores.json',serializar([r for r in results.values() if r['estado']=='error']))
        return frame, stats

    def run(self, mode='dry-run', authorization='', approval_key=''):
        unique = list({r['objeto_id']:r for r in self.rows}.values())
        if mode == 'dry-run':
            # Cero llamadas al store, cero HTTP, cero escrituras.
            return dict(pipeline=self.id, resumen=self.summary, lotes=int(np.ceil(len(unique)/self.batch_size)),
                        primer_lote=[r['objeto_id'] for r in unique[:self.batch_size]],
                        raw=self.raw, processed=self.processed)
        if mode not in ('inicial','completo') or authorization != f'AUTORIZO {mode.upper()} {self.id}':
            raise PermissionError('Se requiere autorización explícita para este modo y pipeline')
        if mode == 'completo':
            approved = self.store.get(approval_key) if approval_key.startswith(self.meta+'aprobaciones/') else None
            if not approved: raise PermissionError('Falta aprobación persistida del lote inicial')
            evidence = json.loads(approved)
            if (evidence.get('pipeline') != self.id or evidence.get('revisado') is not True or
                evidence.get('objetos') != [r['objeto_id'] for r in unique[:self.batch_size]]):
                raise PermissionError('Aprobación incompatible')
            for row in unique[:self.batch_size]:
                if self.done(row) is None: raise PermissionError('Lote inicial incompleto')
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex
        self.local = self.local.parent/self.run_id
        selected = unique[:self.batch_size] if mode == 'inicial' else unique
        self.store.put(self.meta+'configuracion.json',serializar(self.cfg))
        self.store.put(self.meta+'catalogo.csv',self.catalog,'text/csv')
        self.store.put(self.meta+f'ejecuciones/{self.run_id}/provenance.json',serializar(dict(
            inicio=ahora(), catalogo=self.provenance, python=platform.python_version(),
            versiones={p:version(p) for p in ('numpy','pandas','astropy','requests','google-cloud-storage')},
            modo=mode, lote=self.batch_size, concurrencia=self.workers,
            ciencia=self.cfg, catalogo_sha256=sha(self.catalog))))
        # Reconstruir estado para TODAS las filas, aunque esta ejecución sea sólo inicial.
        results = {}
        for row in unique:
            result = self.done(row)
            if result: results[row['objeto_id']] = result
        pending = [r for r in selected if r['objeto_id'] not in results]
        batches = 0
        for start in range(0,len(pending),self.batch_size):
            batch = pending[start:start+self.batch_size]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [pool.submit(self.process,row) for row in batch]
                for future in as_completed(futures):
                    result = future.result()  # No ocultar fallos de persistencia.
                    results[result['objeto_id']] = result
            batches += 1
            frame, stats = self.report(results,selected,batches)
            print('Lote',batches,stats['estados_filas'])
        if not batches: frame, stats = self.report(results,selected,0)
        return frame, stats

    def approve_initial(self, confirmation):
        if confirmation != f'REVISE LOTE INICIAL {self.id}':
            raise PermissionError('Confirmar revisión manual del lote inicial')
        initial = list({r['objeto_id']:r for r in self.rows}.values())[:self.batch_size]
        evidence = [self.done(r) for r in initial]
        if not all(evidence): raise ValueError('Lote inicial incompleto: resolver errores primero')
        key = self.meta+'aprobaciones/'+uuid.uuid4().hex+'.json'
        self.store.put(key,serializar(dict(pipeline=self.id,revisado=True,fecha=ahora(),
                                         objetos=[r['objeto_id'] for r in initial],
                                         estados=dict(Counter(r['estado'] for r in evidence)))))
        return key
