"""Modelado binario GalMorphAI; sin ejecución automática al importar."""
import io,json,hashlib,uuid,platform
from pathlib import Path
from decimal import Decimal,InvalidOperation
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (average_precision_score,roc_auc_score,balanced_accuracy_score,
    precision_score,recall_score,f1_score,confusion_matrix,precision_recall_curve,roc_curve)
from sklearn.inspection import permutation_importance
import joblib

LABEL_MAP={0:'ninguno',2:'nuclear',4:'interno',8:'externo',12:'interno+externo',16:'parcial'}
SHAPE_SUFFIXES=['r20_over_R','r50_over_R','r80_over_R','concentration_fixed',
 'gini_fixed','asymmetry_fixed','axis_ratio_moments','centroid_offset_over_R',
 'inner_fraction','outer_edge_fraction','radial_peak_over_R','radial_peak_contrast']+[
 f'radial_{i:02d}_relative' for i in range(16)]
PREDICTORS=[b+'_'+s for b in 'grz' for s in SHAPE_SUFFIXES]
MODEL_CFG=dict(version='1.0.0',seed=42,test_fraction=.2,folds=5,
               rf_trees=400,xgb_trees=300,n_jobs=2,min_per_class=30,
               objetivo='0=sin_anillo;2,4,8,12,16=con_anillo',
               seleccion='AP media validacion cruzada',umbral='F1 OOF entrenamiento')


def msha(data):return hashlib.sha256(data).hexdigest()
def mjson(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()


def label_code(value):
    try:
        d=Decimal(str(value).strip())
        if not d.is_finite() or d not in [Decimal(x) for x in LABEL_MAP]:raise ValueError('Código desconocido')
        return int(d)
    except InvalidOperation as e:raise ValueError('Etiqueta no numérica') from e


def load_dataset(csv_bytes,report_bytes,expected_rows=8527):
    report=json.loads(report_bytes)
    # Preservar IDs y etiquetas originales como texto; convertir sólo predictores explícitos.
    df=pd.read_csv(io.BytesIO(csv_bytes),dtype=str,keep_default_na=False)
    required={'objeto_id','indice_fila','etiqueta_original','estado_features',
              'estado_preprocesamiento',*PREDICTORS}
    if not required<=set(df.columns):raise ValueError('Faltan columnas de features: '+str(sorted(required-set(df.columns))))
    if len(df)!=expected_rows or report['resumen']['filas']!=expected_rows:
        raise ValueError('Número de filas incompatible con el catálogo')
    if df.indice_fila.duplicated().any() or df.objeto_id.eq('').any():raise ValueError('Índices repetidos o IDs vacíos')
    states=df.estado_features.value_counts().to_dict()
    if states!=report['resumen']['estados']:raise ValueError('CSV y JSON tienen estados distintos; usar el mismo checkpoint')
    if states.get('pendiente_features',0)>0:
        raise ValueError(f"Faltan {states['pendiente_features']} filas por extraer. Terminar notebook 02 con LIMITE=0.")
    allowed={'extraido','revisar_features','error_features','sin_imagen_aprobada'}
    if not set(states)<=allowed:raise ValueError('Estados desconocidos')
    df['anillos_codigo']=df.etiqueta_original.map(label_code)
    df['tipo_anillo']=df.anillos_codigo.map(LABEL_MAP)
    df['target_binario']=(df.anillos_codigo!=0).astype(int)
    for col in PREDICTORS:
        # Blancos son nulos legítimos; texto no numérico e infinito se rechazan.
        values=pd.to_numeric(df[col].replace('',np.nan),errors='raise')
        if np.isinf(values.to_numpy(dtype=float)).any():raise ValueError('Feature infinita: '+col)
        df[col]=values.astype(float)
    # Contrastar valores elegibles con el JSON hermano, no sólo su recuento.
    for row in df.loc[df.estado_features.isin(['extraido','revisar_features'])].to_dict('records'):
        result=report['resultados'].get(row['objeto_id'])
        if not result or result['estado']!=row['estado_features']:raise ValueError('Objeto ausente/incompatible en JSON')
        for col in PREDICTORS:
            v=result['features'].get(col);actual=row[col]
            if v is None:
                if not pd.isna(actual):raise ValueError('CSV/JSON difieren en nulo: '+col)
            elif not np.isclose(actual,float(v),rtol=1e-12,atol=1e-14,equal_nan=False):
                raise ValueError('CSV/JSON difieren en feature: '+col)
    # El baseline excluye casos QC pendientes de revisión; registra todas las exclusiones.
    excluded=df.loc[df.estado_features!='extraido'].copy()
    eligible=df.loc[df.estado_features=='extraido'].copy()
    if not eligible.estado_preprocesamiento.eq('aprobado').all():raise ValueError('Features sin preprocesamiento aprobado')
    if (df.groupby('objeto_id').anillos_codigo.nunique()>1).any():raise ValueError('Etiquetas contradictorias por objeto')
    if (df.groupby('objeto_id').estado_features.nunique()>1).any():raise ValueError('Estados contradictorios por objeto')
    for _,group in eligible.groupby('objeto_id'):
        if len(group)>1 and not group[PREDICTORS].eq(group[PREDICTORS].iloc[0]).fillna(False).all().all():
            # Comparar NaN como iguales, sin aceptar diferencias numéricas.
            arr=group[PREDICTORS].to_numpy()
            if not np.allclose(arr,arr[0],rtol=0,atol=0,equal_nan=True):raise ValueError('Features contradictorias en duplicados')
    eligible=eligible.sort_values('objeto_id').drop_duplicates('objeto_id').reset_index(drop=True)
    coverage=pd.crosstab(df.tipo_anillo,df.estado_features).reindex(LABEL_MAP.values(),fill_value=0)
    summary=dict(filas_total=len(df),filas_excluidas=len(excluded),objetos_elegibles=len(eligible),
        duplicados_colapsados=int((df.estado_features=='extraido').sum()-len(eligible)),
        estados=states,clases_elegibles=eligible.target_binario.value_counts().to_dict(),
        codigos=LABEL_MAP,semantica_origen='Definición proporcionada y aceptada por el usuario, 17-10-2026',
        csv_sha256=msha(csv_bytes),json_sha256=msha(report_bytes))
    return eligible,excluded,coverage,summary


def split_dataset(df,cfg):
    counts=df.target_binario.value_counts()
    if set(counts.index)!={0,1} or counts.min()<cfg['min_per_class']:
        raise ValueError('Muestras insuficientes en alguna clase binaria')
    train,test=train_test_split(np.arange(len(df)),test_size=cfg['test_fraction'],
                               stratify=df.target_binario,random_state=cfg['seed'])
    if set(df.iloc[train].objeto_id)&set(df.iloc[test].objeto_id):raise ValueError('Objeto compartido entre train/test')
    return train,test


def make_model(name,cfg):
    if name=='RandomForest':
        model=RandomForestClassifier(n_estimators=cfg['rf_trees'],min_samples_leaf=2,
            max_features='sqrt',random_state=cfg['seed'],n_jobs=cfg['n_jobs'])
    elif name=='XGBoost':
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=cfg['xgb_trees'],max_depth=3,learning_rate=.05,
            subsample=.8,colsample_bytree=.8,reg_lambda=1,objective='binary:logistic',
            eval_metric='logloss',tree_method='hist',random_state=cfg['seed'],n_jobs=cfg['n_jobs'])
    else:raise ValueError(name)
    return Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('model',model)])


def fit_balanced(model,X,y):
    weights=compute_sample_weight('balanced',y) # Calculado sólo con el fold de entrenamiento.
    model.fit(X,y,model__sample_weight=weights)
    return model


def select_threshold(y,prob):
    thresholds=np.unique(np.r_[0.5,np.linspace(.05,.95,91)])
    scores=[f1_score(y,prob>=t,zero_division=0) for t in thresholds]
    # Desempate determinista: preferir umbral más próximo a 0.5.
    best=sorted(range(len(scores)),key=lambda i:(-scores[i],abs(thresholds[i]-.5),thresholds[i]))[0]
    return float(thresholds[best]),float(scores[best])


def metrics(y,prob,threshold):
    pred=(prob>=threshold).astype(int)
    return dict(average_precision=float(average_precision_score(y,prob)),
        roc_auc=float(roc_auc_score(y,prob)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),
        prevalencia_positiva=float(np.mean(y)))


def train_baselines(df,cfg):
    train_idx,test_idx=split_dataset(df,cfg)
    train=df.iloc[train_idx].copy();test=df.iloc[test_idx].copy()
    X=train[PREDICTORS];y=train.target_binario.to_numpy()
    folds=min(cfg['folds'],int(pd.Series(y).value_counts().min()))
    if folds<3:raise ValueError('Se necesitan al menos 3 folds')
    cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=cfg['seed']).split(X,y))
    scores,probs,details={},{},[]
    for name in ['RandomForest','XGBoost']:
        oof=np.full(len(train),np.nan);ap=[]
        for fold,(fit_idx,val_idx) in enumerate(cv,1):
            model=fit_balanced(make_model(name,cfg),X.iloc[fit_idx],y[fit_idx])
            p=model.predict_proba(X.iloc[val_idx])[:,1];oof[val_idx]=p
            value=float(average_precision_score(y[val_idx],p));ap.append(value)
            details.append(dict(modelo=name,fold=fold,average_precision=value,
                                n_train=len(fit_idx),n_valid=len(val_idx)))
            print(name,'fold',fold,'/',folds,'AP=',round(value,4),flush=True)
        if not np.isfinite(oof).all():raise ValueError('Predicciones OOF incompletas')
        scores[name]=float(np.mean(ap));probs[name]=oof
    winner=sorted(scores,key=lambda name:(-scores[name],name))[0]
    threshold,oof_f1=select_threshold(y,probs[winner])
    selected=fit_balanced(make_model(winner,cfg),X,y)
    # Sólo después de fijar modelo y umbral se consultan las predicciones del test.
    test_prob=selected.predict_proba(test[PREDICTORS])[:,1]
    test_metrics=metrics(test.target_binario.to_numpy(),test_prob,threshold)
    predictions=test[['objeto_id','etiqueta_original','anillos_codigo','tipo_anillo','target_binario']].copy()
    predictions['score_con_anillo']=test_prob
    predictions['prediccion_binaria']=(test_prob>=threshold).astype(int)
    subtype=[]
    for code,name in LABEL_MAP.items():
        sub=predictions[predictions.anillos_codigo==code]
        subtype.append(dict(codigo=code,tipo=name,n_test=len(sub),
            fraccion_clasificada_con_anillo=float(sub.prediccion_binaria.mean()) if len(sub) else None))
    # Importancias sólo en train mediante permutación sobre el modelo ajustado.
    # Diagnóstico descriptivo de train, NO estimación independiente de importancia/generalización.
    importance=permutation_importance(selected,X,y,scoring='average_precision',n_repeats=3,
                                     random_state=cfg['seed'],n_jobs=1)
    importance_table=pd.DataFrame(dict(feature=PREDICTORS,importance_train=importance.importances_mean,
                                      std_train=importance.importances_std)).sort_values('importance_train',ascending=False)
    split=df[['objeto_id','etiqueta_original','tipo_anillo']].copy();split['split']='train'
    split.loc[test.index,'split']='test'
    oof_table=train[['objeto_id','target_binario']].copy()
    for name,p in probs.items():oof_table[name+'_oof']=p
    summary=dict(modelo_elegido=winner,cv_average_precision=scores,umbral=threshold,
        f1_oof_para_umbral=oof_f1,metricas_test=test_metrics,por_tipo=subtype,
        n_train=len(train),n_test=len(test),folds=folds,
        nota='Score no calibrado. CV usada para selección: no es evaluación independiente. Test reservado.',
        sesgos='Split aleatorio por objeto, no espacial; no garantiza independencia de vecinos/regiones.')
    return dict(model=selected,summary=summary,cv=pd.DataFrame(details),split=split,
                test_predictions=predictions,oof=oof_table,importance=importance_table)


def save_training(result,excluded,coverage,input_summary,cfg,output_root):
    folder=Path(output_root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        with (folder/name).open('xb') as f:f.write(data)
    provenance=dict(config=cfg,entrada=input_summary,labels=LABEL_MAP,predictors=PREDICTORS,
        versiones={p:version(p) for p in ['numpy','pandas','scikit-learn','xgboost','joblib']},
        python=platform.python_version(),fecha_utc=datetime.now(timezone.utc).isoformat())
    save('provenance.json',mjson(provenance));save('metricas.json',mjson(result['summary']))
    for key in ['cv','split','test_predictions','oof','importance']:
        save(key+'.csv',result[key].to_csv(index=False).encode())
    save('excluidos.csv',excluded[['objeto_id','etiqueta_original','estado_features','estado_preprocesamiento']].to_csv(index=False).encode())
    save('cobertura_por_tipo.csv',coverage.to_csv().encode())
    buffer=io.BytesIO();joblib.dump(dict(pipeline=result['model'],threshold=result['summary']['umbral'],
        features=PREDICTORS,labels=LABEL_MAP),buffer);save('modelo.joblib',buffer.getvalue())
    save('checksums.json',mjson({p.name:msha(p.read_bytes()) for p in folder.iterdir() if p.is_file()}))
    return folder
