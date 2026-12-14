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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterSampler
from time import perf_counter
import warnings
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
MODEL_NAMES=['RegresionLogistica','SVM','ArbolDecision','KNN','GaussianNB','MLP']
MODEL_CFG=dict(version='2.1.0',seed=42,test_fraction=.2,folds=5,
               search_iterations=24,n_jobs=2,min_per_class=30,mlp_max_iter=500,
               objetivo='0=sin_anillo;2,4,8,12,16=con_anillo',
               seleccion='AP media CV; desempate exacto por tiempo de inferencia',
               umbral='F1 OOF entrenamiento')
SEARCH_SPACES={
 'RegresionLogistica':{'model__C':[.001,.01,.1,1,10,100], 'model__class_weight':[None,'balanced'], 'model__solver':['lbfgs','liblinear']},
 'SVM':{'model__C':[.01,.1,1,10,100], 'model__gamma':['scale',.001,.01,.1], 'model__kernel':['rbf','sigmoid'], 'model__class_weight':[None,'balanced']},
 'ArbolDecision':{'model__max_depth':[3,5,8,12,None], 'model__min_samples_leaf':[1,3,8,16], 'model__criterion':['gini','entropy'], 'model__class_weight':[None,'balanced']},
 'KNN':{'model__n_neighbors':[3,5,9,15,25,35], 'model__weights':['uniform','distance'], 'model__p':[1,2]},
 'GaussianNB':{'model__var_smoothing':list(np.logspace(-12,-2,31))},
 'MLP':{'model__hidden_layer_sizes':[(32,),(64,),(64,32),(128,64)], 'model__activation':['relu','tanh'], 'model__alpha':[.0001,.001,.01,.1], 'model__learning_rate_init':[.0001,.001,.01]}}
MODEL_NOTES={
 'RegresionLogistica':'Coeficientes interpretables; frontera lineal; escalado necesario.',
 'SVM':'Frontera no lineal; interpretación limitada; coste depende de vectores de soporte.',
 'ArbolDecision':'Reglas inspeccionables; profundidad controla complejidad y sobreajuste.',
 'KNN':'Predicción por vecinos; sensible a escala y dimensión; conserva entrenamiento.',
 'GaussianNB':'Rápido; supone independencia condicional y distribuciones gaussianas.',
 'MLP':'Red neuronal individual; no lineal, poco interpretable y sensible a convergencia.'}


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


def model_features(name,cfg):
    return cfg.get('image_features',{}).get(name,PREDICTORS)


def experiment_features(cfg):
    return list(dict.fromkeys(PREDICTORS+[c for v in cfg.get('image_features',{}).values() for c in v]))


def make_model(name,cfg):
    estimators={
      'RegresionLogistica':lambda:LogisticRegression(max_iter=2000,class_weight='balanced',random_state=cfg['seed']),
      'SVM':lambda:SVC(probability=True,class_weight='balanced',random_state=cfg['seed']),
      'ArbolDecision':lambda:DecisionTreeClassifier(max_depth=8,min_samples_leaf=3,class_weight='balanced',random_state=cfg['seed']),
      'KNN':lambda:KNeighborsClassifier(n_neighbors=9,n_jobs=cfg['n_jobs']),
      'GaussianNB':lambda:GaussianNB(),
      'MLP':lambda:MLPClassifier(hidden_layer_sizes=(64,),max_iter=cfg['mlp_max_iter'],random_state=cfg['seed'])}
    if name in cfg.get('image_features',{}):
        # Cabeza lineal binaria sobre un extractor neuronal congelado: un modelo, no un ensamble.
        estimators[name]=lambda:LogisticRegression(max_iter=2000,class_weight='balanced',random_state=cfg['seed'])
    if name not in estimators:raise ValueError(name)
    return Pipeline([('columns',ColumnTransformer([('selected','passthrough',model_features(name,cfg))],remainder='drop')),('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
        ('scaler',StandardScaler()),('model',estimators[name]())])


def fit_balanced(model,X,y):
    # class_weight='balanced' se estima dentro del fit para los modelos que lo admiten.
    # KNN, NB y MLP conservan la distribución original, sin remuestreo artificial.
    model.fit(X,y)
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


def evaluate_candidate(name,params,X,y,cv,cfg):
    oof=np.full(len(y),np.nan);rows=[]
    for fold,(a,b) in enumerate(cv,1):
        model=make_model(name,cfg).set_params(**params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            start=perf_counter();fit_balanced(model,X.iloc[a],y[a]);fit_s=perf_counter()-start
            start=perf_counter();prob=model.predict_proba(X.iloc[b])[:,1];predict_s=perf_counter()-start
        oof[b]=prob
        row=metrics(y[b],prob,.5);row.pop('confusion_matrix')
        rows.append(dict(row,fold=fold,fit_seconds=fit_s,predict_seconds=predict_s,
                         warnings=' | '.join(sorted(set(str(w.message) for w in caught)))))
    if not np.isfinite(oof).all():raise ValueError('OOF incompleto')
    table=pd.DataFrame(rows)
    summary={k:float(table[k].mean()) for k in ['average_precision','roc_auc','balanced_accuracy','precision','recall','f1','fit_seconds','predict_seconds']}
    summary['ap_std']=float(table.average_precision.std(ddof=1))
    summary['warnings_count']=int(table.warnings.ne('').sum())
    return summary,oof,table


def train_baselines(df,cfg):
    train_idx,test_idx=split_dataset(df,cfg)
    train=df.iloc[train_idx].copy();test=df.iloc[test_idx].copy()
    X=train[experiment_features(cfg)];y=train.target_binario.to_numpy()
    folds=min(cfg['folds'],int(pd.Series(y).value_counts().min()))
    if folds<3:raise ValueError('Se necesitan al menos 3 folds')
    cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=cfg['seed']).split(X,y))
    base=[];details=[];cache={};probs={}
    for name in MODEL_NAMES+list(cfg.get('image_features',{})):
        stats,oof,table=evaluate_candidate(name,{},X,y,cv,cfg)
        base.append(dict(modelo=name,**stats));cache[name]=(stats,oof,{})
        probs[name]=oof;details.append(table.assign(modelo=name,etapa='inicial',candidato=0))
        print('Inicial:',name,'AP=',round(stats['average_precision'],4),flush=True)
    comparison=pd.DataFrame(base).sort_values(['average_precision','predict_seconds','modelo'],ascending=[False,True,True]).reset_index(drop=True)
    top2=comparison.modelo.head(2).tolist();search=[];finalists=[]
    for name in top2:
        # Incluir configuración inicial: el ajuste no obliga a empeorar ni a inventar mejora.
        best_stats,best_oof,best_params=cache[name]
        search.append(dict(modelo=name,candidato=0,parametros='{}',**best_stats))
        candidates=list(ParameterSampler((SEARCH_SPACES['RegresionLogistica'] if name in cfg.get('image_features',{}) else SEARCH_SPACES[name]),n_iter=cfg['search_iterations'],random_state=cfg['seed']))
        for number,params in enumerate(candidates,1):
            stats,oof,table=evaluate_candidate(name,params,X,y,cv,cfg)
            search.append(dict(modelo=name,candidato=number,parametros=json.dumps(params),**stats))
            details.append(table.assign(modelo=name,etapa='ajuste',candidato=number))
            if stats['average_precision']>best_stats['average_precision']:
                best_stats,best_oof,best_params=stats,oof,params
            print('Ajuste:',name,number,'/',len(candidates),'AP=',round(stats['average_precision'],4),flush=True)
        cache[name]=(best_stats,best_oof,best_params)
        initial=float(comparison.set_index('modelo').loc[name,'average_precision'])
        finalists.append(dict(modelo=name,ap_inicial=initial,mejora_ap=best_stats['average_precision']-initial,
            parametros=json.dumps(best_params),consideraciones=MODEL_NOTES.get(name,'Extractor neuronal congelado; se ajusta sólo la cabeza. Interpretabilidad limitada y coste adicional de extracción.'),**best_stats))
    tuned=pd.DataFrame(finalists).sort_values(['average_precision','predict_seconds','modelo'],ascending=[False,True,True]).reset_index(drop=True)
    winner=tuned.iloc[0].modelo;stats,oof,params=cache[winner]
    threshold,oof_f1=select_threshold(y,oof)
    start=perf_counter();selected=fit_balanced(make_model(winner,cfg).set_params(**params),X,y)
    final_fit_s=perf_counter()-start
    # El test nunca participa en ranking, búsqueda ni umbral.
    start=perf_counter();test_prob=selected.predict_proba(test[experiment_features(cfg)])[:,1];test_predict_s=perf_counter()-start
    test_metrics=metrics(test.target_binario.to_numpy(),test_prob,threshold)
    predictions=test[['objeto_id','etiqueta_original','anillos_codigo','tipo_anillo','target_binario']].copy()
    predictions['score_con_anillo']=test_prob;predictions['prediccion_binaria']=(test_prob>=threshold).astype(int)
    subtype=[]
    for code,name in LABEL_MAP.items():
        sub=predictions[predictions.anillos_codigo==code]
        subtype.append(dict(codigo=code,tipo=name,n_test=len(sub),fraccion_clasificada_con_anillo=float(sub.prediccion_binaria.mean()) if len(sub) else None))
    winner_features=model_features(winner,cfg)
    importance=permutation_importance(selected,X[winner_features],y,scoring='average_precision',n_repeats=3,random_state=cfg['seed'],n_jobs=1)
    importance_table=pd.DataFrame(dict(feature=winner_features,importance_train=importance.importances_mean,std_train=importance.importances_std)).sort_values('importance_train',ascending=False)
    split=df[['objeto_id','etiqueta_original','tipo_anillo']].copy();split['split']='train';split.loc[test.index,'split']='test'
    oof_table=train[['objeto_id','target_binario']].copy()
    for name,p in probs.items():oof_table[name+'_inicial_oof']=p
    oof_table['final_ajustado_oof']=oof
    runner=tuned.iloc[1]
    justification=(f"Se elige {winner} por AP media CV={stats['average_precision']:.4f}, frente a "
        f"{runner.modelo}={runner.average_precision:.4f}. F1 CV a umbral 0.5={stats['f1']:.4f}; "
        f"sensibilidad={stats['recall']:.4f}; ajuste medio/fold={stats['fit_seconds']:.3f}s; "
        f"inferencia media/fold={stats['predict_seconds']:.3f}s. {MODEL_NOTES.get(winner,'Extractor neuronal congelado; clasificación por cabeza lineal. Interpretabilidad limitada; extracción de imágenes tiene coste adicional.')} "
        'Se prioriza el ranking de candidatos con anillo; se acepta esta limitación de interpretación/coste. '
        'Las diferencias de CV son descriptivas, no prueba de significación. Revisar alertas de convergencia antes de entregar.')
    summary=dict(modelo_elegido=winner,top2=top2,parametros_finales=params,justificacion=justification,
        cv_average_precision=comparison.set_index('modelo').average_precision.to_dict(),umbral=threshold,
        f1_oof_para_umbral=oof_f1,metricas_test=test_metrics,por_tipo=subtype,n_train=len(train),n_test=len(test),folds=folds,
        final_fit_seconds=final_fit_s,test_predict_seconds=test_predict_s,
        test_previamente_inspeccionado=cfg.get('test_previamente_inspeccionado',False),
        vision=cfg.get('vision_provenance'),
        nota='CV reutilizada para selección y ajuste: optimista. Test sólo es independiente si no fue inspeccionado en iteraciones anteriores; scores no necesariamente calibrados.',
        sesgos='Split por objeto, no espacial; exclusiones QC y desbalance por subtipo limitan conclusiones.')
    return dict(model=selected,summary=summary,cv=pd.concat(details,ignore_index=True),comparativa=comparison,
        busqueda=pd.DataFrame(search),ajustados=tuned,split=split,test_predictions=predictions,oof=oof_table,importance=importance_table)


def save_training(result,excluded,coverage,input_summary,cfg,output_root):
    folder=Path(output_root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        with (folder/name).open('xb') as f:f.write(data)
    provenance=dict(config=cfg,entrada=input_summary,labels=LABEL_MAP,predictors=model_features(result['summary']['modelo_elegido'],cfg),
        versiones={p:version(p) for p in ['numpy','pandas','scikit-learn','joblib']},
        python=platform.python_version(),fecha_utc=datetime.now(timezone.utc).isoformat())
    save('provenance.json',mjson(provenance));save('metricas.json',mjson(result['summary']))
    for key in ['cv','comparativa','busqueda','ajustados','split','test_predictions','oof','importance']:
        save(key+'.csv',result[key].to_csv(index=False).encode())
    save('excluidos.csv',excluded[['objeto_id','etiqueta_original','estado_features','estado_preprocesamiento']].to_csv(index=False).encode())
    save('cobertura_por_tipo.csv',coverage.to_csv().encode())
    buffer=io.BytesIO();joblib.dump(dict(pipeline=result['model'],threshold=result['summary']['umbral'],
        features=model_features(result['summary']['modelo_elegido'],cfg),labels=LABEL_MAP,model_name=result['summary']['modelo_elegido'],vision=cfg.get('vision_provenance')),buffer);save('modelo.joblib',buffer.getvalue())
    save('checksums.json',mjson({p.name:msha(p.read_bytes()) for p in folder.iterdir() if p.is_file()}))
    return folder
