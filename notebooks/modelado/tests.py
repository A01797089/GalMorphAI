import unittest,tempfile
from unittest.mock import patch


def synthetic_table(n=120):
    rng=np.random.default_rng(42);y=np.arange(n)%2
    values=rng.normal(size=(n,len(PREDICTORS)));values[:,0]+=y*2
    df=pd.DataFrame(values,columns=PREDICTORS)
    df['objeto_id']=[f'obj-{i:04}' for i in range(n)];df['indice_fila']=np.arange(n)
    df['etiqueta_original']=np.where(y,'4.0','0.0');df['estado_features']='extraido'
    df['estado_preprocesamiento']='aprobado'
    return df


def make_report(df):
    results={}
    for row in df.to_dict('records'):
        results[row['objeto_id']]=dict(estado=row['estado_features'],features={
            k:None if pd.isna(row[k]) else float(row[k]) for k in PREDICTORS})
    return mjson(dict(resumen={'filas':len(df),'estados':df.estado_features.value_counts().to_dict()},resultados=results))

class TestModeling(unittest.TestCase):
    def setUp(self):self.df=synthetic_table();self.cfg=dict(MODEL_CFG,search_iterations=2,mlp_max_iter=30,folds=3,n_jobs=1)
    def load(self,df):return load_dataset(df.to_csv(index=False).encode(),make_report(df),expected_rows=len(df))
    def test_label_mapping(self):
        self.assertEqual([int(label_code(x)!=0) for x in ['0.0','2','4.0','8','12','16.0']],[0,1,1,1,1,1])
        with self.assertRaises(ValueError):label_code('3')
        with self.assertRaises(ValueError):label_code('0.01')
    def test_no_label_predictor(self):
        eligible,_,_,_=self.load(self.df)
        self.assertEqual(len(PREDICTORS),84)
        self.assertFalse(set(PREDICTORS)&{'target_binario','etiqueta_original','anillos_codigo','objeto_id'})
        self.assertEqual(eligible.etiqueta_original.unique().tolist(),['0.0','4.0'])
    def test_pending_blocks(self):
        self.df.loc[0,'estado_features']='pendiente_features'
        with self.assertRaisesRegex(ValueError,'LIMITE=0'):self.load(self.df)
    def test_qc_excluded(self):
        self.df.loc[0,'estado_features']='revisar_features'
        eligible,excluded,_,_=self.load(self.df)
        self.assertEqual(len(excluded),1);self.assertEqual(len(eligible),119)
    def test_split_no_shared_objects(self):
        eligible,_,_,_=self.load(self.df);a,b=split_dataset(eligible,self.cfg)
        self.assertFalse(set(eligible.iloc[a].objeto_id)&set(eligible.iloc[b].objeto_id))
        c,d=split_dataset(eligible,self.cfg);np.testing.assert_array_equal(a,c)
    def test_duplicates_grouped(self):
        row=self.df.iloc[[0]].copy();row['indice_fila']=120
        eligible,_,_,summary=self.load(pd.concat([self.df,row],ignore_index=True))
        self.assertEqual(len(eligible),120);self.assertEqual(summary['duplicados_colapsados'],1)
    def test_conflicting_labels(self):
        self.df.loc[1,'objeto_id']=self.df.loc[0,'objeto_id']
        with self.assertRaises(ValueError):self.load(self.df)
    def test_csv_json_mismatch(self):
        data=make_report(self.df);self.df.loc[0,PREDICTORS[0]]+=1
        with self.assertRaises(ValueError):load_dataset(self.df.to_csv(index=False).encode(),data,120)
    def test_imputation_train_only(self):
        X=pd.DataFrame({k:[1.,2.,np.nan,3.] for k in PREDICTORS});y=np.array([0,1,0,1])
        model=fit_balanced(make_model('ArbolDecision',self.cfg),X,y)
        self.assertEqual(model['imputer'].statistics_[0],2.)
        model.predict_proba(pd.DataFrame({k:[9999.] for k in PREDICTORS}))
        self.assertEqual(model['imputer'].statistics_[0],2.)
    def test_six_individual_algorithms(self):
        models=[make_model(n,self.cfg)['model'] for n in MODEL_NAMES]
        self.assertEqual(len({type(m) for m in models}),6)
        self.assertFalse(any(type(m).__module__.startswith('sklearn.ensemble') for m in models))
    def test_search_spaces(self):
        for name in MODEL_NAMES:
            candidates=list(ParameterSampler(SEARCH_SPACES[name],n_iter=24,random_state=42))
            self.assertEqual(len(candidates),24)
            for params in candidates:make_model(name,self.cfg).set_params(**params)
    def test_threshold_uses_scores(self):
        t,f=select_threshold(np.array([0,0,1,1]),np.array([.1,.2,.7,.8]))
        self.assertEqual(f,1.);self.assertAlmostEqual(t,.5)
    def test_end_to_end_synthetic(self):
        eligible,excluded,coverage,summary=self.load(self.df)
        expected_train,expected_test=split_dataset(eligible,self.cfg)
        original=evaluate_candidate
        seen=[]
        def guarded(name,params,X,y,cv,cfg):
            self.assertEqual(set(X.index),set(eligible.iloc[expected_train].index))
            self.assertFalse(set(X.index)&set(eligible.iloc[expected_test].index))
            seen.append(name)
            return original(name,params,X,y,cv,cfg)
        with patch.dict(train_baselines.__globals__,evaluate_candidate=guarded):
            result=train_baselines(eligible,self.cfg)
        self.assertEqual(len(seen),10)
        self.assertEqual(result['summary']['n_test'],24)
        self.assertEqual(len(result['oof']),96)
        self.assertEqual(len(result['comparativa']),6)
        self.assertEqual(len(result['ajustados']),2)
        self.assertEqual(len(result['busqueda']),6)
        self.assertTrue(result['ajustados'].mejora_ap.ge(0).all())
        self.assertEqual(len(result['cv']),30)
        self.assertIn(result['summary']['modelo_elegido'],result['summary']['top2'])
        self.assertTrue(result['comparativa'].average_precision.is_monotonic_decreasing)
        with tempfile.TemporaryDirectory() as tmp:
            folder=save_training(result,excluded,coverage,summary,self.cfg,tmp)
            hashes=json.loads((folder/'checksums.json').read_bytes())
            self.assertTrue(all(msha((folder/name).read_bytes())==digest for name,digest in hashes.items()))
            bundle=joblib.load(folder/'modelo.joblib')
            self.assertEqual(bundle['features'],PREDICTORS)


def modeling_tests():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestModeling))
    if not result.wasSuccessful():raise AssertionError('Fallaron pruebas de modelado')
    return result
