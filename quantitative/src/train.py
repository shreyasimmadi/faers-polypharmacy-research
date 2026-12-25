"""Fit on the historical case ledger. Run after build_features.py, from the same root."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='4' if key=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import json, gc, sys, time, joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from design import design

out=Path('quantitative/results/primary')
work=Path('work')
def score(model,X,limit):
    if isinstance(model,LGBMClassifier): return model.predict_proba(X,num_iteration=limit)[:,1]
    if isinstance(model,XGBClassifier): return model.predict_proba(X,iteration_range=(0,limit))[:,1]
    if isinstance(model,CatBoostClassifier): return model.predict_proba(X,ntree_end=limit,thread_count=4)[:,1]
    return model.predict_proba(X)[:,1]

def run(chrono=False):
    cases=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
    ledger=pd.read_csv('quantitative/data/yearly_split_assignments.csv.gz')
    assert cases.set_index('caseid')[['year','serious','split']].sort_index().equals(ledger.set_index('caseid')[['year','serious','split']].sort_index())
    tr,va,te=[np.flatnonzero(cases.split.eq(s)) for s in ['train','validation','test']]
    if chrono:
        tr=tr[cases.year.values[tr]<=2024]
        va=va[cases.year.values[va]==2025]
        te=te[cases.year.values[te]==2026]
    tag='future_' if chrono else ''
    raw=sparse.load_npz(work/'identities.npz')
    x,dense,names,smallnames=design(cases,raw,json.loads((work/'identities.json').read_text()),tr,Path('quantitative/configs')/(tag+'features.json'))
    del raw,ledger
    np.save(work/(tag+'test_indices.npy'),te)
    np.save(work/(tag+'val_indices.npy'),va)
    dense_native=dense.copy()
    missing=dense[:,1].astype(bool)
    for column in [0,2,10]: dense_native[missing,column]=np.nan
    y=cases.serious.to_numpy('uint8')
    del cases
    # Each model uses all assigned training cases. Random Forest uses ordinary per-tree bootstraps.
    candidates={
      'Logistic':[(LogisticRegression(C=c,max_iter=160,solver='liblinear',random_state=42,class_weight=w),None,desc) for c,w,desc in [(0.2,None,'C=.2'),(1.,'balanced','C=1 balanced'),(.2,None,'C=.2 oversample'),(.2,None,'C=.2 undersample')]],
      'RandomForest':[(RandomForestClassifier(n_estimators=40,max_depth=dep,min_samples_leaf=30,n_jobs=4,random_state=42),None,f'depth={dep}') for dep in [12,18]],
      'HistBoost':[(HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=31,min_samples_leaf=75,learning_rate=.12,early_stopping=False,random_state=42),None,f'iterations={iters}') for iters in [65,135]],
      'LightGBM':[(LGBMClassifier(n_estimators=360,num_leaves=63,min_child_samples=60,learning_rate=.12,n_jobs=4,random_state=42,verbosity=-1,force_col_wise=True),[120,240,360],'leaves=63')],
      'XGBoost':[(XGBClassifier(n_estimators=210,max_depth=7,learning_rate=.14,max_bin=64,tree_method='hist',n_jobs=4,random_state=42),[80,150,210],'depth=7')],
      'CatBoost':[(CatBoostClassifier(iterations=220,depth=7,learning_rate=.15,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False),[80,150,220],'depth=7')]}
    if chrono: candidates={'LightGBM':candidates['LightGBM']}
    if os.environ.get('FAERS_MODELS'):
        chosen=os.environ['FAERS_MODELS'].split(',')
        candidates={name:candidates[name] for name in chosen}
    records=[]
    for name,configs in candidates.items():
        key=tag+name
        if (work/(key+'_done')).exists(): continue
        print('Fitting',key,flush=True)
        compact=name in ['RandomForest','HistBoost']
        design_matrix=dense_native if name=='HistBoost' else dense if compact else x
        Xtrain,Xval=design_matrix[tr],design_matrix[va]
        best=-1
        for model,limits,desc in configs:
            if desc.endswith(('oversample','undersample')):
                rng=np.random.default_rng(42)
                weights=np.ones(len(tr))
                if desc.endswith('oversample'):
                    minority=np.flatnonzero(y[tr]==1)
                    extra=rng.choice(minority,size=int(.15*len(minority)),replace=True)
                    np.add.at(weights,extra,1)
                else:
                    majority=np.flatnonzero(y[tr]==0)
                    weights[rng.choice(majority,size=int(.15*len(majority)),replace=False)]=0
                model.fit(Xtrain,y[tr],sample_weight=weights)
            else:
                model.fit(Xtrain,y[tr])
            for limit in limits or [None]:
                pred=score(model,Xval,limit)
                ap=average_precision_score(y[va],pred)
                records.append(dict(experiment=key,parameters=desc,iterations=limit,val_ap=ap))
                if ap>best:
                    best=ap
                    joblib.dump(dict(model=model,iterations=limit,compact=compact),Path('quantitative/models')/(key+'.joblib'),compress=2)
                    np.save(work/(key+'_val.npy'),pred.astype('float32'))
                print(key,desc,limit,ap,flush=True)
        pd.DataFrame([r for r in records if r['experiment']==key]).to_csv(out/(key+'_tuning.csv'),index=False)
        del Xtrain,Xval,model
        gc.collect()
        (work/(key+'_done')).touch()
    # Produce test probabilities only after tuning. Labels are used by the separate evaluation script.
    for name in candidates:
        key=tag+name
        obj=joblib.load(Path('quantitative/models')/(key+'.joblib'))
        prob=score(obj['model'],(dense_native if name=='HistBoost' else dense if obj['compact'] else x)[te],obj['iterations'])
        np.save(work/(key+'_test.npy'),prob.astype('float32'))
        m=obj['model']
        if hasattr(m,'coef_'): importance=m.coef_[0]
        elif hasattr(m,'feature_importances_'): importance=m.feature_importances_
        else:
            from sklearn.inspection import permutation_importance
            sub=np.random.default_rng(42).choice(va,3000,replace=False)
            importance=permutation_importance(m,dense_native[sub],y[sub],scoring='average_precision',n_repeats=2,random_state=42).importances_mean
        pd.DataFrame({'feature':smallnames if obj['compact'] else names,'importance':importance}).assign(magnitude=lambda f:f.importance.abs()).sort_values('magnitude',ascending=False).to_csv(out/(key+'_importance.csv'),index=False)
if __name__=='__main__':
    run()
    if not os.environ.get('FAERS_MODELS'): run(True)
