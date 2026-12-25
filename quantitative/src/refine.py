"""Extend the LightGBM iteration search using validation average precision."""
from pathlib import Path
import joblib,json
import pandas as pd
import numpy as np
from scipy import sparse
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from design import transform

out=Path('quantitative/results/primary')
w=Path('work')
def refine(tag=''):
    key=tag+'LightGBM'
    d=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
    tr=np.flatnonzero(d.split.eq('train'))
    if tag:tr=tr[d.year.values[tr]<=2024]
    va=np.load(w/(tag+'val_indices.npy'))
    te=np.load(w/(tag+'test_indices.npy'))
    raw=sparse.load_npz(w/'identities.npz')
    idx={n:i for i,n in enumerate(json.loads((w/'identities.json').read_text()))}
    spec=json.loads((Path('quantitative/configs')/(tag+'features.json')).read_text())
    x,small,labels,_=transform(d,raw[:,[idx[n] for n in spec['identities']]],spec)
    del small,raw
    obj=joblib.load(Path('quantitative/models')/(key+'.joblib'))
    old=obj['model']
    if old.n_estimators_>360: return
    config=old.get_params()
    config['n_estimators']=1240
    extended=LGBMClassifier(**config)
    extended.fit(x[tr],d.serious.values[tr],init_model=old.booster_)
    records=pd.read_csv(out/(key+'_tuning.csv')).to_dict('records')
    best=max(r['val_ap'] for r in records)
    bestlimit=obj['iterations']
    for limit in [600,1000,1600]:
        p=extended.predict_proba(x[va],num_iteration=limit)[:,1]
        ap=average_precision_score(d.serious.values[va],p)
        records.append(dict(experiment=key,parameters='leaves=63',iterations=limit,val_ap=ap))
        if ap>best:
            best,bestlimit=ap,limit
        print(key,limit,ap,flush=True)
    obj.update(model=extended,iterations=bestlimit)
    joblib.dump(obj,Path('quantitative/models')/(key+'.joblib'),compress=2)
    for suffix,ids in [('val',va),('test',te)]:
        np.save(w/(key+'_'+suffix+'.npy'),extended.predict_proba(x[ids],num_iteration=bestlimit)[:,1].astype('float32'))
    pd.DataFrame(records).to_csv(out/(key+'_tuning.csv'),index=False)
    gain=extended.booster_.feature_importance(importance_type='gain',iteration=bestlimit)
    pd.DataFrame({'feature':labels,'importance':gain,'magnitude':gain}).sort_values('magnitude',ascending=False).to_csv(out/(key+'_importance.csv'),index=False)
if __name__=='__main__':
    import sys
    refine(sys.argv[1] if len(sys.argv)>1 else '')
