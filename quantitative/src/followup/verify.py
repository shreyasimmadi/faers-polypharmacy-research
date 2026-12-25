from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import Booster
from design import transform
from refit import metrics,out
d=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
m=sparse.load_npz('work/identities.npz')
vocab={key:i for i,key in enumerate(json.loads(Path('work/identities.json').read_text()))}
rows=[]
for name in ['clean','hospitalization','death','ingredient']:
    entry=pd.read_csv(out/'tables'/(name+'_metrics.csv')).query("partition=='test'").iloc[0]
    mask=(np.diff(m.indptr)>=5) if name=='ingredient' else ~np.load('work/deletion_list_flag.npy')
    test=np.flatnonzero(d.split.eq('test')&mask)
    spec=json.loads((Path('quantitative/models/followup')/(name+'.json')).read_text())
    matrix,_,_,_=transform(d.iloc[test],m[test][:,[vocab[n] for n in spec['identities']]],spec)
    b=Booster(model_file=str(Path('quantitative/models/followup')/(name+'.txt')))
    p=b.predict(matrix,num_threads=4)
    stats=metrics(d[entry.target].values[test],p,entry.threshold)
    for k in stats: assert np.isclose(stats[k],entry[k],atol=1e-8),(name,k)
    rows.append({'model':name,'verified_test_rows':len(p),'trees':b.num_trees(),'columns':b.num_feature()})
pd.DataFrame(rows).to_csv(out/'tables'/'saved_model_verification.csv',index=False)
