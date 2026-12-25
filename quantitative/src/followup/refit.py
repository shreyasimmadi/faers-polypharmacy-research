"""Run from the project root after building work/identities.npz and the deletion flag."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,confusion_matrix,brier_score_loss
from design import design

out=Path('quantitative/results/followup')
def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(n=len(y),positive=int(y.sum()),prevalence=y.mean(),threshold=t,roc_auc=roc_auc_score(y,p),
                average_precision=average_precision_score(y,p),accuracy=(tn+tp)/len(y),precision=tp/(tp+fp),
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),tn=tn,fp=fp,fn=fn,tp=tp,brier=brier_score_loss(y,p))
def main(label):
    cases=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
    raw=sparse.load_npz('work/identities.npz')
    deleted=np.load('work/deletion_list_flag.npy')
    assert cases.caseid.is_unique and len(cases)==len(deleted)==raw.shape[0]
    ingredient=label=='ingredient'
    valid=np.diff(raw.indptr)>=5 if ingredient else ~deleted
    target={'hospitalization':'ho','death':'de'}.get(label,'serious')
    idx=[np.flatnonzero(valid & cases.split.eq(s).values) for s in ['train','validation','test']]
    tr,va,te=idx
    spec=Path('quantitative/models/followup')/(label+'.json')
    x,small,_,_=design(cases,raw,json.loads(Path('work/identities.json').read_text()),tr,spec)
    del small,raw
    y=cases[target].to_numpy()
    model=LGBMClassifier(n_estimators=1600,num_leaves=63,min_child_samples=60,learning_rate=.12,n_jobs=4,random_state=42,verbosity=-1,force_col_wise=True)
    model.fit(x[tr],y[tr])
    vp=model.predict_proba(x[va])[:,1]
    pr,re,thresholds=precision_recall_curve(y[va],vp)
    t=thresholds[np.argmax((2*pr*re/(pr+re+1e-30))[:-1])]
    scores=[]
    for s,i,p in [('validation',va,vp),('test',te,model.predict_proba(x[te])[:,1])]:
        scores.append(dict(experiment=label,target=target,partition=s,n_train=len(tr),**metrics(y[i],p,t)))
    pd.DataFrame(scores).to_csv(out/'tables'/(label+'_metrics.csv'),index=False)
    model.booster_.save_model(str(Path('quantitative/models/followup')/(label+'.txt')))
    print(label,scores[-1],flush=True)
if __name__=='__main__':main(sys.argv[1])
