from pathlib import Path
import json,joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse
from design import transform
from refit import metrics

predictions_path=Path('work/held_out_predictions.csv.gz')
if not predictions_path.is_file():
    raise FileNotFoundError("Run quantitative/src/evaluate.py before the follow-up audit.")
out=Path('work/followup_audit')
tabledir=out/'tables'
tabledir.mkdir(parents=True,exist_ok=True)
(out/'figures').mkdir(parents=True,exist_ok=True)
cases=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
raw=sparse.load_npz('work/identities.npz')
cases['deletion_listed']=np.load('work/deletion_list_flag.npy')
cases['ingredient_eligible']=np.diff(raw.indptr)>=5
cases['age_group']=pd.cut(cases.age_years,[-np.inf,18,45,65,np.inf],right=False,labels=['Under 18','18–44','45–64','65+']).astype('string').fillna('Unknown')
def summary(d):
    return dict(n=len(d),age_known=d.age_years.count(),age_missing=d.age_years.isna().sum(),age_missing_pct=100*d.age_years.isna().mean(),
      age_median=d.age_years.median(),age_q1=d.age_years.quantile(.25),age_q3=d.age_years.quantile(.75),
      drug_count_median=d.drug_count.median(),drug_count_q1=d.drug_count.quantile(.25),drug_count_q3=d.drug_count.quantile(.75),
      female=d.sex_clean.eq('Female').sum(),male=d.sex_clean.eq('Male').sum(),sex_unknown=d.sex_clean.eq('Unknown').sum(),
      hospitalization=d.ho.sum(),death=d.de.sum(),both=(d.ho & d.de).sum(),either=d.serious.sum(),positive_rate=d.serious.mean())
summ=[dict(group='Full cohort',**summary(cases))]
for col in ['split','year','serious']:
    for group,d in cases.groupby(col):summ.append(dict(group=f'{col}={group}',**summary(d)))
pd.DataFrame(summ).to_csv(tabledir/'descriptives.csv',index=False)
counts=[]
for name,mask in [('primary',np.ones(len(cases),bool)),('clean',~cases.deletion_listed),('ingredient',cases.ingredient_eligible)]:
    s=cases[mask].groupby(['year','split']).agg(n=('caseid','size'),positive=('serious','sum')).reset_index()
    s['cohort']=name;s['within_year_fraction']=s.n/s.groupby('year').n.transform('sum');counts.append(s)
pd.concat(counts).to_csv(tabledir/'yearly_partitions.csv',index=False)
test=cases.query("split=='test'").merge(
    pd.read_csv(predictions_path,usecols=['caseid','LightGBM']),
    on='caseid',how='outer',validate='one_to_one',indicator=True
)
if not test['_merge'].eq('both').all() or test.LightGBM.isna().any():
    raise ValueError("Predictions must match every test case exactly once.")
test=test.drop(columns='_merge')
cut=pd.read_csv('quantitative/results/primary/model_metrics.csv').query("experiment=='LightGBM' and setting=='F1' and partition=='validation'").threshold.item()
subs=[]
for var in ['age_group','sex_clean']:
    for value,d in test.groupby(var):
        r=metrics(d.serious,d.LightGBM,cut)
        n=r['positive'];p=r['recall'];z=1.959964
        ctr=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        subs.append(dict(variable=var,group=value,recall_ci95_low=ctr-half,recall_ci95_high=ctr+half,**r))
pd.DataFrame(subs).to_csv(tabledir/'subgroups.csv',index=False)
test['flag']=test.LightGBM>=cut
test.groupby(['ho','de']).flag.agg(n='size',flagged='sum',fraction_flagged='mean').to_csv(tabledir/'composite_components.csv')
spec=json.loads(Path('quantitative/configs/features.json').read_text())
ii=np.random.default_rng(42).choice(np.flatnonzero(cases.split.eq('validation')),size=1500,replace=False)
lookup={n:i for i,n in enumerate(json.loads(Path('work/identities.json').read_text()))}
x,_,names,_=transform(cases.iloc[ii],raw[ii][:,[lookup[n] for n in spec['identities']]],spec)
obj=joblib.load('quantitative/models/LightGBM.joblib');bst=obj['model'].booster_
arr=bst.predict(x.astype(np.float64),pred_contrib=True,num_iteration=obj['iterations'],num_threads=3)
if sparse.issparse(arr):arr=arr.toarray()
raw_scores=bst.predict(x,raw_score=True,num_iteration=obj['iterations'])
error=np.max(np.abs(arr.sum(axis=1)-raw_scores))
print('Maximum SHAP additivity error in log odds',error,flush=True)
pd.DataFrame([dict(validation_reports=len(ii),maximum_absolute_log_odds_residual=error,mean_absolute_log_odds_residual=np.mean(abs(arr.sum(axis=1)-raw_scores)))]).to_csv(tabledir/'shap_numerical_check.csv',index=False)
# Allow up to .002 log odds (at most .0005 probability) for this descriptive figure.
assert error<.002
importance=abs(arr[:,:-1]).mean(axis=0)
sort=np.argsort(-importance)
pd.DataFrame({'feature':np.array(names)[sort],'mean_absolute_SHAP_log_odds':importance[sort]}).to_csv(tabledir/'shap_importance.csv',index=False)
xval=x.toarray();rng=np.random.default_rng(42)
fig,ax=plt.subplots(figsize=(9,5.5))
for j,k in enumerate(sort[:12][::-1]):
    color=xval[:,k];color=(color-color.min())/max(color.max()-color.min(),1e-8)
    pts=ax.scatter(arr[:,k],j+rng.uniform(-.25,.25,len(ii)),c=color,cmap='coolwarm',vmin=0,vmax=1,s=5,alpha=.55)
ax.set_yticks(range(12),[names[i].replace('drug: ','') for i in sort[:12][::-1]],fontsize=8)
ax.axvline(0,c='#555555',lw=.8);ax.set_xlabel('Contribution to the model score (log odds)');ax.set_title('What influenced the original LightGBM scores?')
cb=fig.colorbar(pts,ax=ax);cb.set_label('Feature value, scaled within each row');cb.set_ticks([0,1],labels=['Low','High'])
fig.tight_layout();fig.savefig(out/'figures'/'shap_summary.png',dpi=160)
split=bst.feature_importance('split',iteration=obj['iterations']);gain=bst.feature_importance('gain',iteration=obj['iterations'])
pd.DataFrame({'feature':names,'tree_split_count':split,'total_split_gain':gain}).sort_values('tree_split_count',ascending=False).to_csv(tabledir/'feature_importance_labeled.csv',index=False)
rank=np.argsort(-split,kind='stable')[:10][::-1]
labels=[names[i].replace('age_x_log_count','Scaled age × log medication count').replace('age_scaled','Scaled age').replace('log_drug_count','Log medication count').replace('year_scaled','Reporting year').replace('drug: ','').replace('_',' ') for i in rank]
fig,ax=plt.subplots(figsize=(8.2,4.6))
ax.barh(labels,split[rank],color='#286781')
ax.set_xlabel('Number of LightGBM tree splits using each feature')
ax.set_title('Most frequently used features in the historical model')
fig.tight_layout();fig.savefig(out/'figures'/'tree_split_counts.png',dpi=170)
