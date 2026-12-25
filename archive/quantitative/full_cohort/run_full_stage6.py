import os,time,json
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import pandas as pd,numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,accuracy_score,confusion_matrix,fbeta_score,roc_curve,precision_recall_curve
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('/mnt/data/FIRE_Full_Cohort');start=time.time()
d=pd.read_csv(p/'faers_full_case_level_corrected.csv.gz')
features=['age_years','age_missing','sex_female','sex_male','medication_count','suspect_drug_count'];ycol='hospitalization_or_death'
d['age_years']=d.age_years.fillna(d.age_years[d.report_year<=2023].median())
sets=[d.report_year<=2023,d.report_year==2024,d.report_year>=2025]
arr=[(d.loc[z,features].to_numpy(dtype='float32'),d.loc[z,ycol].to_numpy(dtype='int8')) for z in sets]
(Xtr,ytr),(Xval,yval),(Xtest,ytest)=arr
print('SPLITS',[(len(y),round(y.mean(),4)) for _,y in arr],flush=True)
models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42)),'Random forest':RandomForestClassifier(n_estimators=80,max_depth=12,min_samples_leaf=35,n_jobs=4,random_state=42),'Gradient boosting':HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=25,learning_rate=.08,l2_regularization=1,random_state=42)}
rows=[];yearrows=[];imps=[];curves={};preds=pd.DataFrame({'case_id':d.loc[sets[2],'case_id'].values,'year':d.loc[sets[2],'report_year'].values,'actual':ytest})
for name,model in models.items():
 t=time.time();model.fit(Xtr,ytr);print('TRAINED',name,round(time.time()-t,1),flush=True)
 pv=model.predict_proba(Xval)[:,1];pt=model.predict_proba(Xtest)[:,1]
 eligible=[(fbeta_score(yval,pv>=th,beta=2),float(th)) for th in np.arange(.1,.901,.025) if precision_score(yval,pv>=th,zero_division=0)>=.5]
 tuned=max(eligible)[1] if eligible else .5
 for label,th in [('default',.5),('validation_tuned',tuned)]:
  yh=pt>=th;tn,fp,fn,tp=confusion_matrix(ytest,yh).ravel()
  rows.append(dict(model=name,threshold_type=label,threshold=th,train_n=len(ytr),validation_n=len(yval),test_n=len(ytest),accuracy=accuracy_score(ytest,yh),precision=precision_score(ytest,yh),recall=recall_score(ytest,yh),f1=f1_score(ytest,yh),roc_auc=roc_auc_score(ytest,pt),pr_auc_average_precision=average_precision_score(ytest,pt),TN=tn,FP=fp,FN=fn,TP=tp))
 for year in sorted(preds.year.unique()):
  q=preds.year==year;yearrows.append(dict(model=name,year=year,n=int(q.sum()),roc_auc=roc_auc_score(ytest[q],pt[q]),pr_auc=average_precision_score(ytest[q],pt[q])))
 if hasattr(model,'feature_importances_'):imps.extend(dict(model=name,feature=f,importance=float(v)) for f,v in zip(features,model.feature_importances_))
 preds[name.replace(' ','_')+'_prob']=pt
 curves[name]=(roc_curve(ytest,pt),precision_recall_curve(ytest,pt))
 print('RESULT',name,[(r['threshold_type'],round(r['roc_auc'],4),round(r['recall'],4),round(r['precision'],4),r['threshold']) for r in rows if r['model']==name],flush=True)
pd.DataFrame(rows).to_csv(p/'stage6_full_model_metrics.csv',index=False);pd.DataFrame(yearrows).to_csv(p/'stage6_full_performance_by_year.csv',index=False);pd.DataFrame(imps).to_csv(p/'stage6_full_rf_feature_importance.csv',index=False);preds.to_csv(p/'stage6_full_test_predictions.csv.gz',index=False,compression='gzip')
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
for name,(roc,pr) in curves.items():
 fpr,tpr,_=roc;precision,recall,_=pr;ax[0].plot(fpr,tpr,label=name);ax[1].plot(recall,precision,label=name)
ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Temporal test: ROC');ax[1].set(xlabel='Recall',ylabel='Precision',title='Temporal test: precision-recall')
for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
fig.tight_layout();fig.savefig(p/'stage6_full_roc_pr_curves.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(11,3.5))
for a,r in zip(axs,[r for r in rows if r['threshold_type']=='default']):
 c=np.array([[r['TN'],r['FP']],[r['FN'],r['TP']]]);a.imshow(c,cmap='Blues');a.set_title(r['model'],fontsize=9);a.set_xticks([0,1],['No','Yes']);a.set_yticks([0,1],['No','Yes']);a.set_xlabel('Predicted');a.set_ylabel('Actual')
 for i in range(2):
  for j in range(2):a.text(j,i,f'{c[i,j]:,}',ha='center',va='center',color='white' if c[i,j]>c.max()/2 else 'black',fontsize=8)
fig.tight_layout();fig.savefig(p/'stage6_full_confusion_matrices.png',dpi=160);plt.close(fig)
(p/'stage6_full_run_metadata.json').write_text(json.dumps({'cohort_n':len(d),'train_n':len(ytr),'validation_n':len(yval),'test_n':len(ytest),'splits':'train 2020-2023, validation 2024, test 2025-2026 Q2','features':features,'target':ycol,'runtime_seconds':round(time.time()-start,1)},indent=2))
print('DONE',round(time.time()-start,1),flush=True)
