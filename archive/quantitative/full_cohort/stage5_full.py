import pandas as pd,numpy as np,time
from pathlib import Path
import statsmodels.api as sm
from scipy.stats import chi2_contingency,mannwhitneyu
OUT=Path('/mnt/data/FIRE_Full_Cohort');x=pd.read_csv(OUT/'faers_full_case_level_corrected.csv.gz');N=len(x)
print('full loaded',N,flush=True)
outcomes=['hospitalization_or_death','hospitalization','death'];rows=[]
known=x[(x.sex_female+x.sex_male)==1].copy();known['sex']=np.where(known.sex_female==1,'F','M')
for target in outcomes:
 tab=pd.crosstab(known.sex,known[target]);stat,p,dof,_=chi2_contingency(tab)
 rows.append(dict(outcome=target,predictor='sex',test='Pearson chi-square',statistic=stat,p_value=p,effect_size='Cramers V',effect_value=np.sqrt(stat/tab.values.sum()),n_used=len(known),positive_median=np.nan,negative_median=np.nan))
 for pred in ['medication_count','age_years']:
  sub=x[[pred,target]].dropna();pos=sub.loc[sub[target]==1,pred].to_numpy();neg=sub.loc[sub[target]==0,pred].to_numpy()
  u,p=mannwhitneyu(pos,neg,method='asymptotic');rb=2*u/(len(pos)*len(neg))-1
  rows.append(dict(outcome=target,predictor=pred,test='Mann-Whitney U',statistic=u,p_value=p,effect_size='rank biserial',effect_value=rb,n_used=len(sub),positive_median=np.median(pos),negative_median=np.median(neg)))
 print('univariate',target,flush=True)
pd.DataFrame(rows).to_csv(OUT/'stage5_full_univariate_tests.csv',index=False)
features=['age_years','age_missing','sex_female','sex_male','medication_count','suspect_drug_count']
X=x[features].copy();X['age_years']=X.age_years.fillna(X.age_years.median());X=sm.add_constant(X).astype('float64')
reg=[]
for target in outcomes:
 t=time.time();m=sm.GLM(x[target].astype(int),X,family=sm.families.Binomial()).fit(maxiter=40)
 for k in m.params.index:
  beta=float(m.params[k]);se=float(m.bse[k]);reg.append(dict(outcome=target,predictor=k,adjusted_or=np.exp(beta),ci95_lower=np.exp(beta-1.96*se),ci95_upper=np.exp(beta+1.96*se),coefficient=beta,standard_error=se,p_value=m.pvalues[k],n_used=N))
 print('regression',target,'sec',round(time.time()-t,1),flush=True)
pd.DataFrame(reg).to_csv(OUT/'stage5_full_adjusted_logistic.csv',index=False)
print(pd.DataFrame(reg).query("outcome=='hospitalization_or_death'")[['predictor','adjusted_or','ci95_lower','ci95_upper','p_value']].to_string(index=False),flush=True)
