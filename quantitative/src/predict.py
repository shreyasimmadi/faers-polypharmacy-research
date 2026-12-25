"""Score retrospective FAERS-style reports in JSONL format with a saved model."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import joblib
from design import transform
from train import score

def predict(frame,model_dir,model_name,setting):
    spec=json.loads((model_dir.parents[1]/'configs'/'features.json').read_text())
    vocab={token:i for i,token in enumerate(spec['identities'])}
    rows,cols=[],[]
    counts=[]
    for i,drugs in enumerate(frame.medications):
        names=set()
        identities=set()
        for drug in drugs:
            name=(drug.get('drugname') or '').strip().upper()
            ingredient=' '.join((drug.get('prod_ai') or '').upper().split())
            if name: names.add(name)
            identities.add(ingredient or name)
        if len(names)<5: raise ValueError(f'Row {i+1} has fewer than five distinct reported medication names')
        counts.append(len(names))
        for identity in identities:
            if identity in vocab:
                rows.append(i)
                cols.append(vocab[identity])
    frame=frame.copy()
    frame['drug_count']=counts
    chosen=sparse.csr_matrix((np.ones(len(rows),dtype='uint8'),(rows,cols)),shape=(len(frame),len(vocab)))
    wide,dense,_,_=transform(frame,chosen,spec)
    models=['Logistic','LightGBM','XGBoost','CatBoost'] if model_name=='Ensemble' else [model_name]
    predictions=[]
    for n in models:
        obj=joblib.load(model_dir.parents[1]/'models'/(n+'.joblib'))
        x=dense.copy() if obj['compact'] else wide
        if n=='HistBoost':
            for col in [0,2,10]: x[dense[:,1].astype(bool),col]=np.nan
        predictions.append(score(obj['model'],x,obj['iterations']))
    prob=np.mean(predictions,axis=0)
    scores=pd.read_csv(model_dir/'model_metrics.csv')
    threshold=scores.loc[scores.experiment.eq(model_name)&scores.setting.eq(setting)&scores.partition.eq('validation'),'threshold'].item()
    return pd.DataFrame({'caseid':frame.caseid,'probability':prob,'threshold':threshold,'predicted_recorded_HO_or_DE':prob>=threshold})
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jsonl')
    parser.add_argument('--model',default='LightGBM')
    parser.add_argument('--setting',default='F1')
    args=parser.parse_args()
    print(predict(pd.read_json(args.jsonl,lines=True),Path(__file__).resolve().parents[1]/'results'/'primary',args.model,args.setting).to_csv(index=False),end='')
