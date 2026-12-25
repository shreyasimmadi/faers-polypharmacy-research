import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

def design(cases, raw, vocabulary, training, output):
    """Learn column frequencies, pair rankings, and age median on training cases only."""
    training_matrix = raw[training]
    freq = np.bincount(training_matrix.indices,minlength=raw.shape[1])
    common = np.argsort(-freq,kind='stable')[:4000]
    common = common[freq[common]>=50]
    common_train = training_matrix[:,common[:128]].astype('int32')
    co = (common_train.T @ common_train).toarray()
    a,b = np.triu_indices(len(co),1)
    top = np.argsort(-co[a,b],kind='stable')[:256]
    pairs = list(zip(a[top].tolist(),b[top].tolist()))
    median = float(cases.age_years.iloc[training].median())
    spec = dict(median_age=median,identities=[vocabulary[i] for i in common],
                pairs=pairs,compact_identity_count=40,compact_pair_count=8)
    output.write_text(json.dumps(spec))
    return transform(cases,raw[:,common],spec)

def transform(cases,selected,spec):
    """selected is a binary CSR in the identity order saved in the feature spec."""
    age = cases.age_years.fillna(spec['median_age']).to_numpy().clip(0,115)
    miss = cases.age_years.isna().to_numpy()
    count = np.log1p(cases.drug_count.to_numpy())
    year = cases.year.to_numpy()
    nums = [age/100,miss,(age/100)**2,count,count**2/10,(age<18)&~miss,(age>=65)&~miss,
            cases.sex_clean.eq('Female'),cases.sex_clean.eq('Male'),(year-2020)/6,age/100*count]
    names=['age_scaled','age_missing','age_squared','log_drug_count','log_count_squared','under_18','age_65_plus','female','male','year_scaled','age_x_log_count']
    base = np.array(nums,dtype=np.float32).T
    sub=selected[:,:128].tocsc()
    paircols=[sub[:,a].multiply(sub[:,b]) for a,b in spec['pairs']]
    pair_matrix=sparse.hstack(paircols,format='csr')
    wide=sparse.hstack([sparse.csr_matrix(base),selected,pair_matrix],format='csr',dtype=np.float32)
    idnames=['drug: '+s for s in spec['identities']]
    pairnames=['pair: '+idnames[a][6:]+' + '+idnames[b][6:] for a,b in spec['pairs']]
    nx,npair=spec['compact_identity_count'],spec['compact_pair_count']
    dense=np.column_stack([base,selected[:,:nx].toarray(),pair_matrix[:,:npair].toarray()]).astype('float32')
    return wide,dense,names+idnames+pairnames,names+idnames[:nx]+pairnames[:npair]
