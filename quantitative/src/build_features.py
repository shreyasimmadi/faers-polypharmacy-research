"""Run from the project root with archives in upload/ and original cohort in quantitative/data/."""
from pathlib import Path
import re, zipfile, json
import numpy as np
import pandas as pd
from scipy import sparse

root = Path('work')
root.mkdir(exist_ok=True)
cases = pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz')
assert cases.caseid.is_unique and cases.primaryid.is_unique
assert (cases.serious == (cases.ho | cases.de)).all()
index = pd.Index(cases.primaryid)
vocab = {}
blocks = []
name_blocks = []
name_vocab = {}
for archive in sorted(Path('upload').glob('*.zip'), key=lambda x:x.name.lower()):
    with zipfile.ZipFile(archive) as z:
        target = next(n for n in z.namelist() if re.search(r'/drug\d\dq\d\.txt$', '/'+n, re.I))
        groups = []
        for part in pd.read_csv(z.open(target),sep='$',encoding='latin1',usecols=['primaryid','drugname','prod_ai'],chunksize=250000,keep_default_na=False,quoting=3,dtype=str):
            loc = index.get_indexer(pd.to_numeric(part.primaryid,errors='coerce'))
            part = part.loc[loc>=0].copy()
            part['row'] = loc[loc>=0]
            names = part.drugname.str.strip().str.upper()
            active = part.prod_ai.str.strip().str.upper().str.replace(r'\s+', ' ', regex=True)
            part['identity'] = active.where(active.ne(''),names)
            part['name'] = names
            groups.append(part[['row','identity','name']].drop_duplicates())
        data = pd.concat(groups,ignore_index=True)
        for col, mapping, parts in [('identity',vocab,blocks),('name',name_vocab,name_blocks)]:
            records=data.loc[data[col].ne(''),['row',col]].drop_duplicates()
            for token in records[col].unique():
                if token not in mapping: mapping[token]=len(mapping)
            parts.append(np.stack([records.row.to_numpy('int32'), records[col].map(mapping).to_numpy('int32')]))
    print(archive.name,len(data),flush=True)
for mapping,parts,key in [(vocab,blocks,'identity'),(name_vocab,name_blocks,'name')]:
    rows,cols=np.concatenate(parts,axis=1)
    matrix=sparse.csr_matrix((np.ones(len(rows),np.uint8),(rows,cols)),shape=(len(cases),len(mapping)))
    matrix.data[:]=1
    if key=='identity':
        sparse.save_npz(root/'identities.npz',matrix)
        (root/'identities.json').write_text(json.dumps(list(mapping)))
    cases[key+'_count']=np.diff(matrix.indptr)
cases.groupby(['year','split']).agg(cases=('caseid','size'),fewer_than_five_identities=('identity_count',lambda x:(x<5).sum()),fewer_than_five_names=('name_count',lambda x:(x<5).sum()),no_medication_match=('identity_count',lambda x:(x==0).sum())).to_csv('quantitative/results/primary/cohort_audit.csv')
print(cases[['identity_count','name_count']].describe(),flush=True)
