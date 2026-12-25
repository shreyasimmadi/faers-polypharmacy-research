"""Check retained report quarter against the last deletion-list appearance per case."""
import zipfile,re
from pathlib import Path
import pandas as pd
import numpy as np
d=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz',usecols=['caseid','primaryid','split'])
paths=sorted(Path('upload').glob('faers*.zip'),key=lambda p:p.name.lower())
assert len(paths)==26
last={}
for i,p in enumerate(paths):
    with zipfile.ZipFile(p) as z:
        member=[n for n in z.namelist() if 'delet' in n.lower() and n.lower().endswith('.txt') and '__macosx' not in n.lower()]
        assert len(member)==1
        with z.open(member[0]) as f:
            for line in f:
                if line.strip().isdigit():last[int(line.strip())]=i
subset=d[d.caseid.isin(last)].copy()
subset['last_list']=subset.caseid.map(last)
assert np.array_equal(d.caseid.isin(last),np.load('work/deletion_list_flag.npy'))
subset['report_q']=-1
for i,p in enumerate(paths):
    with zipfile.ZipFile(p) as z:
        n=next(n for n in z.namelist() if re.search('/demo[0-9]{2}q[1-4].txt$', '/'+n,re.I))
        ids=pd.read_csv(z.open(n),sep='$',usecols=['primaryid'],encoding='latin1',quoting=3)
        subset.loc[subset.primaryid.isin(ids.primaryid),'report_q']=i
assert (subset.report_q>=0).all()
subset['timing']=np.select([subset.report_q<subset.last_list,subset.report_q==subset.last_list],['report earlier than last listing','same quarter'],default='report later than last listing')
subset.groupby(['split','timing']).size().rename('n').to_csv('quantitative/results/followup/tables/deletion_timing.csv')
