from pathlib import Path
import re,zipfile
import numpy as np
import pandas as pd
ids=set()
audit=[]
for p in sorted(Path('upload').glob('*.zip'),key=lambda p:p.name.lower()):
    with zipfile.ZipFile(p) as z:
        files=[n for n in z.namelist() if 'delet' in n.lower() and n.lower().endswith('.txt') and '__macosx' not in n.lower()]
        for n in files:
            with z.open(n) as f:
                new={int(line.strip()) for line in f if line.strip().isdigit()}
            ids.update(new)
        audit.append(dict(archive=p.name,files=len(files)))
d=pd.read_csv('quantitative/data/full_cohort_case_level_with_splits.csv.gz',usecols=['caseid','year','split'])
d['listed']=d.caseid.isin(ids)
d.groupby(['year','split']).listed.agg(['size','sum']).to_csv('quantitative/results/primary/deletion_audit.csv')
np.save('work/deletion_list_flag.npy',d.listed.to_numpy())
print('Referenced in any deletion list',d.listed.sum(),'lists per archive',pd.DataFrame(audit).files.value_counts().to_dict())
