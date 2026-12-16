"""Leave one calibration trajectory out. Compare single-block counterfactual rates."""
import json
from pathlib import Path
from collections import Counter
from statistics import mean
from value_policy import Policy,ACTIONS

records=json.loads(Path('value_cal.json').read_text())['records']
assert len(records)==72
counts=Counter()
correct=Counter()
gaps=[]
for seed in (1001,1002,1003):
    policy=Policy([r for r in records if r['seed']!=seed])
    for row in records:
        if row['seed']!=seed:
            continue
        a,scores=policy.choose(row['j'],row['last'])
        actual={k:v['gain']/v['seconds'] for k,v in row['arms'].items()}
        counts[max(actual,key=actual.get)]+=1
        for k in ACTIONS:
            correct[k]+=int(k==max(actual,key=actual.get))
        correct['policy']+=int(a==max(actual,key=actual.get))
        gaps.append(actual[a]-actual['dense'])
print(counts,correct,'mean observed rate difference',mean(gaps))
