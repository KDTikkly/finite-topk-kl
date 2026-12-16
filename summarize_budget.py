"""Descriptive only. No inference treating the text blocks as independent."""
import json, statistics as st
from pathlib import Path
from collections import Counter
from math import log2

for name,keys in [("budget",["at_time","at_tokens"]),("confirm",["wall","compute"])]:
    data=json.loads(Path(name+"_results.json").read_text())
    print(name,len(data['runs']),data.get('limit'))
    for m in (4,8,16,32,"adaptive","direction"):
        trials=[x for x in data['runs'] if x['mode']==m]
        if not trials: continue
        print(m,end=' ')
        for key in keys:
            print(key,*[round(st.mean(t[key][k] for t in trials),5)
                         for k in ("bpt","tokens", "time" if name=="confirm" else "seconds")],end=' ')
        print()
        if isinstance(m,str):
            probes=[x for t in trials for x in t["probes"]]
            print("  chosen",Counter(q[3] for q in probes),
                  "pooled cancellation",sum(x[2] for x in probes)/sum(x[2]+x[1] for x in probes),
                  "median",st.median(x[2]/(x[2]+x[1]) for x in probes))
        if name=="confirm":
            print("  bpt per seed",[(round(t['wall']['bpt'],4),round(t['compute']['bpt'],4)) for t in trials])
            for threshold in [7.25,7.0]:
                rows=[next((x for x in t['curve'] if x[-1]<=threshold),None) for t in trials]
                if all(rows):
                    print("  target",threshold,"mean Gops, seconds",round(st.mean(x[2] for x in rows)/1e9,3),round(st.mean(x[3] for x in rows),4))
                else:print("  target",threshold,"misses",rows.count(None))
