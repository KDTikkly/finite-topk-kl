"""Check the locked policy on fresh seeds and aggregate matched comparisons."""
import json
import math
from pathlib import Path
from statistics import mean,median,stdev
from time import perf_counter
from value_report import report
from value_support import Support


def check():
    old=report('support_results.json',Support)
    new=report('replica_results.json',Support)
    allrows={**old,**new}
    seeds=sorted({s for s,m in allrows})
    assert len(seeds)==21
    print('Paired analysis, guarded minus dense')
    for rows in [old,new,allrows]:
        ss=sorted({s for s,m in rows})
        for key in (7.25,'linear',7.5,'equal'):
            pairs=[(rows[s,'value'][key],rows[s,'dense'][key]) for s in ss]
            d=[a-b for a,b in pairs if a is not None and b is not None]
            if len(d)==len(ss):
                t={9:2.306,12:2.201,21:2.086}[len(ss)]
                half=t*stdev(d)/math.sqrt(len(ss))
                print(len(ss),key,'means, difference, 95% interval, wins',
                      *[round(x,6) for x in (mean(x for x,y in pairs),mean(y for x,y in pairs),
                        mean(d),mean(d)-half,mean(d)+half)],sum(x<0 for x in d))
    doc=json.loads(Path('value_cal.json').read_text())
    policy=Support(doc['records'])
    us=[]
    states=[(10*i,11. if i==0 else r['trace'][i-1]['train'])
            for (s,m),r in new.items() if m=='value' for i in range(24)]
    for _ in range(9):
        t=perf_counter()
        for j,l in states:
            policy.choose(j,l)
        us.append((perf_counter()-t)*1e6/len(states))
    print('Median CPU microseconds per block decision',round(median(us),2))


if __name__=='__main__':
    check()
