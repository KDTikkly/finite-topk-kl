"""Validate pairing, calibration and reporting."""
import json
from pathlib import Path
from statistics import mean
from gpu_summary import interpolate

runs=json.loads(Path('time_results.json').read_text())
modes=['dense','predict','freeze','zero','replay']
seeds=list(range(921,926))
raw=json.loads(Path('time_probe.json').read_text())
for phase,(lo,hi) in enumerate([(41,120),(121,240)]):
    for i,a in enumerate(runs['coeff'][phase]):
        rows=[r for r in raw if lo<=r[0]<=hi and r[0]%2==1 and r[1]==i]
        xy=sum(r[5] for r in rows)
        xx=sum(r[3] for r in rows)
        assert abs(a-xy/xx)<1e-10
        print(lo,i,'calibration error reduction %',round(100*(2*a*xy-a*a*xx)/sum(r[2] for r in rows),3))
index={(r['seed'],r['mode']):r for r in runs['runs']}
assert len(index)==len(runs['runs'])==25
wall=min(r['history'][-1][1] for r in runs['runs'])
print('common seconds',wall)
for s in seeds:
    for mode in modes:
        r=index[s,mode]
        h=r['history']
        assert r['skips']==(0 if mode=='dense' else 100)
        assert [j for j,t,y in h]==list(range(0,241,10))
        assert all(u[1]<v[1] for u,v in zip(h,h[1:]))
        assert [y for _,_,y in h[:5]]==[y for _,_,y in index[s,'dense']['history'][:5]]
        r['equal']=interpolate(h,wall)
        r['final']=h[-1][2]
        r['seconds']=h[-1][1]
        for threshold in (7.5,7.25,7.0):
            r[threshold]=next((t for j,t,y in h if y<=threshold),None)
for mode in modes:
    group=[index[s,mode] for s in seeds]
    print(mode)
    for key in ('tps','seconds','peak_mib','final','equal',7.5,7.25,7.0):
        vals=[r[key] for r in group if r[key] is not None]
        print(key,round(mean(vals),5) if vals else None,len(vals),end=' | ')
    print()
    if mode!='predict':
        for key in ('tps','final','equal',7.25):
            print('predict minus',mode,key,[round(index[s,'predict'][key]-index[s,mode][key],4) for s in seeds
                 if index[s,'predict'][key] is not None and index[s,mode][key] is not None])
