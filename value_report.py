"""Verify recorded causal choices and compare first crossings."""
from collections import Counter
from statistics import mean,median,stdev
from pathlib import Path
import json
import math
from gpu_summary import interpolate
from rolling_summary import hit
from value_policy import Policy


def report(file='value_results.json',controller=Policy):
    data=json.loads(Path(file).read_text())
    cal=json.loads(Path('value_cal.json').read_text())
    policy=controller(cal['records'])
    original=Policy(cal['records'])
    assert policy.cost==data['cost']
    runs=data['runs']
    modes=list(dict.fromkeys(r['mode'] for r in runs))
    seeds=sorted(set(r['seed'] for r in runs))
    assert set(seeds).isdisjoint(row['seed'] for row in cal['records'])
    by={(r['seed'],r['mode']):r for r in runs}
    assert len(by)==len(modes)*len(seeds)==len(runs)
    wall=min(r['history'][-1][1] for r in runs)
    print('wall',wall,'pilot',cal['seconds'])
    for r in runs:
        h=r['history']
        assert len(r['trace'])==24
        assert [j for j,t,y in h]==list(range(0,241,10))
        assert h[0]==by[r['seed'],'dense']['history'][0]
        assert all(u[1]<v[1] for u,v in zip(h,h[1:]))
        last=11.
        for i,row in enumerate(r['trace']):
            if r['mode'] in ('value','original'):
                act,score=(policy if r['mode']=='value' else original).choose(i*10,last)
                assert act==row['action'] and all(abs(score[k]-row['score'][k])<1e-9 for k in score)
            elif r['mode']=='simple':
                lo,hi=policy.bounds[i*10]
                assert row['action']==('freeze' if i and lo<=last<=hi else 'dense')
            else:
                assert row['action']==r['mode']
            last=row['train']
        r.update(end=h[-1][2],equal=interpolate(h,wall),seconds=h[-1][1],
                 linear=hit(h,7.25,True),step=next((j for j,t,y in h if y<=7.25),None))
        for q in [7.5,7.25,7.]:
            r[q]=hit(h,q)
    for m in modes:
        rs=[by[s,m] for s in seeds]
        print(m,Counter(row['action'] for r in rs for row in r['trace']))
        for key in ['seconds','tps','peak','end','equal',7.5,7.25,'step','linear',7.]:
            vals=[r[key] for r in rs if r[key] is not None]
            print(key,round(mean(vals),5) if vals else None,len(vals),end=' | ')
        print()
        print('crossings',[round(r[7.25],4) if r[7.25] else None for r in rs])
        if m!='value':
            d=[by[r['seed'],'value'][7.25]-r[7.25] for r in rs
               if r[7.25] and by[r['seed'],'value'][7.25]]
            if len(d)>1:
                a=mean(d)
                print('value minus',m,'pairs mean median wins',len(d),round(a,5),round(median(d),5),sum(z<0 for z in d))
                if len(d) in (6,8,9,12):
                    margin={6:2.571,8:2.365,9:2.306,12:2.201}[len(d)]*stdev(d)/math.sqrt(len(d))
                    print('paired t interval',round(a-margin,5),round(a+margin,5))
    return by


if __name__=='__main__':
    report()
