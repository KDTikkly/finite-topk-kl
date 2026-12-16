"""Reconstruct every decision and compare paired wall-clock times."""
import json
import math
from statistics import mean, median, stdev
from pathlib import Path
from gpu_summary import interpolate


def validate(r):
    mode=r['mode']
    if mode in ('dense','early'):
        assert r['skips']==([] if mode=='dense' else list(range(41,120,2)))
        return
    assert [l['after'] for l in r['log']]==list(range(10,321,10))
    errors=[]
    skips=[]
    for l in r['log']:
        t=l['after']
        assert l['audits']==[j for j in range(max(7,t-9),t,2) if j not in skips]
        assert len(l['audits'])==len(l['errors'])
        errors=(errors+l['errors'])[-16:]
        assert math.isclose(mean(errors),l['mean'],abs_tol=1e-9)
        assert math.isclose(stdev(errors),l['vol'],abs_tol=1e-9)
        assert math.dist(l['weights'],[0,0,0])<=.3000001
        on=t>=40 and mean(errors)+(.35 if mode=='rolling' else 0)*stdev(errors)<1.
        assert l['enabled']==on
        if on and t<320:
            skips.extend(range(t+1,t+9,2))
    assert skips==r['skips']


def hit(h,q,linear=False):
    for (i,t,a),(j,u,y) in zip(h,h[1:]):
        if y<=q:
            return t+(u-t)*(a-q)/(a-y) if linear else u
    return None


def summarize():
    doc=json.loads(Path('rolling_results.json').read_text())
    runs=doc['runs']
    by={(r['seed'],r['mode']):r for r in runs}
    assert len(by)==len(runs)==32
    wall=min(r['history'][-1][1] for r in runs)
    print('wall',wall)
    for r in runs:
        validate(r)
        h=r['history']
        assert [j for j,t,y in h]==list(range(0,321,10))
        assert all(a[1]<b[1] for a,b in zip(h,h[1:]))
        assert [x[2] for x in h[:5]]==[x[2] for x in by[r['seed'],'dense']['history'][:5]]
        r.update(end=h[-1][2],equal=interpolate(h,wall),seconds=h[-1][1],n=len(r['skips']),
                 linear=hit(h,7.25,True),step=next((j for j,t,y in h if y<=7.25),None))
        for q in [7.5,7.25,7.]:
            r[q]=hit(h,q)
    for m in ['dense','early','rolling','mean_only']:
        rs=[by[s,m] for s in range(951,959)]
        print(m)
        for key in ['n','seconds','tps','peak_mib','end','equal',7.5,7.25,'step','linear',7.]:
            vals=[r[key] for r in rs if r[key] is not None]
            print(key,round(mean(vals),5) if vals else None,len(vals),end=' | ')
        print()
        print('first crossings',[round(r[7.25],4) if r[7.25] else None for r in rs])
        print('skips',[r['n'] for r in rs])
        if m!='rolling':
            d=[by[r['seed'],'rolling'][7.25]-r[7.25] for r in rs
               if r[7.25] and by[r['seed'],'rolling'][7.25]]
            if len(d)==8:
                a=mean(d)
                margin=2.365*stdev(d)/math.sqrt(8)
                print('rolling minus',m,'mean median wins paired 95% t interval',
                      *[round(z,5) for z in [a,median(d),sum(z<0 for z in d),a-margin,a+margin]])
    return by


if __name__=='__main__':
    summarize()
