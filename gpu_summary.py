"""All times are synchronized training seconds, excluding evaluation."""
import json
import sys
from statistics import mean
from pathlib import Path

def interpolate(h, t):
    for (a,u,x),(b,v,y) in zip(h,h[1:]):
        if u<=t<=v:
            return x+(t-u)/(v-u)*(y-x)
    raise ValueError(t)


def summarize(doc):
    runs = doc['runs']
    modes = list(dict.fromkeys(r['mode'] for r in runs))
    seeds = sorted(set(r['seed'] for r in runs))
    wall = min(r['history'][-1][1] for r in runs)
    for seed in seeds:
        group = [r for r in runs if r['seed']==seed]
        assert len(group)==len(modes)
        assert len(set(r['history'][0][2] for r in group))==1
        for r in group:
            assert r['history'][-1][0]==doc['steps']
            for plan in r['plans']:
                for i in range(4):
                    assert sorted(plan['rows'][i::4])==[1024]*3+[2048]*3
    print(doc['gpu'],runs[0]['params'],len(runs),'runs, shared time',round(wall,4))
    output = {}
    for mode in modes:
        subset = [r for r in runs if r['mode']==mode]
        def avg(fn):
            return round(mean(fn(r) for r in subset),5)
        summary = dict(tps=avg(lambda r:r['tps']),seconds=avg(lambda r:r['history'][-1][1]),
                       peak=avg(lambda r:r['peak_mib']),bpt=avg(lambda r:r['history'][-1][2]),
                       equal_time=avg(lambda r:interpolate(r['history'],wall)),
                       best=avg(lambda r:min(y for _,_,y in r['history'])))
        for goal in (7.5,7.25,7.,6.5,6.):
            hits = [next((t for j,t,y in r['history'] if y<=goal),None) for r in subset]
            ok = [t for t in hits if t is not None]
            summary[str(goal)] = [len(ok), round(mean(ok),5) if ok else None]
        print(mode,summary)
        output[mode] = summary
    plans = [p for r in runs if r['mode']=='dynamic' for p in r['plans']]
    for i,name in enumerate(('qkv','out','up','down')):
        for m in (1024,2048):
            pairs = [(p['r90'][k],p['retained'][k]) for p in plans
                     for k in range(i,24,4) if p['rows'][k]==m]
            if pairs:
                print(name,m,round(mean(x for x,y in pairs),2),round(mean(y for x,y in pairs),4))
    index = {(r['seed'],r['mode']): r for r in runs}
    for ref in ('dense','fixed'):
        if ref not in modes or 'dynamic' not in modes:
            continue
        print('Dynamic versus',ref,'paired throughput %, final BPT delta, equal time delta')
        for seed in seeds:
            x,y = index[seed,'dynamic'],index[seed,ref]
            print(seed,round(100*(x['tps']/y['tps']-1),2),
                  round(x['history'][-1][2]-y['history'][-1][2],4),
                  round(interpolate(x['history'],wall)-interpolate(y['history'],wall),4))
    return output


if __name__=='__main__':
    summarize(json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'gpu_results.json').read_text()))
