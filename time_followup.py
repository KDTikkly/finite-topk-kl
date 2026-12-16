import json
from pathlib import Path
from statistics import mean
from gpu_summary import interpolate

runs=json.loads(Path('time_long.json').read_text())['runs']
assert len(runs)==16
wall=min(r['history'][-1][1] for r in runs)
print('wall',wall)
for s in range(931,935):
    group={r['mode']:r for r in runs if r['seed']==s}
    assert len(group)==4
    for m,r in group.items():
        assert r['skips']=={'dense':0,'predict':160,'early':40,'freeze_early':40}[m]
        h=r['history']
        assert [j for j,t,y in h]==list(range(0,361,10))
        assert [y for j,t,y in h[:5]]==[y for j,t,y in group['dense']['history'][:5]]
        r['equal']=interpolate(h,wall)
        r['end']=h[-1][2]
        r['best']=min(y for j,t,y in h)
        r['seconds']=h[-1][1]
        for threshold in [7.5,7.25,7.0]:
            r[threshold]=next((t for j,t,y in h if y<=threshold),None)
for m in ['dense','predict','early','freeze_early']:
    group=[r for r in runs if r['mode']==m]
    print(m)
    for key in ['tps','seconds','equal','end','best',7.5,7.25,7.0]:
        vals=[r[key] for r in group if r[key] is not None]
        print(key,round(mean(vals),5) if vals else None,len(vals),end=' | ')
    print()
    print([(r['seed'],round(r['equal'],4),round(r[7.25] or 0,3)) for r in group])
