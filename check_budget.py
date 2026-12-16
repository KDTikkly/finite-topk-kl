"""Verify probe algebra against separate backwards and check the recorded budgets."""
from pathlib import Path
import json, math, statistics as st
import torch
import budget as p
from confirm import cost, LIMIT
m,_=p.create(47)
for b in p.SIZES:
    batch=p.stream[:b]
    m.zero_grad(set_to_none=True)
    x=batch[:,:-1]
    h=torch.nn.functional.rms_norm(m.layers(m.emb(x)+m.pos),(p.base.D,))
    z=m.head(h)
    z.retain_grad()
    torch.nn.functional.cross_entropy(z.flatten(0,1),batch[:,1:].flatten()).backward()
    e,n=p.estimate(h,z.grad,m.head.weight.grad,b)
    g1,g2=[torch.autograd.grad(p.base.loss(m,d),m.head.weight)[0] for d in batch.chunk(2)]
    expected=[((g1+g2)/2).square().sum().item(),((g1-g2)/2).square().sum().item()]
    assert all(math.isclose(a,c,rel_tol=1e-5) for a,c in zip((e,n),expected))
print("Four independent split-gradient comparisons passed")
pilot=json.loads(Path("budget_results.json").read_text())
check=json.loads(Path("confirm_results.json").read_text())
assert len(pilot["runs"])==25 and len(check["runs"])==18
for r in pilot["runs"]:
    assert r['at_tokens']['tokens']==196608
    i=r['at_time']['updates']
    assert r['trace'][i-1][1]<=p.SECONDS<r['trace'][i][1]
for r in check['runs']:
    assert r['wall']['time']<=p.SECONDS
    assert r['compute']['work']<=LIMIT
    batches=[x[3] for x in r['probes']]
    w=0
    for i in range(r['compute']['steps']+1):
        active=bool(batches)
        b=(16 if i==0 else batches[(i-1)//p.INTERVAL]) if active else r['mode']
        w+=cost(b,active and i%p.INTERVAL==0)
        if i==r['compute']['steps']-1:
            assert w==r['compute']['work']
    assert w>LIMIT
print("43 recorded budget comparisons passed")
for target in [7.25,7.0]:
    values={}
    for mode in (4,8,16,"direction"):
        rows=[next(x for x in r["curve"] if x[-1]<=target) for r in check["runs"] if r["mode"]==mode]
        values[mode]=[st.mean(x[i] for x in rows) for i in (2,3)]
    print(target,"savings relative to fixed 16: work and time")
    for mode,values_i in values.items():
        print(mode,[round(100*(1-a/b),3) for a,b in zip(values_i,values[16])])
