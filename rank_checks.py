"""Analytical identities, exact expectation by enumeration, and budget checks."""
import itertools
from pathlib import Path
import json
from statistics import mean
import torch
from rank_step import factors,products,ProjectedCE

def check():
    torch.set_num_threads(1)
    torch.manual_seed(410)
    n,d,v,r=8,5,13,3
    x,w,b=[torch.randn(*shape,dtype=torch.double,requires_grad=True)
           for shape in ((n,d),(v,d),(v,))]
    y=torch.tensor([0,0,5,9,0,6,12,7])
    z=x@w.T+b
    ref=torch.nn.functional.cross_entropy(z,y)
    exact=torch.autograd.grad(ref,(x,w,b))
    def close(a,b):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    for rank,m in ((n,0),(r,n),(-1,n),(r,0)):
        val=ProjectedCE.apply(x,w,b,y,rank,False,m)
        close(val,ref)
        grads=torch.autograd.grad(val,(x,w,b))
        if m==n or rank==n:
            for a,t in zip(grads,exact):close(a,t)
    p=z.detach().softmax(-1)
    q,c=factors(p,r)
    ph=q@c
    close(ph.sum(0),p.sum(0))
    close(ph.sum(1),p.sum(1))
    close((p-ph).square().sum(),p.square().sum()-c.square().sum())
    delta=ph-torch.nn.functional.one_hot(y,v)
    close(grads[0],delta@w/n)
    close(grads[1],delta.T@x/n)
    close(grads[2],exact[2])
    # Exhaust all 28 possible two-row samples through the implementation.
    from unittest.mock import patch
    samples=[]
    for ix in itertools.combinations(range(n),2):
        with patch("torch.randperm",return_value=torch.tensor(ix)):
            samples.append(products(p,x.detach(),w.detach(),y,r,samples=2))
    for k in range(3):
        close(torch.stack([s[k] for s in samples]).mean(0)/n,exact[k])
    mse=mean((s[0]/n-exact[0]).square().sum().item() for s in samples)
    close(torch.tensor(mse,dtype=torch.double),3*(grads[0]-exact[0]).square().sum())
    a=(p-ph).unsqueeze(2)*x.detach().unsqueeze(1)
    expected=3*(a-a.mean(0)).square().sum()/(n*(n-1))
    observed=torch.stack([(s[1]/n-exact[1]).square().sum() for s in samples]).mean()
    close(observed,expected)
    print("Projection, sparse labels, dense limits, bias, 28 subsets and variance passed.")

def report(f):
    doc=json.loads(Path(f).read_text())
    print(f)
    for name,c in doc["per_step"].items():
        runs=[r['rows'] for r in doc['trials'] if r['mode']==name]
        assert len(runs)==4
        for a in runs:
            assert a["work"][0]==doc["budget"]//c and a["time"][1]<=doc["time"]
        print(name, "steps",runs[0]["work"][0],"mean BPT 192 / work / time, sec at 192",
              *[round(mean(x[k][2] for x in runs),5) for k in ("192","work","time")],
              round(mean(x['192'][1] for x in runs),4))
        base=[r['rows'] for r in doc['trials'] if r['mode']=='dense']
        print("paired work deltas", [round(x['work'][2]-y['work'][2],4) for x,y in zip(runs,base)])

if __name__=="__main__":
    check()
    for f in ("rank_results.json","corrected_results.json","ablation_results.json"):
        report(f)
