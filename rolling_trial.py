"""Paired CUDA experiment with rotating method order."""
import json
import time
from pathlib import Path
import torch
from time_trial import fit, b, K
from rolling_gate import Gate

MODES=['dense','early','rolling','mean_only']
SEEDS=range(951,959)
STEPS=320


def trial(seed,mode,coeff,count=STEPS):
    torch.manual_seed(seed)
    model=b.Model().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),fused=True)
    groups=[[model.emb.weight,model.pos]]+[list(l.parameters()) for l in model.blocks[:K]]
    prefix=[p for group in groups for p in group]
    scale=[a for group,a in zip(groups,coeff[0]) for p in group]
    starts=torch.randint(len(b.train)-b.T,(count,b.B,1),generator=torch.Generator().manual_seed(seed))
    batches=b.train[starts.cuda()+torch.arange(b.T+1,device='cuda')]
    history=[[0,0.,b.evaluate(model)]]
    gate=Gate(0. if mode=='mean_only' else .35) if mode in ('rolling','mean_only') else None
    saved=None
    elapsed=0.
    skips=[]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    for j,batch in enumerate(batches,1):
        skip=gate.skip(j) if gate else mode=='early' and 41<=j<=119 and j%2==1
        opt.zero_grad(set_to_none=True)
        if skip:
            skips.append(j)
            for p in prefix:
                p.requires_grad_(False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(batch)
        loss.backward()
        if skip:
            if gate:
                saved=gate.predict()
            for p,g in zip(prefix,saved,strict=True):
                assert p.grad is None
                p.requires_grad_(True)
                p.grad=g
            saved=None
        elif gate:
            gate.observe(j,[p.grad for p in prefix])
        elif mode=='early' and 40<=j<=118 and j%2==0 and j<count:
            saved=torch._foreach_mul([p.grad for p in prefix],scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%10==0:
            if gate:
                gate.update(j)
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-t
            history.append([j,elapsed,b.evaluate(model)])
            torch.cuda.synchronize()
            t=time.perf_counter()
    assert saved is None
    return dict(mode=mode,seed=seed,skips=skips,history=history,tps=count*b.N/elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,log=gate.log if gate else [])


if __name__=='__main__':
    coeff=fit()
    b.train,b.valid=b.data()
    doc=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,steps=STEPS,
             threshold=7.25,early=coeff[0],runs=[])
    print(doc,flush=True)
    for m in MODES:
        print('warm',m,len(trial(950,m,coeff,60)['skips']),flush=True)
    for i,s in enumerate(SEEDS):
        k=i%len(MODES)
        for m in MODES[k:]+MODES[:k]:
            r=trial(s,m,coeff)
            print(s,m,round(r['tps']),len(r['skips']),r['history'][-1],flush=True)
            doc['runs'].append(r)
            Path('rolling_results.json').write_bytes((json.dumps(doc,indent=2)+'\n').encode())
