"""Forecast raw gradients before clipping. Run time_probe.py first."""
import json
import math
import time
from pathlib import Path
import torch
import gpu_trial as b

MODES=['dense','predict','freeze','zero','replay']
SEEDS=[921,922,923,924,925]
K=4


def fit():
    raw=torch.tensor(json.loads(Path('time_probe.json').read_text()),dtype=torch.double)
    coeff=[]
    for lo,hi in [(41,120),(121,240)]:
        stage=[]
        for i in range(K+1):
            r=raw[(raw[:,0]>=lo)&(raw[:,0]<=hi)&(raw[:,1]==i)&(raw[:,0]%2==1)]
            assert len(r)==(hi-lo+1)//2
            a=float(r[:,5].sum()/r[:,3].sum())
            assert math.isfinite(a)
            stage.append(max(0.,min(1.,a)))
        coeff.append(stage)
    return coeff


def run(seed,mode,count,coeff,warm=False,stop=100000):
    torch.manual_seed(seed)
    model=b.Model().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),fused=True)
    groups=[[model.emb.weight,model.pos]]+[list(l.parameters()) for l in model.blocks[:K]]
    prefix=[p for group in groups for p in group]
    scale=[[a for group,a in zip(groups,cs) for p in group] for cs in coeff]
    starts=torch.randint(len(b.train)-b.T,(count,b.B,1),generator=torch.Generator().manual_seed(seed))
    batches=b.train[starts.cuda()+torch.arange(b.T+1,device="cuda")]
    history=[[0,0.,b.evaluate(model)]]
    saved=None
    elapsed=0.
    skips=0
    start_skip=3 if warm else 41
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    for j,batch in enumerate(batches,1):
        skip=mode!='dense' and start_skip<=j<=stop and j%2==1
        opt.zero_grad(set_to_none=True)
        if skip:
            skips+=1
            for p in prefix:
                p.requires_grad_(False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(batch)
        loss.backward()
        if skip:
            for p in prefix:
                p.requires_grad_(True)
            if mode!='freeze':
                assert saved is not None
                for p,g in zip(prefix,saved):
                    assert p.grad is None
                    p.grad=g
                saved=None
        elif mode in ('predict','replay','zero') and start_skip<=j+1<=stop and j%2==0 and j<count:
            grads=[p.grad for p in prefix]
            factors=scale[int(j+1>120)] if mode=='predict' else [float(mode=='replay')]*len(prefix)
            saved=torch._foreach_mul(grads,factors)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%10==0 or j==count:
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-t
            history.append([j,elapsed,b.evaluate(model)])
            torch.cuda.synchronize()
            t=time.perf_counter()
    assert saved is None
    return dict(mode=mode,seed=seed,skips=skips,history=history,tps=count*b.N/elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=='__main__':
    coeff=fit()
    doc=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,coeff=coeff,
             prefix_blocks=K,runs=[])
    print(doc,flush=True)
    b.train,b.valid=b.data()
    for mode in MODES:
        print('warm',mode,run(920,mode,10,coeff,True)['history'][-1],flush=True)
    for i,seed in enumerate(SEEDS):
        for mode in MODES[i:]+MODES[:i]:
            r=run(seed,mode,240,coeff)
            print(seed,mode,round(r['tps']),r['history'][-1],flush=True)
            doc['runs'].append(r)
            Path('time_results.json').write_bytes((json.dumps(doc,indent=2)+'\n').encode())
