"""Estimate action value with paired 10-update rollouts, then deploy before forward."""
import copy
import json
import math
import sys
import time
from pathlib import Path
import torch
import gpu_trial as b

ACTIONS=('dense','forecast','freeze')
STEPS=240
CAL=Path('value_cal.json')
RESULT=Path('value_results.json')


def setup(seed):
    torch.manual_seed(seed)
    model=b.Model().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),fused=True)
    prefix=[model.emb.weight,model.pos]+list(model.blocks[:4].parameters())
    starts=torch.randint(len(b.train)-b.T,(STEPS,b.B,1),generator=torch.Generator().manual_seed(seed))
    batches=b.train[starts.cuda()+torch.arange(b.T+1,device='cuda')]
    return model,opt,prefix,batches


def block(model,opt,prefix,batches,action):
    # Each pair starts with a full anchor. Forecasts use raw gradients before clipping.
    saved=None
    losses=[]
    for i,batch in enumerate(batches):
        skip=action!='dense' and i%2==1
        opt.zero_grad(set_to_none=True)
        if skip:
            for p in prefix:
                p.requires_grad_(False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(batch)
        losses.append(loss.detach())
        loss.backward()
        if skip:
            for p in prefix:
                p.requires_grad_(True)
            if action=='forecast':
                for p,g in zip(prefix,saved,strict=True):
                    assert p.grad is None
                    p.grad=g
                saved=None
        elif action=='forecast':
            saved=torch._foreach_mul([p.grad for p in prefix],.10)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    assert saved is None
    return torch.stack(losses).mean().item()/math.log(2)


@torch.no_grad()
def probe(model,batches):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.stack([model(d) for d in batches]).mean().item()/math.log(2)


def calibrate():
    # Distinct windows from the training pool, independent of validation.
    t0=time.perf_counter()
    records=[]
    for s,seed in enumerate((1001,1002,1003)):
        model,opt,prefix,batches=setup(seed)
        ix=torch.randint(len(b.train)-b.T,(8,b.B,1),generator=torch.Generator().manual_seed(seed+500))
        check=b.train[ix.cuda()+torch.arange(b.T+1,device='cuda')]
        last=math.log2(b.V)
        for j in range(0,STEPS,10):
            before=probe(model,check)
            state=copy.deepcopy((model.state_dict(),opt.state_dict()))
            row=dict(seed=seed,j=j,last=last,before=before,arms={})
            order=list(ACTIONS)
            k=(s+j//10)%3
            for act in order[k:]+order[:k]:
                if act=='dense':
                    m,o,p=model,opt,prefix
                else:
                    m,o,p=alt
                    m.load_state_dict(state[0])
                    o.load_state_dict(copy.deepcopy(state[1]))
                torch.cuda.synchronize()
                start=time.perf_counter()
                train=block(m,o,p,batches[j:j+10],act)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                row['arms'][act]=dict(gain=before-probe(m,check),seconds=elapsed,train=train)
            last=row['arms']['dense']['train']
            records.append(row)
        print('calibrated',seed,round(time.perf_counter()-t0,2),flush=True)
        CAL.write_bytes((json.dumps(dict(seconds=time.perf_counter()-t0,records=records),indent=2)+'\n').encode())


if __name__=='__main__':
    b.train,b.valid=b.data()
    for act in ACTIONS:
        m,o,p,x=setup(1000)
        print('warm',act,block(m,o,p,x[:10],act),flush=True)
    if '--calibrate' in sys.argv:
        alt=setup(1000)[:3]
        calibrate()
    elif '--replicate' in sys.argv:
        from value_support import Support
        from value_policy import benchmark
        benchmark(setup,block,b,Support,('dense','value','simple'),range(1051,1063),'replica_results.json')
    elif '--support' in sys.argv:
        from value_support import Support
        from value_policy import benchmark
        benchmark(setup,block,b,Support,('dense','value','original'),range(1031,1040),'support_results.json')
    else:
        from value_policy import benchmark
        benchmark(setup,block,b)
