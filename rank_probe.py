"""Offline analysis. SVD is never used by the compressed training step."""
import budget as p
from rank_step import factors
import torch
import json
from pathlib import Path

def spectrum(x):
    s=torch.linalg.svdvals(x.float()).square()
    cum=s.cumsum(0)/s.sum()
    return [int((cum<cut).sum())+1 for cut in (.90,.99)]+[round(float(s.sum()/s.max()),3)]

def probe():
    model,opt=p.create(401)
    batches=torch.randperm(len(p.stream),generator=torch.Generator().manual_seed(401)).split(8)
    rows=[]
    for step,i in enumerate(batches[:193]):
        data=p.stream[i]
        if step in (0,16,48,96,144,192):
            samples={}
            def capture(name):
                def hook(layer,inputs,out):
                    out.retain_grad()
                    samples[name]=out
                return hook
            handles=[layer.register_forward_hook(capture(name))
                for name,layer in model.named_modules() if isinstance(layer,torch.nn.Linear)]
            opt.zero_grad(set_to_none=True)
            p.base.loss(model,data).backward()
            for h in handles:h.remove()
            stats={k:spectrum(x.grad.flatten(0,1)) for k,x in samples.items()}
            prob=samples['head'].detach().flatten(0,1).softmax(-1)
            stats['probability']=spectrum(prob)
            stats['head_weight']=spectrum(model.head.weight.grad)
            col=prob.sum(0)
            rem=prob[:,torch.ones(len(col),dtype=torch.bool).scatter_(0,col.topk(128).indices,False)]
            stats['tail128']=spectrum(rem)
            q,c=factors(prob,8)
            e=prob-q@c
            w=model.head.weight.detach()
            rows.append(dict(step=step,stats=stats,
                captured=float(1-e.square().sum()/prob.square().sum()),
                dx_variance_ratio=float((e@w).square().sum()/(prob@w).square().sum())))
            print(step,stats['head'],stats['probability'],stats['tail128'],flush=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        else:p.update(model,opt,data)
    Path('rank_probe.json').write_bytes((json.dumps(rows,indent=2)+'\n').encode())

if __name__=="__main__":
    probe()
