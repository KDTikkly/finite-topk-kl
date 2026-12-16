"""Causal forecast diagnostics, dense trajectory only."""
import json
from pathlib import Path
import torch
import gpu_trial as b


def probe():
    torch.manual_seed(901)
    train,_=b.data()
    model=b.Model().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),fused=True)
    starts=torch.randint(len(train)-b.T,(240,b.B,1),generator=torch.Generator().manual_seed(901))
    batches=train[starts.cuda()+torch.arange(b.T+1,device="cuda")]
    groups=[[model.emb.weight,model.pos]]+[list(layer.parameters()) for layer in model.blocks]
    rows=[]
    last={}
    ema={}
    for j,batch in enumerate(batches,1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model(batch)
        loss.backward()
        for i,group in enumerate(groups):
            g=torch.cat([p.grad.flatten() for p in group])
            if j>1:
                a,h=last[i],ema[i]
                rows.append(torch.stack([g.new_tensor(j),g.new_tensor(i),g@g,a@a,h@h,g@a,g@h]))
                h.lerp_(g,.25)
            else:
                ema[i]=g.clone()
            last[i]=g
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    raw=torch.stack(rows).double().cpu()
    Path('time_probe.json').write_bytes((json.dumps(raw.tolist())+'\n').encode())
    for lo,hi in [(2,40),(41,120),(121,240)]:
        for i in range(7):
            r=raw[(raw[:,0]>=lo)&(raw[:,0]<=hi)&(raw[:,1]==i)]
            print(lo,i,*[round(float(x),4) for k in [3,4] for x in (
                (r[:,k+2]/(r[:,2]*r[:,k]).sqrt()).mean(),
                r[:,k+2].sum()/r[:,k].sum(),
                r[:,k+2].square().div(r[:,2]*r[:,k]).mean())],flush=True)


if __name__=='__main__':
    probe()
