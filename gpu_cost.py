"""Isolate weight products at the training shapes. Synthetic BF16 operands."""
import json
import time
from pathlib import Path
from statistics import median
import torch
from gpu_layer import weight_grad


@torch.no_grad()
def measure(d,v):
    g = torch.randn(2048,v,device='cuda',dtype=torch.bfloat16)
    x = torch.randn(2048,d,device='cuda',dtype=torch.bfloat16)
    idx = torch.randperm(len(g),device=g.device)[:1024]
    a,b = g[:1024].contiguous(),x[:1024].contiguous()
    ops = dict(dense=lambda:g.T@x, half_only=lambda:a.T@b,
               cached_indices=lambda:weight_grad(g,x,1024,idx),
               full_sketch=lambda:weight_grad(g,x,1024))
    samples = {key:[] for key in ops}
    for fn in ops.values():
        for _ in range(16):
            fn()
    for k in range(8):
        names = list(ops)
        i = k%4
        for name in names[i:]+names[:i]:
            fn = ops[name]
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(128):
                fn()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter()-t)*1e6/128)
    print(d,v,{name:round(median(x),2) for name,x in samples.items()})
    return samples


if __name__=='__main__':
    torch.manual_seed(811)
    times = {name:measure(d,v) for name,d,v in
             [('qkv',512,1536),('out',512,512),('up',512,2048),('down',2048,512)]}
    Path('gpu_cost.json').write_bytes((json.dumps(times,indent=2)+'\n').encode())
