"""Run from this directory. No downloads. See GPU.md for the experiment."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from gpu_layer import Linear, allocate
from rank_step import ProjectedCE

D, L, B, T, V = 512, 6, 16, 128, 2048
N = B*T
torch.set_num_threads(4)
smoke = "--smoke" in sys.argv
steps = 8 if smoke else 240
interval = 4 if smoke else 10
modes = ["dense", "head", "dynamic", "both", "fixed"]
seeds = [811] if smoke else [811, 812, 813, 814, 815]


def data():
    raw = Path("../tiny.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([raw[:800000].decode()], trainer=trainers.BpeTrainer(
        vocab_size=V, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    def encode(buf):
        return torch.tensor(tok.encode(buf.decode()).ids, device="cuda")
    return encode(raw[:800000]), encode(raw[900000:])[:128*(T+1)].view(128,T+1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = Linear(D,3*D,bias=False)
        self.out = Linear(D,D,bias=False)
        self.up = Linear(D,4*D,bias=False)
        self.down = Linear(4*D,D,bias=False)

    def forward(self,x):
        q,k,v = self.qkv(F.rms_norm(x,(D,))).view(B,T,3,8,64).permute(2,0,3,1,4).unbind()
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(a.transpose(1,2).reshape(B,T,D))
        return x + self.down(F.gelu(self.up(F.rms_norm(x,(D,)))))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V,D)
        self.pos = nn.Parameter(torch.randn(T,D)*.1)
        self.blocks = nn.Sequential(*(Block() for _ in range(L)))
        self.head = nn.Linear(D,V)

    def forward(self,batch,head=False):
        x = self.emb(batch[:,:-1])+self.pos
        x = F.rms_norm(self.blocks(x),(D,)).flatten(0,1).float()
        y = batch[:,1:].reshape(-1)
        if head:
            return ProjectedCE.apply(x,self.head.weight,self.head.bias,y,16,False,N//4)
        return F.cross_entropy(self.head(x),y)


@torch.no_grad()
def evaluate(model):
    model.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        score = torch.stack([model(batch) for batch in valid.split(B)]).mean().item()/math.log(2)
    model.train()
    assert math.isfinite(score)
    return score


def run(seed,mode,count):
    torch.manual_seed(seed)
    model = Model().cuda()
    layers = [l for l in model.modules() if isinstance(l,Linear)]
    assert len(layers)==4*L
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),fused=True)
    starts = torch.randint(len(train)-T,(count,B,1),generator=torch.Generator().manual_seed(seed))
    batches = train[starts.cuda()+torch.arange(T+1, device="cuda")]
    elapsed = 0.
    history = [[0,0.,evaluate(model)]]
    plans = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for j,batch in enumerate(batches,1):
        probe = mode in ("dynamic","both") and (j-1)%32==0
        if probe:
            for l in layers:
                l.probing = True
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = model(batch,mode in ("head","both"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if probe:
            for l in layers:
                l.probing = False
            plans.append(dict(step=j,**allocate(layers,N)))
        if mode == "fixed" and j == 1:
            for i,l in enumerate(layers):
                l.m = N//2 if (i//4)%2==0 else 0
        if j%interval==0 or j==count:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            history.append([j,elapsed,evaluate(model)])
            torch.cuda.synchronize()
            start = time.perf_counter()
    return dict(mode=mode,seed=seed,params=sum(p.numel() for p in model.parameters()),
                history=history,plans=plans,tps=count*N/elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    doc = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
               tokens_per_step=N,steps=steps,runs=[])
    print(doc,flush=True)
    train,valid = data()
    print(len(train),valid.shape,flush=True)
    for mode in modes:
        print("warmup",mode,run(800,mode,5)["history"][-1],flush=True)
    for i,seed in enumerate(seeds):
        for mode in modes[i:]+modes[:i]:
            result = run(seed,mode,steps)
            doc["runs"].append(result)
            print(seed,mode,round(result["tps"]),result["history"][-1],flush=True)
            Path("gpu_smoke.json" if smoke else "gpu_results.json").write_bytes(
                (json.dumps(doc,indent=2)+"\n").encode())
