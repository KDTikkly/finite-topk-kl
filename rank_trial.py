"""Run sequentially, four CPU threads. Training and evaluation use disjoint bytes."""
import sys, copy, json, time, math, statistics
from pathlib import Path
import torch
import budget as p
from rank_step import step

B=8
D,T,V=p.base.D,p.base.T,p.base.V
N=B*T
REFERENCE=192
corrected="--corrected" in sys.argv
TIME=2.5
MODES={"dense":(0,False),"anchor8":(8,False),"anchor24":(24,False),"random8":(8,True)}
SEEDS=[501,502,503,504]
if corrected:
    MODES={"dense":(0,False,0),"r8_m128":(8,False,128),"r16_m128":(16,False,128),"r16_m256":(16,False,256)}
    SEEDS=[601,602,603,604]
if "--ablate" in sys.argv:
    MODES={"dense":(0,False,0),"r8_m128":(8,False,128),"sample_only":(-1,False,128),"random8_m128":(8,True,128)}
    SEEDS=[701,702,703,704]
# Same frozen evaluation slice for every run; previously used in the batch study.
tokens=p.base.tok.encode(p.base.data[1040000:].decode()).ids
p.holdout=torch.tensor(tokens[:256*65]).view(256,65)


def cost(r,random=False,samples=0):
    # Dense causal attention convention. Only the two prediction-head backward
    # GEMMs change. Include a conservative leading-order QR charge and reductions.
    shared=N*(6*(20*D*D+4*T*D)+2*D*V)+18*388864
    if r==-1: return shared+2*N*D+N*V+3*N+samples*(V+4*V*D+D)
    backward=4*N*D*V if not r else (
        4*N*r*r+2*r*N*V+4*r*V*D+4*N*r*D+2*N*D+2*N*V+2*N)
    return shared+backward+samples*(2*r*V+2*V+4*V*D+D)+int(samples>0)*(D*V+N)


LIMIT=REFERENCE*cost(0)


def run(seed,mode):
    order=torch.randperm(len(p.stream),generator=torch.Generator().manual_seed(seed))
    args=MODES[mode]
    start=time.perf_counter()
    m,opt=p.create(seed)
    elapsed=time.perf_counter()-start
    assert sum(t.numel() for t in m.parameters())==388864
    work_steps=LIMIT//cost(*args)
    rows={}
    for j,ix in enumerate(order.split(B),1):
        prev=elapsed
        state=copy.deepcopy(m.state_dict()) if TIME-.3<prev<=TIME else None
        t=time.perf_counter()
        step(m,opt,p.stream[ix],*args)
        elapsed+=time.perf_counter()-t
        if prev<=TIME<elapsed:
            assert state is not None
            with torch.random.fork_rng(devices=[]):
                sm,_=p.create(seed)
                sm.load_state_dict(state)
                rows["time"]=[j-1,prev,p.evaluate(sm)]
        if j in (64,128,REFERENCE,work_steps):
            entry=[j,elapsed,p.evaluate(m)]
            rows[str(j)]=entry
            if j==work_steps:
                rows["work"]=entry
        if "time" in rows and "work" in rows:
            break
    assert "time" in rows and "work" in rows
    print(seed,mode,rows["time"][0],*[round(rows[k][2],5) for k in ("192","work","time")],flush=True)
    return dict(seed=seed,mode=mode,rows=rows)


if __name__=="__main__":
    warm,opt=p.create(0)
    for args in MODES.values():
        for _ in range(3):
            step(warm,opt,p.stream[:B],*args)
    results=dict(budget=LIMIT,time=TIME,per_step={m:cost(*args) for m,args in MODES.items()},trials=[])
    print(results,flush=True)
    modes=list(MODES)
    for i,seed in enumerate(SEEDS):
        for m in modes[i:]+modes[:i]:
            results["trials"].append(run(seed,m))
            Path("ablation_results.json" if "--ablate" in sys.argv else "corrected_results.json" if corrected else "rank_results.json").write_bytes((json.dumps(results,indent=2)+"\n").encode())
