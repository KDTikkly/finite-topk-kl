"""One-machine budget comparison. Run from this directory with --bpe."""
import sys, json, time, math, statistics, copy
from pathlib import Path
import torch
import torch.nn.functional as F
if '--bpe' not in sys.argv:
    sys.argv.append('--bpe')
import init_trial as base

clock = time.perf_counter
SIZES = (4, 8, 16, 32)
MODES = (*SIZES, "adaptive")
SEEDS = (11,22,33,44,55)
STEPS = 3072  # sequences, 196608 targets
SECONDS = 2.5
INTERVAL = 8
stream = torch.tensor(base.tokens[:4992*65]).reshape(-1,65)
# A slice disjoint from the BPE fit and from earlier evaluation at byte 900000.
text = base.tok.encode(base.data[800000:900000].decode()).ids
holdout = torch.tensor(text[:256*65]).reshape(-1,65)
assert len(text)>=256*65

def create(seed):
    torch.manual_seed(seed)
    m=base.Model()
    m.setup("rope")
    opt=torch.optim.AdamW(m.parameters(), lr=.002, betas=(.9,.95))
    return m,opt

@torch.no_grad()
def estimate(hidden,dz,full,b):
    # The backward for mean CE already computed (g1 + g2) / 2.
    # Only reconstruct g1. The second half follows by subtraction.
    x=hidden[:b//2].flatten(0,1)
    z=dz[:b//2].flatten(0,1)
    half=2*(z.T @ x)
    noise=(half-full).square().sum().item()
    energy=full.square().sum().item()
    return energy,noise

def update(m,opt,data,probe=False):
    opt.zero_grad(set_to_none=True)
    x=data[:,:-1]
    hidden=F.rms_norm(m.layers(m.emb(x)+m.pos),(base.D,))
    logits=m.head(hidden)
    if probe:
        logits.retain_grad()
    loss=F.cross_entropy(logits.flatten(0,1),data[:,1:].flatten())
    loss.backward()
    stats=estimate(hidden,logits.grad,m.head.weight.grad,len(data)) if probe else None
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    return stats

def calibrate():
    # Common machine calibration, not taken from the test set.
    m,opt=create(1)
    ts={b:[] for b in SIZES}
    for i in range(9):
        for b in SIZES if i%2==0 else SIZES[::-1]:
            t=clock()
            update(m,opt,stream[:b])
            if i>=2:
                ts[b].append(clock()-t)
    return {b:statistics.median(v) for b,v in ts.items()}

class Controller:
    def __init__(self,times):
        self.times=times
        self.energy=0.
        self.variance=0.
        self.size=16
        self.log=[]

    def observe(self,b,energy,noise):
        self.energy=.8*self.energy+energy-noise
        self.variance=.8*self.variance+b*noise
        signal=max(self.energy,1e-15)
        utility={n:n/((n*signal+self.variance)*self.times[n]) for n in SIZES}
        best=max(utility,key=utility.get)
        if utility[best]>1.03*utility[self.size]:
            self.size=best
        self.log.append([b,energy,noise,self.size])

@torch.no_grad()
def evaluate(m):
    return sum(base.loss(m,d).item() for d in holdout.split(32))/8/math.log(2)

def run(seed,mode,times):
    order=torch.randperm(len(stream),generator=torch.Generator().manual_seed(seed))
    start=clock()
    m,opt=create(seed)
    ctrl=Controller(times)
    seconds=clock()-start
    n=step=probed=0
    costs=[]
    at_tokens=at_time=None
    while at_tokens is None or at_time is None:
        start=clock()
        b=ctrl.size if mode=="adaptive" else mode
        if n<STEPS:
            b=min(b,STEPS-n)
        assert n+b<=len(stream)
        # Instrumentation for scoring only. Keep the last completed update
        # before the wall-time budget, never a later one.
        setup=clock()-start
        if seconds>SECONDS-.25 and at_time is None:
            before=copy.deepcopy(m.state_dict())
        else:
            before=None
        start=clock()
        probe=mode=="adaptive" and step%INTERVAL==0
        diag=update(m,opt,stream[order[n:n+b]],probe)
        if probe:
            ctrl.observe(b,*diag)
        prev=seconds
        seconds+=setup+clock()-start
        if seconds>SECONDS and at_time is None:
            assert before is not None
            shadow,_=create(seed)
            shadow.load_state_dict(before)
            at_time=dict(bpt=evaluate(shadow),seconds=prev,tokens=n*64,updates=step,
                         probe_tokens=probed*64)
        if probe:
            probed+=b
        costs.append([b,seconds])
        n+=b
        step+=1
        if n==STEPS:
            at_tokens=dict(bpt=evaluate(m),seconds=seconds,tokens=n*64,updates=step,
                           probe_tokens=probed*64)
    print(seed,mode,round(at_time["bpt"],4),at_time['tokens'],round(at_tokens['bpt'],4),
          round(at_tokens['seconds'],3),flush=True)
    return dict(seed=seed,mode=mode,at_time=at_time,at_tokens=at_tokens,
                probes=ctrl.log,trace=costs)

if __name__=="__main__":
    start=clock()
    times=calibrate()
    result=dict(seconds=SECONDS,times=times,calibration_seconds=clock()-start,runs=[])
    print(times,flush=True)
    for i,seed in enumerate(SEEDS):
        for mode in MODES[i:]+MODES[:i]:
            result["runs"].append(run(seed,mode,times))
            Path("budget_results.json").write_bytes((json.dumps(result)+"\n").encode())
