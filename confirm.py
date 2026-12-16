"""Frozen follow-up, different seeds and holdout. Run after budget.py."""
import json, math, statistics, copy
from pathlib import Path
import torch
import budget as p

# Score attention as dense; softmax, embedding, norm and data movement omitted.
# Forward + both backward matmuls for linear layers and attention.
D,T,V=p.base.D,p.base.T,p.base.V
PER_TOKEN = 6*(20*D*D + D*V + 4*T*D)
# Indicative scalar work for AdamW + clipping; not hardware counters.
PER_STEP = 18*388864
LIMIT = 98304*PER_TOKEN + 96*PER_STEP
SEEDS=(101,202,303)
MODES=(4,8,16,32,"adaptive","direction")
# No overlap with either earlier test window.
tokens=p.base.tok.encode(p.base.data[1040000:].decode()).ids
assert len(tokens)>=256*65
p.holdout=torch.tensor(tokens[:256*65]).view(256,65)

class Direction(p.Controller):
    def observe(self,b,energy,noise):
        self.energy=.8*self.energy+energy-noise
        self.variance=.8*self.variance+b*noise
        signal=max(self.energy,1e-15)
        utility={n:math.sqrt(n/(n*signal+self.variance))/self.times[n] for n in p.SIZES}
        best=max(utility,key=utility.get)
        if utility[best]>1.03*utility[self.size]:
            self.size=best
        self.log.append([b,energy,noise,self.size])

def cost(b, probe):
    return b*T*PER_TOKEN+PER_STEP+(b*T*D*V+6*D*V if probe else 0)

def run_pruned(seed, times):
    """Exact dispatch for the directional surrogate and a singleton survivor."""
    from prune import survivors
    pool=survivors(times)
    return run(seed, pool[0] if len(pool)==1 else "direction", times)

def run(seed,mode,times):
    order=torch.randperm(len(p.stream),generator=torch.Generator().manual_seed(seed))
    start=p.clock()
    m,opt=p.create(seed)
    ctrl=(Direction if mode=="direction" else p.Controller)(times)
    elapsed=p.clock()-start
    n=step=work=0
    time_row=work_row=None
    points=[]
    next_point=128
    while time_row is None or work_row is None:
        t=p.clock()
        b=ctrl.size if isinstance(mode,str) else mode
        probe=isinstance(mode,str) and step%p.INTERVAL==0
        charge=cost(b,probe)
        note=p.clock()-t
        if work_row is None and work+charge>LIMIT:
            work_row=dict(tokens=n*T,steps=step,work=work,time=elapsed,bpt=p.evaluate(m))
        before=copy.deepcopy(m.state_dict()) if time_row is None and elapsed>p.SECONDS-.25 else None
        assert n+b<=len(order)
        t=p.clock()
        diag=p.update(m,opt,p.stream[order[n:n+b]],probe)
        if probe:
            ctrl.observe(b,*diag)
        dt=p.clock()-t+note
        if time_row is None and elapsed+dt>p.SECONDS:
            assert before is not None
            shadow,_=p.create(seed)
            shadow.load_state_dict(before)
            time_row=dict(tokens=n*T,steps=step,work=work,time=elapsed,bpt=p.evaluate(shadow))
        elapsed+=dt
        work+=charge
        n+=b
        step+=1
        if n>=next_point and n<=1536:
            with torch.no_grad():
                score=p.base.loss(m,p.holdout[:32]).item()/math.log(2)
            points.append([n*T,step,work,elapsed,score])
            next_point+=128
    print(seed,mode,round(time_row["bpt"],4),round(work_row["bpt"],4),flush=True)
    return dict(seed=seed,mode=mode,wall=time_row,compute=work_row,probes=ctrl.log,curve=points)

if __name__=="__main__":
    # Reuse the machine calibration from the first experiment.
    meta=json.loads(Path("budget_results.json").read_text())
    times={int(k):v for k,v in meta["times"].items()}
    m,opt=p.create(42)
    for b in p.SIZES:
        p.update(m,opt,p.stream[:b],True)
    result=dict(limit=LIMIT,seconds=p.SECONDS,times=times,runs=[])
    for i,seed in enumerate(SEEDS):
        # Rotate by two positions on each seed.
        for mode in MODES[2*i:]+MODES[:2*i]:
            result["runs"].append(run(seed,mode,times))
            Path("confirm_results.json").write_bytes((json.dumps(result)+"\n").encode())
