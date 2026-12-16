"""Kernel forecast of probe improvement per second, using training context only."""
import json
import math
import time
from pathlib import Path
from statistics import median
import torch

ACTIONS=('dense','forecast','freeze')
MODES=('dense','value','freeze','forecast')
SEEDS=range(1011,1019)


class Policy:
    def __init__(self,records):
        self.rows=records
        self.cost={a:median(r['arms'][a]['seconds'] for r in records) for a in ACTIONS}

    def choose(self,j,last):
        # Normalize after subtracting the maximum log weight for stability.
        logs=[-.5*(((r['j']-j)/20)**2+((r['last']-last)/.22)**2) for r in self.rows]
        high=max(logs)
        w=[math.exp(x-high) for x in logs]
        total=sum(w)
        w=[x/total for x in w]
        neff=1/sum(x*x for x in w)
        rates={a:[r['arms'][a]['gain']/self.cost[a] for r in self.rows] for a in ACTIONS}
        score={}
        for a in ACTIONS:
            gap=[x-y for x,y in zip(rates[a],rates['dense'])]
            delta=sum(x*y for x,y in zip(w,gap))
            spread=math.sqrt(sum(x*(y-delta)**2 for x,y in zip(w,gap)))
            score[a]=sum(x*y for x,y in zip(w,rates[a]))-.35*spread/math.sqrt(neff)
        return max(score,key=score.get),score


def benchmark(setup,block,b,controller=Policy,modes=MODES,seeds=SEEDS,path="value_results.json"):
    records=json.loads(Path('value_cal.json').read_text())['records']
    assert len(records)==72
    policy=controller(records)
    original=Policy(records)
    doc=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cost=policy.cost,runs=[])
    print('costs',policy.cost,flush=True)
    for i,seed in enumerate(seeds):
        k=i%len(modes)
        for mode in modes[k:]+modes[:k]:
            model,opt,prefix,batches=setup(seed)
            history=[[0,0.,b.evaluate(model)]]
            last=math.log2(b.V)
            trace=[]
            elapsed=0.
            torch.cuda.reset_peak_memory_stats()
            for j in range(0,240,10):
                torch.cuda.synchronize()
                start=time.perf_counter()
                act,score=policy.choose(j,last) if mode=='value' else (mode,None)
                if mode=='simple':
                    lo,hi=policy.bounds[j]
                    act='freeze' if j and lo<=last<=hi else 'dense'
                if mode=='original':
                    act,score=original.choose(j,last)
                last=block(model,opt,prefix,batches[j:j+10],act)
                trace.append(dict(action=act,score=score,train=last))
                torch.cuda.synchronize()
                elapsed+=time.perf_counter()-start
                history.append([j+10,elapsed,b.evaluate(model)])
            result=dict(seed=seed,mode=mode,history=history,trace=trace,
                        peak=torch.cuda.max_memory_allocated()/2**20,tps=240*b.N/elapsed)
            print(seed,mode,round(result['tps']),history[-1],
                  ''.join({'dense':'D','forecast':'P','freeze':'F'}[r['action']] for r in trace),flush=True)
            doc['runs'].append(result)
            Path(path).write_bytes((json.dumps(doc,indent=2)+'\n').encode())
            del model,opt,prefix,batches
