"""Eliminate dominated choices under a fixed time table before any gradient probe."""
import json
import math
from pathlib import Path


def survivors(times, gamma=0.5, uncertainty=0.0):
    """Protect against independent relative timing errors up to uncertainty."""
    if not times or not 0 < gamma <= 1 or not 0 <= uncertainty < 1:
        raise ValueError("invalid configuration")
    if any(b<=0 or not (0<t<math.inf) for b,t in times.items()):
        raise ValueError("invalid batch size or time")
    return [b for b in sorted(times) if not any(
        a!=b and ta*(1+uncertainty)*max(1., (b/a)**gamma) < times[b]*(1-uncertainty)
        for a,ta in times.items())]


if __name__ == "__main__":
    d=json.loads(Path("budget_results.json").read_text())
    times={int(k):v for k,v in d["times"].items()}
    for gamma in [0.5,1.]:
        for err in [0.,.02,.05,.10]:
            pool=survivors(times,gamma,err)
            print(gamma,err,pool)
            for noise in [0.]+[10.**n for n in range(-10,15)]:
                def score(b):
                    return (b/(b+noise))**gamma/times[b]
                assert max(map(score,pool))==max(map(score,times))
    pool=survivors(times)
    if len(pool)==1:
        # The pruned algorithm calls the fixed training path directly.
        chosen=pool[0]
        print("Skip probes and dispatch fixed batch",chosen)
        result=json.loads(Path("confirm_results.json").read_text())
        from statistics import mean
        for key in ("compute","wall"):
            print(key,mean(r[key]["bpt"] for r in result["runs"] if r["mode"]==chosen))
    else:
        print("Keep online probes for",pool)
