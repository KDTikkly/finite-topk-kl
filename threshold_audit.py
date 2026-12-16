"""Post hoc sensitivity check on two archived phases. No training."""
import json
from pathlib import Path
from statistics import mean


def crossing(history, target, consecutive):
    streak = 0
    for step, seconds, loss in history:
        streak = streak + 1 if loss <= target else 0
        if streak == consecutive:
            return seconds
    return None


def audit():
    h = {}
    for filename in ('support_results.json', 'replica_results.json'):
        for row in json.loads(Path(filename).read_text())['runs']:
            key = row['seed'], row['mode']
            assert key not in h
            h[key] = row['history']
            assert [j for j,t,y in h[key]] == list(range(0,241,10))
    for modes in [('dense','value'), ('simple','value')]:
        seeds = sorted(s for s,m in h if m == modes[0])
        assert len(seeds) == (21 if modes[0]=='dense' else 12)
        print(modes,'n',len(seeds),'target streak hits pairs mean seconds on common successes, % time saved')
        for target in (7.50,7.40,7.35,7.30,7.25,7.20,7.15,7.10):
            for streak in (1,2):
                pairs = [[crossing(h[s,m],target,streak) for m in modes] for s in seeds]
                valid = [p for p in pairs if None not in p]
                hits = [sum(t is not None for t in arm) for arm in zip(*pairs)]
                if valid:
                    a,b = map(mean,zip(*valid))
                    print(target,streak,hits,len(valid),round(a,5),round(b,5),round(100*(1-b/a),2))
                else:
                    print(target,streak,hits,0)


if __name__ == '__main__':
    audit()
