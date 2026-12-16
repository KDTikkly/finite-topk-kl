"""Restrict cheap actions to contexts near dense calibration trajectories."""
from value_policy import Policy


class Support(Policy):
    def __init__(self,records):
        super().__init__(records)
        self.bounds={}
        for j in range(0,240,10):
            v=[r['last'] for r in records if r['j']==j]
            self.bounds[j]=(min(v)-.025,max(v)+.025)

    def choose(self,j,last):
        act,score=super().choose(j,last)
        lo,hi=self.bounds[j]
        # No loss available before the initial block.
        return (act if j and lo<=last<=hi else 'dense'),score


if __name__=='__main__':
    from value_report import report
    report('support_results.json',Support)
