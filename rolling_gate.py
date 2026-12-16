"""Forecast odd prefix gradients from even anchors. No validation feedback."""
from collections import deque
import numpy as np
import torch


class Gate:
    def __init__(self, penalty=.35):
        self.penalty=penalty
        self.weights=np.array([.1,0.,0.])
        self.window=deque(maxlen=16)
        self.pending=[]
        self.history=deque(maxlen=3)
        self.log=[]
        self.enabled=False

    def skip(self,j):
        return self.enabled and j%2==1 and j%10!=9

    def predict(self):
        assert len(self.history)==3
        a,b,c=map(float,self.weights)
        x,y,z=self.history
        pred=torch._foreach_mul(x,a)
        torch._foreach_add_(pred,y,alpha=b)
        torch._foreach_add_(pred,z,alpha=c)
        return pred

    def observe(self,j,grads):
        if j%2==0:
            # Separate storage since clip_grad_norm_ mutates grads in place.
            self.history.appendleft(torch._foreach_mul(grads,1.))
        elif len(self.history)==3:
            # Sample one coordinate per 256, changing the offset across audits.
            k=(73*j//2)%256
            v=torch.stack([torch.cat([p.view(-1)[k::256] for p in group])
                           for group in (*self.history,grads)])
            self.pending.append((j,v@v.T))

    def update(self,j):
        if not self.pending:
            return
        matrices=torch.stack([v for _,v in self.pending]).cpu().double().numpy()
        self.ingest(j,[step for step,_ in self.pending],matrices)
        self.pending.clear()

    def ingest(self,j,steps,matrices):
        # Score predictions with the coefficients fixed BEFORE these audits.
        u=np.r_[self.weights,-1.]
        for t,m in zip(steps,matrices):
            assert t<j and t%2 and np.isfinite(m).all()
            m=m/max(m[3,3],1e-24)
            self.window.append((t,m,float(u@m@u)))
        e=np.array([x[2] for x in self.window])
        avg=np.mean([x[1] for x in self.window],axis=0)
        a=avg[:3,:3]+.05*np.eye(3)
        self.weights=np.linalg.solve(a,avg[:3,3])
        self.weights/=max(1.,np.linalg.norm(self.weights)/.3)
        mu=float(e.mean())
        vol=float(e.std(ddof=1)) if len(e)>1 else 0.
        self.enabled=bool(j>=40 and len(e)==16 and mu+self.penalty*vol<1.)
        self.log.append(dict(after=j,audits=steps,errors=e[-len(steps):].tolist(),
                             mean=mu,vol=vol,weights=self.weights.tolist(),enabled=self.enabled))


def check():
    for dev in ['cpu','cuda']:
        g=Gate()
        vec=torch.randn(4096,device=dev)
        for j in range(1,81):
            if g.skip(j):
                assert j>40 and j%10!=9
                torch.testing.assert_close(g.predict()[0],vec*float(g.weights.sum()))
            else:
                x=vec.clone()
                g.observe(j,[x])
                x.zero_()
            if j%10==0:
                g.update(j)
        assert g.enabled and len(g.log[-1]['audits'])==1
        for t in range(90,261,10):
            g.ingest(t,[t-1],np.array([np.eye(4)]))
        assert not g.enabled
        print(dev,'passed causal anchor, cache, gate and audit checks')


if __name__=='__main__':
    check()
