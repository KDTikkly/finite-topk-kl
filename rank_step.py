"""Sparse labels plus a context-space projection for linear + CE backward."""
import torch
import torch.nn.functional as F


def factors(prob, rank, random=False):
    n,v=prob.shape
    if not (1<=rank<=min(n,v)):
        raise ValueError("invalid rank")
    if random:
        anchors=torch.randn(n,rank-1,device=prob.device,dtype=prob.dtype)
    else:
        ids=prob.sum(0).topk(rank-1,sorted=False).indices
        anchors=prob.index_select(1,ids)
    # The constant preserves both sums, even under a rank deficient sketch.
    basis=torch.linalg.qr(torch.cat([prob.new_ones(n,1),anchors],1),mode="reduced").Q
    return basis,basis.T @ prob


def products(prob,x,w,y,rank,random=False,samples=0):
    if samples < 0 or samples > len(y) or (rank == -1 and not samples):
        raise ValueError("invalid sample count")
    if rank == -1:
        ix=torch.randperm(len(y),device=y.device)[:samples]
        res=prob.index_select(0,ix).mul_(len(y)/samples)
        dx=-w.index_select(0,y)
        dx.index_add_(0,ix,res @ w)
        dw=res.T @ x.index_select(0,ix)
        dw.index_add_(0,y,x,alpha=-1.)
        db=prob.sum(0)
        db.index_add_(0,y,-torch.ones_like(y,dtype=prob.dtype))
        return dx,dw,db
    q,c=factors(prob,rank,random)
    # Apply Q C to W, and its transpose to X, without forming Q C.
    dx=q @ (c @ w)
    if samples:
        # Sample without replacement. The residual is only formed on sampled rows.
        ix=torch.randperm(len(y),device=y.device)[:samples]
        res=prob.index_select(0,ix)-q.index_select(0,ix) @ c
        res.mul_(len(y)/samples)
        dx.index_add_(0,ix,res @ w)
    dx.sub_(w.index_select(0,y))
    dw=c.T @ (q.T @ x)
    if samples:
        dw.addmm_(res.T,x.index_select(0,ix))
    dw.index_add_(0,y,x,alpha=-1.)
    db=prob.sum(0)
    db.index_add_(0,y,-torch.ones_like(y,dtype=prob.dtype))
    return dx,dw,db


class ProjectedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,y,rank,random,samples):
        logp=F.linear(x,w,b).log_softmax(-1)
        ctx.save_for_backward(logp,x,w,y)
        ctx.samples=samples
        ctx.rank=rank
        ctx.random=random
        return F.nll_loss(logp,y)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,upstream):
        logp,x,w,y=ctx.saved_tensors
        scale=upstream/len(y)
        dx,dw,db=products(logp.exp(),x,w,y,ctx.rank,ctx.random,ctx.samples)
        return dx.mul_(scale),dw.mul_(scale),db.mul_(scale),None,None,None,None


def step(model,opt,batch,rank=0,random=False,samples=0):
    opt.zero_grad(set_to_none=True)
    inp=batch[:,:-1]
    y=batch[:,1:].flatten()
    x=F.rms_norm(model.layers(model.emb(inp)+model.pos),(model.pos.size(-1),)).flatten(0,1)
    if rank:
        loss=ProjectedCE.apply(x,model.head.weight,model.head.bias,y,rank,random,samples)
    else:
        loss=F.cross_entropy(model.head(x),y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    return loss.detach()
