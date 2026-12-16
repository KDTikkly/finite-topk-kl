"""Block-constant control variate for a linear layer's weight gradient."""
import torch
from torch import nn
import torch.nn.functional as F


def weight_grad(g, x, m, idx=None, group=32):
    n, d = g.shape
    assert n % group == 0 and 0 < m <= n
    if idx is None:
        idx = torch.randperm(n, device=g.device)[:m]
    means = g.reshape(-1, group, d).mean(1)
    sums = x.reshape(-1, group, x.shape[1]).sum(1)
    residual = g.index_select(0, idx) - means.index_select(0, idx // group)
    return torch.addmm(means.T @ sums, residual.T, x.index_select(0, idx), alpha=n/m)


class Sketch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, m):
        ctx.save_for_backward(x, w)
        ctx.m = m
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dw = weight_grad(grad.flatten(0, 1), x.flatten(0, 1), ctx.m)
        return grad @ w, dw, None


class Linear(nn.Linear):
    m = 0
    probing = False

    def forward(self, x):
        if self.m and self.training:
            # Match autocast GEMM operands. Autograd casts weight gradients back.
            dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            out = Sketch.apply(x.to(dt), self.weight.to(dt), self.m)
        else:
            out = super().forward(x)
        if self.training and self.probing:
            out.register_hook(self.capture)
        return out

    def capture(self, grad):
        g = grad.detach().flatten(0, 1)
        # Uniform subset of rows, all output features.
        a = g.index_select(0, torch.randperm(len(g),device=g.device)[:128]).float()
        self.gram = a @ a.T
        means = g.reshape(-1, 32, g.shape[-1]).float().mean(1)
        self.energy = 32 * means.square().sum() / g.float().square().sum().clamp_min(1e-30)


def allocate(layers, n):
    gram = torch.stack([l.gram for l in layers]).cpu()
    vals = torch.linalg.eigvalsh(gram).flip(-1).clamp_min(0)
    ranks = ((vals.cumsum(1) < .9 * vals.sum(1, keepdim=True)).sum(1)+1).tolist()
    energy = torch.stack([l.energy for l in layers]).tolist()
    # Compare within families, holding the number and shapes of GEMMs fixed.
    for start in range(4):
        order = sorted(range(start, len(layers), 4), key=lambda i: (ranks[i], -energy[i]))
        for k, i in enumerate(order):
            layers[i].m = n//2 if k < len(order)//2 else 0
    return dict(r90=ranks, retained=energy, rows=[l.m or n for l in layers])


def check():
    import itertools
    torch.manual_seed(31)
    x = torch.randn(8, 5, dtype=torch.double)
    g = torch.randn(8, 7, dtype=torch.double)
    estimates = [weight_grad(g, x, 2, torch.tensor(i), 4)
                 for i in itertools.combinations(range(8), 2)]
    torch.testing.assert_close(torch.stack(estimates).mean(0), g.T @ x)
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        x = torch.randn(2, 32, 16, device=device, requires_grad=True)
        w = torch.randn(48, 16, device=device, requires_grad=True)
        dy = torch.randn(2, 32, 48, device=device)
        ref = torch.autograd.grad(F.linear(x,w), (x,w), dy)
        for m in (32,64):
            grads = torch.autograd.grad(Sketch.apply(x,w,m), (x,w), dy)
            torch.testing.assert_close(grads[0],ref[0])
            if m == 64:
                torch.testing.assert_close(grads[1],ref[1],atol=2e-5,rtol=2e-5)
        layers = [Linear(16,32,bias=False).to(device) for _ in range(24)]
        for layer in layers:
            layer.probing = True
            layer.m = 1024
            z = torch.randn(16,128,16,device=device,requires_grad=True)
            layer(z).square().mean().backward()
            assert torch.isfinite(layer.weight.grad).all()
        plan = allocate(layers,2048)
        for i in range(4):
            assert sorted(plan['rows'][i::4]) == [1024]*3 + [2048]*3
        print("checked", device)
    print("28 subsets, exact input gradient and full sample passed on available devices")


if __name__ == '__main__':
    check()
