"""Run from the git root. See EXPERIMENT.md for pinned local checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from project import project


def run(root, k, seeds, lr, epochs, audit=False):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    path = root / "tiny.txt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed")
    student, teacher = [root / f"pythia-{m}m" for m in (14, 70)]
    def tokenize(folder):
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        return tok.encode(path.read_text(encoding="utf8"), add_special_tokens=False)
    tokens = tokenize(student)
    assert tokens == tokenize(teacher)
    # Disjoint blocks. Reserve the last eight for evaluation, without selecting on them.
    blocks = torch.tensor(tokens[:32*65] + tokens[-8*65:]).reshape(40, 65)
    ids, labels = blocks[:, :-1], blocks[:, 1:].reshape(-1)
    def load(path):
        return AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).float().eval().requires_grad_(False)
    model = load(student)
    x = model.gpt_neox(ids, use_cache=False).last_hidden_state.flatten(0, 1)
    w0 = model.embed_out.weight.detach()
    del model
    model = load(teacher)
    teacher_lp = torch.cat([model(xx, use_cache=False).logits.flatten(0, 1).log_softmax(-1)
                            for xx in ids.split(4)])
    del model
    head, index = teacher_lp.topk(k)
    head = head - head[:, :1]  # remove any teacher normalization information
    n = 32*64
    t = teacher_lp[n:].double()
    t = t.log_softmax(-1)
    def score(logits):
        lp = logits.double().log_softmax(-1)
        kl = (t.exp()*(t-lp)).sum(-1)
        nll = -lp.gather(1, labels[n:, None]).flatten()
        return dict(kl=kl.mean().item(), nll=nll.mean().item(),
                    top1=(lp.argmax(-1)==t.argmax(-1)).double().mean().item(),
                    block_kl=kl.view(-1, 64).mean(-1).tolist())
    if audit:
        # Freeze the protocol before examining the middle 64 blocks.
        validation = torch.tensor(tokens[100000:100000+64*65]).reshape(64,65)
        assert len(tokens) > 100000+64*65+8*65
        sm, tm = load(student), load(teacher)
        cached = []
        for block in validation.split(4):
            xx = block[:, :-1]
            features = sm.gpt_neox(xx, use_cache=False).last_hidden_state.flatten(0,1)
            lp = tm(xx,use_cache=False).logits.flatten(0,1).log_softmax(-1)
            cached.append((features, lp, block[:,1:].reshape(-1)))
        del sm, tm
        def evaluate(weights):
            blocks = []
            for features, lp, correct in cached:
                logs = (features @ weights.T).double().log_softmax(-1)
                truth = lp.double().log_softmax(-1)
                kl = (truth.exp() * (truth - logs)).sum(-1)
                nll = -logs.gather(1, correct[:,None]).flatten()
                agree = (logs.argmax(-1)==truth.argmax(-1)).double()
                blocks.append(torch.stack([kl,nll,agree]).view(3,-1,64).mean(-1))
            values = torch.cat(blocks,1)
            return dict(kl=values[0].mean().item(), nll=values[1].mean().item(),
                        top1=values[2].mean().item(), block_kl=values[0].tolist())
    initial = x[n:] @ w0.T
    metrics = {"initial":score(initial)}
    # Use teacher logits in double precision to check the per-position guarantee.
    true_head, true_ids = t.topk(k)
    lp, bound, steps = project(initial.double(), true_ids, true_head, 1e-11)
    diff = (t.exp()*(lp-initial.double().log_softmax(-1))).sum(-1)
    assert (diff >= bound-1e-9).all() and bound.min()>-1e-9
    metrics["teacher_assisted"] = dict(**score(lp), passes=steps,
        min_slack=(diff-bound).min().item(), mean_bound=bound.mean().item(),
        min_gain=diff.min().item())
    if audit:
        metrics = {"initial":evaluate(w0)}
    methods = ("conditional", "active") if audit else ("conditional", "zero_tail", "project", "active", "full")
    for method in methods:
        results = []
        for seed in seeds:
            rng = torch.Generator().manual_seed(seed)
            w = w0.clone().requires_grad_()
            opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.)
            for epoch in range(epochs):
                for batch in torch.randperm(n, generator=rng).split(64):
                    z = x[batch] @ w.T
                    a, idx = head[batch], index[batch]
                    if method == "conditional":
                        logp = z.gather(-1, idx).log_softmax(-1)
                        target = a.softmax(-1)
                    elif method == "zero_tail":
                        logp = z.log_softmax(-1).gather(-1, idx)
                        target = a.softmax(-1)
                    elif method == "active":
                        projected, _, _, selected = project(z.detach(), idx, a, with_active=True)
                        target = projected.masked_fill(~selected, -torch.inf).softmax(-1)
                        logp = z.masked_fill(~selected, -torch.inf).log_softmax(-1)
                        logp = logp.masked_fill(~selected, 0.)
                    else:
                        logp = z.log_softmax(-1)
                        target = (teacher_lp[batch] if method=="full" else
                                  project(z.detach(),idx,a)[0]).exp()
                    loss = -(target * logp).sum(-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            result = evaluate(w.detach()) if audit else score(x[n:] @ w.detach().T)
            results.append(dict(seed=seed, **result))
        metrics[method] = results
        print(method, [round(r["kl"],6) for r in results], flush=True)
    return dict(audit=audit, k=k, lr=lr, epochs=epochs, torch=torch.__version__, metrics=metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(".."))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0003)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("results.json"))
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    result = run(args.root, args.k, [11, 22, 33], args.lr, args.epochs, args.audit)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
