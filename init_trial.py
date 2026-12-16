"""Small CPU experiment. Run with Python 3.12 / torch 2.8.0 from the repo."""
import sys
import hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

D, B, T, N = 96, 16, 64, 256
SEEDS = (11, 22, 33)
CHECKS = (0, 8, 16, 32, 64, 96, 128, 192, 256)
MODES = ("standard", "flat", "unigram", "pair")
followup = '--shift' in sys.argv
if followup:
    MODES = ('unigram', 'shift', 'rope', 'rope_shift')
bpe = '--bpe' in sys.argv
matched = '--matched' in sys.argv
if matched or bpe:
    N = 192
    MODES = ("rope","rope_shift")
torch.set_num_threads(4)
data = Path("../tiny.txt").read_bytes()
assert hashlib.sha256(data).hexdigest() == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
alphabet = sorted(set(data))
V = len(alphabet)
ids = torch.tensor([alphabet.index(c) for c in data])
train = ids[:N*B*(T+1)].view(-1,T+1)
test = ids[-256*(T+1):].view(-1,T+1)
if matched:
    test = ids[900000:900000+256*(T+1)].view(-1,T+1)
elif followup:
    test = ids[500000:500000+256*(T+1)].view(-1,T+1)
assert len(data) > (N*B+256)*(T+1) and V <= D

if bpe:
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=1024, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([data[:800000].decode()],trainer=trainer)
    V = tok.get_vocab_size()
    tokens = tok.encode(data[:800000].decode()).ids
    hold = tok.encode(data[900000:].decode()).ids
    print("BPE train and holdout pool",len(tokens),len(hold),V,flush=True)
    assert len(tokens)>=N*B*(T+1) and len(hold)>=256*(T+1)
    train = torch.tensor(tokens[:N*B*(T+1)]).view(-1,T+1)
    test = torch.tensor(hold[:256*(T+1)]).view(-1,T+1)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = self.rope = False
        angle = torch.arange(T)[:,None] * (10000 ** (-torch.arange(0,D//4,2)/float(D//4)))
        self.register_buffer("cs",angle.cos(),persistent=False)
        self.register_buffer("sn",angle.sin(),persistent=False)
        self.qkv = nn.Linear(D,3*D,bias=False)
        self.out = nn.Linear(D,D,bias=False)
        self.ff = nn.Sequential(nn.Linear(D,3*D),nn.GELU(),nn.Linear(3*D,D))

    def forward(self,x):
        n,t,d = x.shape
        q,k,v = self.qkv(F.rms_norm(x,(D,))).view(n,t,3,4,D//4).permute(2,0,3,1,4)
        if self.rope:
            def rotate(z):
                l,r = z.chunk(2,-1)
                c,s = self.cs[:t],self.sn[:t]
                return torch.cat([l*c-r*s,l*s+r*c],-1)
            q,k = rotate(q),rotate(k)
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(a.transpose(1,2).reshape(n,t,d))
        u = F.rms_norm(x,(D,))
        if self.shift:
            cur,prev = u.split([D*2//3,D//3],-1)
            u = torch.cat([cur,F.pad(prev[:,:-1],(0,0,1,0))],-1)
        return x + self.ff(u)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V,D)
        self.pos = nn.Parameter(torch.zeros(T,D))
        self.layers = nn.Sequential(Block(),Block())
        self.head = nn.Linear(D,V)

    def forward(self,x):
        return self.head(F.rms_norm(self.layers(self.emb(x)+self.pos),(D,)))

    @torch.no_grad()
    def setup(self,mode):
        if bpe or matched:
            for layer in self.layers:
                layer.shift = "shift" in mode
                layer.rope = True
            return
        if mode=="standard":
            return
        basis = torch.linalg.qr(self.emb.weight.T).Q.T * math.sqrt(D)
        self.emb.weight.copy_(basis)
        for layer in self.layers:
            layer.shift = 'shift' in mode
            layer.rope = 'rope' in mode
            layer.out.weight.zero_()
            layer.ff[-1].weight.zero_()
            layer.ff[-1].bias.zero_()
        self.head.weight.zero_()
        self.head.bias.zero_()
        if mode=="flat":
            return
        # Count exactly the same input-target pairs as the optimizer sees.
        ix = train[:,:-1]*V + train[:,1:]
        c = torch.bincount(ix.flatten(), minlength=V*V).view(V,V).double()
        prior = (c.sum(0)+1)/(c.sum()+V)
        self.head.bias.copy_(prior.log())
        if mode in ("unigram","shift","rope","rope_shift"):
            return
        assert mode=="pair"
        p = (c+32*prior)/(c.sum(1,keepdim=True)+32)
        residual = p.log()-prior.log()
        residual -= residual.mean(1,keepdim=True)
        self.head.weight.copy_(residual.T.float() @ basis / D)
        pred = self(torch.arange(V).view(V,1)).softmax(-1)[:,0]
        assert (pred-p).abs().max()<2e-6

def loss(m, batch):
    return F.cross_entropy(m(batch[:,:-1]).flatten(0,1),batch[:,1:].flatten())

@torch.no_grad()
def score(m):
    return sum(loss(m,b).item() for b in test.split(32))/8/math.log(2)

def run(seed,mode):
    torch.manual_seed(seed)
    order = torch.randperm(len(train),generator=torch.Generator().manual_seed(seed))
    start = time.perf_counter()
    m = Model()
    m.setup(mode)
    opt = torch.optim.AdamW(m.parameters(),lr=0.002,betas=(0.9,0.95))
    elapsed = time.perf_counter()-start
    rows = [[0,elapsed,score(m)]]
    for step,b in enumerate(order.split(B),1):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss(m,train[b]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        elapsed += time.perf_counter()-start
        if step in CHECKS:
            rows.append([step,elapsed,score(m)])
    print(seed,mode,round(elapsed,2),[round(x[2],3) for x in rows],flush=True)
    return dict(seed=seed,mode=mode,trace=rows)

if __name__=="__main__":
    warm = Model()
    optim = torch.optim.AdamW(warm.parameters())
    loss(warm,train[:B]).backward()
    optim.step()
    print("parameters",sum(p.numel() for p in warm.parameters()),flush=True)
    results=[]
    for i,seed in enumerate(SEEDS):
        for mode in MODES[i%len(MODES):]+MODES[:i%len(MODES)]:
            results.append(run(seed,mode))
            Path("matched_results.json" if matched else "bpe_results.json" if bpe else "shift_results.json" if followup else "init_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
