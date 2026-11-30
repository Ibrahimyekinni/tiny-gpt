"""
tiny_gpt.py: a small GPT-style character-level language model in PyTorch, written to be read.

Usage:
    pip install -r requirements.txt
    python tiny_gpt.py --data data/input.txt

Any plain-text file of about 1 MB or more works. Runs on CPU or a single GPU.
Two runs with the same --seed on the same device produce identical weights.

What it covers, and where:
  seeds and deterministic algorithms ........ set_determinism()
  train/validation split with no overlap ..... load_data()
  batching ................................... get_batch()
  causal self-attention, pre-LN blocks ....... CausalSelfAttention, Block
  weight tying, initialization ............... TinyGPT.__init__
  AdamW, weight-decay groups, warmup+cosine .. make_optimizer(), lr_at()
  bf16 mixed precision on GPU ................ train()
  gradient clipping .......................... train()
  eval mode and no_grad ...................... estimate_loss()
  checkpointing .............................. save()
  temperature and top-k sampling ............. TinyGPT.generate()
"""
import argparse
import math
import os
import random
import time

# Must be set before CUDA initializes for deterministic cuBLAS matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F


def set_determinism(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_data(path, val_frac):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n_train = int(len(data) * (1 - val_frac))
    # Split by position, not at random: random character windows would overlap
    # between train and validation and leak.
    return data[:n_train], data[n_train:], chars


def get_batch(data, block, batch, device, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block] for i in ix])  # targets = inputs shifted by one
    return x.to(device), y.to(device)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)       # one matmul for Q, K and V
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        # softmax(QK^T / sqrt(d)) V with a causal mask
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # transpose makes it non-contiguous
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # pre-LN: normalize, sublayer, add back
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab, block, dim, layers, heads, dropout):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(block, dim)       # learned absolute positions
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight        # weight tying: input and output embeddings shared
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok(idx) + self.pos(pos))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # cross_entropy takes raw logits; it applies log_softmax internally (stable)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0, top_k=None, gen=None):
        for _ in range(n):
            ctx = idx[:, -self.block:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # temperature
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))  # top-k
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def make_optimizer(model, lr, wd):
    # Weight decay on matrices only; not on biases or LayerNorm parameters.
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def lr_at(step, max_lr, warmup, total):
    if step < warmup:
        return max_lr * (step + 1) / warmup                     # linear warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * max_lr + 0.9 * max_lr * 0.5 * (1 + math.cos(math.pi * progress))  # cosine to 10%


@torch.no_grad()
def estimate_loss(model, train, val, args, device, iters=20):
    model.eval()                                   # dropout off
    out = {}
    for name, data in (("train", train), ("val", val)):
        gen = torch.Generator().manual_seed(0)     # same eval batches every time
        losses = [model(*get_batch(data, args.block, args.batch, device, gen))[1].item()
                  for _ in range(iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def save(path, model, opt, step, chars, args):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "chars": chars, "args": vars(args)}, path)


def train(args):
    set_determinism(args.seed)
    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    train_data, val_data, chars = load_data(args.data, args.val_frac)
    model = TinyGPT(len(chars), args.block, args.dim, args.layers, args.heads, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} vocab={len(chars)} params={n_params/1e6:.2f}M "
          f"train_chars={len(train_data):,} val_chars={len(val_data):,}")
    print(f"loss at uniform guessing = ln(vocab) = {math.log(len(chars)):.3f}")

    opt = make_optimizer(model, args.lr, args.wd)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for step in range(args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        if step % args.eval_every == 0:
            l = estimate_loss(model, train_data, val_data, args, device)
            print(f"step {step:5d} | train {l['train']:.4f} | val {l['val']:.4f} | "
                  f"lr {opt.param_groups[0]['lr']:.2e} | {time.time()-t0:.0f}s", flush=True)
        if step == args.steps:
            break
        x, y = get_batch(train_data, args.block, args.batch, device, gen)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    save(args.out, model, opt, args.steps, chars, args)
    print(f"saved {args.out}")

    stoi = {c: i for i, c in enumerate(chars)}
    start = torch.tensor([[stoi.get("\n", 0)]], device=device)
    for temp in (0.5, 1.0):
        sample = model.eval().generate(start, 300, temperature=temp, top_k=args.top_k,
                                       gen=torch.Generator(device=device).manual_seed(args.seed))
        print(f"\n--- sample, temperature {temp}, top-k {args.top_k} ---")
        print("".join(chars[i] for i in sample[0].tolist()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train a small character-level GPT.")
    p.add_argument("--data", required=True, help="path to a plain-text training file")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=128, help="context length in characters")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="tiny_gpt.pt")
    train(p.parse_args())
