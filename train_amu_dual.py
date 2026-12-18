#!/usr/bin/env python3
"""训练单一双头模型（51→256→256→{policy:3, value:1}）。

- 策略头：按源平衡采样的 (x, p) —— αμ 均衡 π / br 动作 one-hot / DAgger 重标注
- 价值头：(x, z) —— z = v9 的 maxQ（356 版 αμ 真正用的叶子），
  另加大量随机游走状态（只有 z）覆盖价值函数的输入空间。

用法：
  python train_amu_dual.py --data 'logs/league/lg_self_*_q.jsonl' ... --out amu_dual_v3.json
"""
import argparse
import glob
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", nargs="+", default=["logs/league/lg_*.jsonl"])
p.add_argument("--out", default="amu_dual_v3.json")
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--in-dim", type=int, default=51)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=8e-4)
p.add_argument("--value-weight", type=float, default=1.0)
p.add_argument("--rand-weight", type=float, default=1.0)
p.add_argument("--smooth", type=float, default=0.01)
p.add_argument("--mix", default="self=0.4,cycle=0.3,ai=0.2,dagger=0.1")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)


def load(patterns):
    xs, ps, zs, srcs = [], [], [], []
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    if not files:
        raise SystemExit(f"no files for {patterns}")
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                xs.append(d["x"])
                ps.append(d.get("p", [0.0, 0.0, 0.0]))
                zs.append(d.get("z", 0.0))
                srcs.append(d.get("src", "self"))
    return (np.asarray(xs, dtype=np.float32), np.asarray(ps, dtype=np.float32),
            np.asarray(zs, dtype=np.float32), np.asarray(srcs))


X, P, Z, S = load(args.data)
has_p = P.sum(1) > 0
print(f"samples {len(X)}  dim {X.shape[1]}  z mean {Z.mean():+.3f} 有策略标签 {has_p.mean():.1%}")
uniq, cnt = np.unique(S, return_counts=True)
print("源分布: " + ", ".join(f"{u}={c}" for u, c in zip(uniq, cnt)))

mix = {}
for kv in args.mix.split(","):
    k, v = kv.split("=")
    mix[k] = float(v)
tot = sum(mix.values())
mix = {k: v / tot for k, v in mix.items()}
src_idx = {k: np.where(S == k)[0] for k in mix if mix[k] > 0 and (S == k).sum() > 0}
src_keys = [k for k in mix if k in src_idx]
sp = np.array([mix[k] for k in src_keys], dtype=np.float64)
sp /= sp.sum()
print("策略采样配比: " + ", ".join(f"{k}={v:.0%}" for k, v in zip(src_keys, sp)))

rand_idx = np.where(S == 'rand')[0] if 'rand' in set(uniq) else np.array([], dtype=np.int64)
print(f"价值专用随机状态: {len(rand_idx)}")


def sample_balanced(n):
    which = np.random.choice(len(src_keys), size=n, p=sp)
    out = np.empty(n, dtype=np.int64)
    for i, w in enumerate(which):
        pool = src_idx[src_keys[w]]
        out[i] = pool[np.random.randint(len(pool))]
    return out


tr_parts, va_parts = [], []
for k in src_idx:
    idx = src_idx[k].copy()
    np.random.shuffle(idx)
    cut = max(1, int(len(idx) * 0.05))
    va_parts.append(idx[:cut])
    tr_parts.append(idx[cut:])
if len(rand_idx):
    idx = rand_idx.copy()
    np.random.shuffle(idx)
    cut = max(2000, int(len(idx) * 0.05))
    va_parts.append(idx[:cut])
    tr_parts.append(idx[cut:])
va = np.concatenate(va_parts)
Xv = torch.from_numpy(X[va]); Pv = torch.from_numpy(P[va]); Zv = torch.from_numpy(Z[va]); Sv = S[va]
print("验证集: " + ", ".join(f"{k}={int((Sv == k).sum())}" for k in np.unique(Sv)))


class Dual(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(args.in_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.p = nn.Linear(h, 3)
        self.v = nn.Linear(h, 1)

    def forward(self, x):
        z = self.f(x)
        return self.p(z), self.v(z).squeeze(-1)


net = Dual(args.hidden)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
Xall = torch.from_numpy(X); Pall = torch.from_numpy(P); Zall = torch.from_numpy(Z)
Pmask = torch.from_numpy(has_p)


def policy_loss(logits, target):
    t = target * (1 - args.smooth) + args.smooth / 3
    return -(t * F.log_softmax(logits, dim=1)).sum(1).mean()


def evaluate():
    net.eval()
    with torch.no_grad():
        logits, v = net(Xv)
        m = Pv.sum(1) > 0
        pl = policy_loss(logits[m], Pv[m]).item() if m.any() else 0.0
        vl = F.mse_loss(v, Zv).item()
        acc = (logits[m].argmax(1) == Pv[m].argmax(1)).float().mean().item() if m.any() else 0.0
        per = {}
        for k in np.unique(Sv):
            mk = torch.from_numpy(Sv == k)
            mp = mk & m
            per[k] = (policy_loss(logits[mp], Pv[mp]).item() if mp.any() else float('nan'),
                      F.mse_loss(v[mk], Zv[mk]).item(), int(mk.sum()))
    net.train()
    return pl, vl, acc, per


steps = max(1, int(len(np.concatenate(tr_parts)) / args.batch))
best = (1e9, None)
print(f"每 epoch {steps} 步（平衡采样 + 随机状态价值采样）")
for ep in range(1, args.epochs + 1):
    tp = tv = 0.0
    for _ in range(steps):
        idx = torch.from_numpy(sample_balanced(args.batch))
        logits, v = net(Xall[idx])
        pm = Pmask[idx]
        lp = policy_loss(logits[pm], Pall[idx][pm]) if pm.any() else torch.zeros((), requires_grad=True)
        lv = F.mse_loss(v, Zall[idx])
        if len(rand_idx):
            ridx = torch.from_numpy(rand_idx[np.random.randint(len(rand_idx), size=args.batch)])
            _, vr = net(Xall[ridx])
            lv = (lv + args.rand_weight * F.mse_loss(vr, Zall[ridx])) / (1 + args.rand_weight)
        opt.zero_grad()
        (lp + args.value_weight * lv).backward()
        opt.step()
        tp += lp.item(); tv += lv.item()
    if ep % 2 == 0 or ep == 1:
        pl, vl, acc, per = evaluate()
        detail = "  ".join(f"{k}:{a:.3f}/{b:.3f}" for k, (a, b, m) in per.items())
        print(f"ep {ep:3d}  train p {tp/steps:.4f} v {tv/steps:.4f}  val p {pl:.4f} v {vl:.4f} acc {acc:.3f}  [{detail}]")
        score = pl + args.value_weight * vl
        if score < best[0]:
            best = (score, {k: v.detach().clone() for k, v in net.state_dict().items()})

net.load_state_dict(best[1])
pl, vl, acc, per = evaluate()
print(f"\nbest val: policy {pl:.4f}  value {vl:.4f}  argmax acc {acc:.3f}")
for k, (a, b, m) in per.items():
    print(f"  {k:7s} p {a:.3f}  v {b:.3f}  n={m}")

sd = {k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()}
out = {
    "hidden": args.hidden, "inDim": args.in_dim,
    "W1": sd["f.0.weight"].reshape(-1).tolist(), "b1": sd["f.0.bias"].tolist(),
    "W2": sd["f.2.weight"].reshape(-1).tolist(), "b2": sd["f.2.bias"].tolist(),
    "WP": sd["p.weight"].reshape(-1).tolist(), "bP": sd["p.bias"].tolist(),
    "WV": sd["v.weight"].reshape(-1).tolist(), "bV": sd["v.bias"].tolist(),
    "meta": {"samples": int(len(X)), "val_policy": pl, "val_value": vl, "val_acc": acc,
             "epochs": args.epochs, "mix": mix, "sources": {k: int(v) for k, v in zip(uniq, cnt)}},
}
json.dump(out, open(args.out, "w"))
print(f"导出 {args.out}")
