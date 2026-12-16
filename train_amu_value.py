#!/usr/bin/env python3
"""训练 αμ 的价值头（51→192→192→1），导出给 Node 探针使用。

用法：
  python train_amu_value.py --data 'logs/amu_val_*.jsonl' --out amu_value_v1.json --epochs 40
"""
import argparse
import glob
import json
import math

import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", default="logs/amu_val_*.jsonl")
p.add_argument("--out", default="amu_value_v1.json")
p.add_argument("--hidden", type=int, default=192)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)


def load(pattern):
    xs, zs = [], []
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files for {pattern}")
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                xs.append(d["x"])
                zs.append(d["z"])
    return np.asarray(xs, dtype=np.float32), np.asarray(zs, dtype=np.float32)


X, Z = load(args.data)
print(f"samples {len(X)}  dim {X.shape[1]}  z: mean {Z.mean():.3f}, pos {(Z>0).mean():.2%}, neg {(Z<0).mean():.2%}")
n = len(X)
idx = np.random.permutation(n)
split = int(n * 0.95)
tr, va = idx[:split], idx[split:]
Xt, Zt = torch.from_numpy(X[tr]), torch.from_numpy(Z[tr])
Xv, Zv = torch.from_numpy(X[va]), torch.from_numpy(Z[va])


class Net(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(51, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 1),
        )

    def forward(self, x):
        return torch.tanh(self.f(x)).squeeze(-1)


net = Net(args.hidden)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
lossf = nn.MSELoss()


def evaluate():
    net.eval()
    with torch.no_grad():
        pred = net(Xv)
        mse = lossf(pred, Zv).item()
        mae = (pred - Zv).abs().mean().item()
        # 校准：按预测值分桶看真实均值
        buckets = []
        for lo in (-1.0, -0.5, 0.0, 0.5):
            m = (pred >= lo) & (pred < lo + 0.5)
            if m.sum() > 0:
                buckets.append((lo, float(pred[m].mean()), float(Zv[m].mean()), int(m.sum())))
        corr = float(np.corrcoef(pred.numpy(), Zv.numpy())[0, 1]) if len(Xv) > 2 else 0.0
    net.train()
    return mse, mae, corr, buckets


best = (1e9, None)
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(Xt))
    tot = 0.0
    for i in range(0, len(Xt), args.batch):
        b = perm[i:i + args.batch]
        opt.zero_grad()
        loss = lossf(net(Xt[b]), Zt[b])
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    if ep % 5 == 0 or ep == 1:
        mse, mae, corr, buckets = evaluate()
        print(f"ep {ep:3d}  train {tot/len(Xt):.4f}  val mse {mse:.4f}  mae {mae:.4f}  corr {corr:.3f}")
        if mse < best[0]:
            best = (mse, {k: v.detach().clone() for k, v in net.state_dict().items()})

net.load_state_dict(best[1])
mse, mae, corr, buckets = evaluate()
print(f"\nbest val mse {mse:.4f}  mae {mae:.4f}  corr {corr:.3f}")
print("校准（预测桶 → 实际均值, 样本数）:")
for lo, pm, zm, cnt in buckets:
    print(f"  pred∈[{lo:+.1f},{lo+0.5:+.1f})  mean_pred {pm:+.3f}  mean_z {zm:+.3f}  n={cnt}")

sd = {k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()}
out = {
    "hidden": args.hidden,
    "W1": sd["f.0.weight"].reshape(-1).tolist(),
    "b1": sd["f.0.bias"].tolist(),
    "W2": sd["f.2.weight"].reshape(-1).tolist(),
    "b2": sd["f.2.bias"].tolist(),
    "W3": sd["f.4.weight"].reshape(-1).tolist(),
    "b3": sd["f.4.bias"].tolist(),
    "meta": {"samples": len(X), "val_mse": mse, "val_mae": mae, "val_corr": corr,
             "epochs": args.epochs, "hidden": args.hidden},
}
json.dump(out, open(args.out, "w"))
print(f"\n导出 {args.out}  ({sum(len(v) for k, v in out.items() if isinstance(v, list))} 个数)")
