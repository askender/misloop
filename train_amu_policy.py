#!/usr/bin/env python3
"""训练 αμ 的 policy 头（51→192→192→3），导出给 Node 探针使用。

用法：
  python train_amu_policy.py --data 'logs/amu_pol_*.jsonl' --out amu_policy_v1.json --epochs 40
"""
import argparse
import glob
import json

import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", default="logs/amu_pol_*.jsonl")
p.add_argument("--out", default="amu_policy_v1.json")
p.add_argument("--hidden", type=int, default=192)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)


def load(pattern):
    xs, ps = [], []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                xs.append(d["x"])
                ps.append(d["p"])
    return np.asarray(xs, dtype=np.float32), np.asarray(ps, dtype=np.float32)


X, P = load(args.data)
print(f"samples {len(X)}  dim {X.shape[1]}  π 均值 {P.mean(0)}")
# 只保留有信息量的样本（π 不是均匀/退化的）
n = len(X)
idx = np.random.permutation(n)
split = int(n * 0.95)
tr, va = idx[:split], idx[split:]
Xt, Pt = torch.from_numpy(X[tr]), torch.from_numpy(P[tr])
Xv, Pv = torch.from_numpy(X[va]), torch.from_numpy(P[va])


class Net(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(51, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 3))

    def forward(self, x):
        return self.f(x)


net = Net(args.hidden)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
lossf = nn.KLDivLoss(reduction="batchmean")


def evaluate():
    net.eval()
    with torch.no_grad():
        logp = torch.log_softmax(net(Xv), dim=1)
        loss = lossf(logp, Pv).item()
        pred = logp.exp().argmax(1)
        tgt = Pv.argmax(1)
        acc = (pred == tgt).float().mean().item()
        # 动作分布
        share = np.bincount(pred.numpy(), minlength=3) / len(pred)
    net.train()
    return loss, acc, share


best = (1e9, None)
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(Xt))
    tot = 0.0
    for i in range(0, len(Xt), args.batch):
        b = perm[i:i + args.batch]
        opt.zero_grad()
        loss = lossf(torch.log_softmax(net(Xt[b]), dim=1), Pt[b])
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    if ep % 5 == 0 or ep == 1:
        vl, acc, share = evaluate()
        print(f"ep {ep:3d}  train KL {tot/len(Xt):.4f}  val KL {vl:.4f}  argmax 一致率 {acc:.3f}  pred 分布 {share.round(3)}")
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in net.state_dict().items()})

net.load_state_dict(best[1])
vl, acc, share = evaluate()
print(f"\nbest val KL {vl:.4f}  argmax 一致率 {acc:.3f}  pred 分布 {share.round(3)}")

sd = {k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()}
out = {
    "hidden": args.hidden,
    "W1": sd["f.0.weight"].reshape(-1).tolist(), "b1": sd["f.0.bias"].tolist(),
    "W2": sd["f.2.weight"].reshape(-1).tolist(), "b2": sd["f.2.bias"].tolist(),
    "W3": sd["f.4.weight"].reshape(-1).tolist(), "b3": sd["f.4.bias"].tolist(),
    "meta": {"samples": len(X), "val_kl": vl, "argmax_acc": acc, "epochs": args.epochs},
}
json.dump(out, open(args.out, "w"))
print(f"导出 {args.out}")
