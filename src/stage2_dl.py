"""Stage-2：两个深度学习模型，与 Stage-1 同划分、同 5 折 CV、同切点后处理。

    1. MLP 回归（MSE 损失）：164 → 256 → 128 → 64 → 1，GELU + BatchNorm + Dropout
    2. 深度有序回归（CORAL）：共享主干输出一个标量分数 s + 7 个递增偏置 b_i，
       P(y>i) = σ(s − b_i)，用 7 个二分类交叉熵训练 → 对 F1..F7 求和当连续分数

两者都用 AdamW、早停（训练折内部再切 10% 做早停集）、5 折外推。
切点一律用"其余 4 折 OOF 分数"学，再应用到本折（与集成同口径）。

用法：python src/stage2_dl.py [--epochs 60]

关于随机性：本脚本固定单 seed（SEED=42）跑一次。CV 里报的 ±std 是 5 折**折间**
方差，不是种子方差；种子方差未评估，因此这里的分数只代表量级，不用于与树模型
比胜负。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# GPU/CPU 自动降级：有卡用卡，没卡落 CPU；日志里打印实际设备（S2-1f）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, fit_cuts, qwk  # noqa: E402
from split import SEED, cv_splitter, make_split  # noqa: E402

PRED_S1 = OUT / "preds_s1"
torch.set_num_threads(4)


# ---------------------------------------------------------------- 模型
class MLPReg(nn.Module):
    def __init__(self, d_in, hidden=(256, 128, 64), p=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CorralOrdinal(nn.Module):
    """CORAL：共享标量分数 + 7 个递增偏置。P(y>i)=σ(s−b_i)，i=1..7。"""

    def __init__(self, d_in, hidden=(256, 128)):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.2)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.trunk = nn.Sequential(*layers)
        self.bias0 = nn.Parameter(torch.tensor(0.0))
        self.bias_inc = nn.Parameter(torch.zeros(6))

    def cutpoints(self):
        return self.bias0 + torch.cat([torch.zeros(1), torch.cumsum(
            nn.functional.softplus(self.bias_inc), 0)])

    def forward(self, x):
        s = self.trunk(x).squeeze(-1)
        return s.unsqueeze(1) - self.cutpoints().unsqueeze(0)   # (n, 7) logits


def train_nn(kind, Xa, ya, Xv, yv, epochs, seed, sw=None):
    """sw：样本权重（None = 不加权）。S2-1c 的"有/无不平衡处理"对照靠它。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = Xa.shape[1]
    model = (MLPReg(d_in) if kind == "mlp" else CorralOrdinal(d_in)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xa_t = torch.tensor(Xa, dtype=torch.float32).to(DEVICE)
    ya_t = torch.tensor(ya - 1, dtype=torch.float32).to(DEVICE)
    sw_t = None if sw is None else torch.tensor(np.asarray(sw), dtype=torch.float32).to(DEVICE)
    Xv_t = torch.tensor(Xv, dtype=torch.float32).to(DEVICE)
    yv_t = np.asarray(yv)

    best, best_state, bad, best_ep = np.inf, None, 0, 0
    n = len(Xa)
    bs = 512
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = Xa_t[idx], ya_t[idx]
            opt.zero_grad()
            out = model(xb)
            wb = None if sw_t is None else sw_t[idx]
            if kind == "mlp":
                l = nn.functional.mse_loss(out, yb + 1, reduction="none")
                loss = (l * wb).sum() / wb.sum() if wb is not None else l.mean()
            else:
                grid = torch.arange(7, dtype=torch.float32, device=DEVICE)
                ind = (yb.unsqueeze(1) > grid)
                l = nn.functional.binary_cross_entropy_with_logits(
                    out, ind.float(), reduction="none").mean(dim=1)
                loss = (l * wb).sum() / wb.sum() if wb is not None else l.mean()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            sv = score_torch(model, Xv_t, kind)
        mae = float(np.mean(np.abs(sv - yv_t)))
        if mae < best - 1e-5:
            best, bad, best_ep = mae, 0, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


def score_torch(model, X_t, kind):
    with torch.no_grad():
        out = model(X_t)
    if kind == "mlp":
        return out.detach().cpu().numpy()
    return (torch.sigmoid(out).sum(dim=1) + 1.0).cpu().numpy()


def predict(model, X, kind):
    return score_torch(model, torch.tensor(X, dtype=torch.float32).to(DEVICE), kind)


# ---------------------------------------------------------------- 主流程
def run(kind, name, epochs, seed, imb="none"):
    X_tr, _, y_tr, _, pre, info = make_split()
    y_tr_np = y_tr.values
    folds = list(cv_splitter().split(X_tr, y_tr))
    fid = np.zeros(len(X_tr), dtype=int)
    oof = np.zeros(len(X_tr))
    eps = []
    t0 = time.time()
    for k, (tr_idx, va_idx) in enumerate(folds, 1):
        fid[va_idx] = k
        pipe_pre = pre  # 每折重新拟合预处理，避免用验证折的统计量
        from sklearn.base import clone
        pre_k = clone(pre)
        Xa_all = pre_k.fit_transform(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        Xb = pre_k.transform(X_tr.iloc[va_idx])
        Xa, Xv, ya, yv = train_test_split(
            Xa_all, y_tr_np[tr_idx], test_size=0.1, random_state=SEED + k,
            stratify=y_tr_np[tr_idx])
        # 不平衡处理：按训练子集里各类频率的倒数给样本权重（只作用于训练样本）
        sw = None
        if imb == "weighted":
            cls, cnt = np.unique(ya, return_counts=True)
            w_map = {c: len(ya) / (len(cls) * n) for c, n in zip(cls, cnt)}
            sw = np.array([w_map[v] for v in ya], dtype=np.float32)
        model, ep = train_nn(kind, Xa, ya, Xv, yv, epochs, seed + k, sw=sw)
        oof[va_idx] = predict(model, Xb, kind)
        eps.append(ep)
        print(f"    折{k}: 早停轮 {ep}, 验证 MAE {np.mean(np.abs(oof[va_idx]-y_tr_np[va_idx])):.4f}"
              f" ({time.time()-t0:.0f}s)", flush=True)

    fold_scores = []
    for k in np.unique(fid):
        m = fid == k
        cuts = fit_cuts(y_tr_np[~m], oof[~m], n_restarts=2, seed=SEED + int(k))
        fold_scores.append(qwk(y_tr_np[m], apply_cuts(oof[m], cuts)))
    cuts = fit_cuts(y_tr_np, oof, n_restarts=3, seed=SEED)

    row = {
        "model": name, "family": "深度学习", "route": "连续分数 + 切点",
        "loss": "MSE（回归头）" if kind == "mlp" else "7 × 二分类 BCE（累积 logit，CORAL）",
        "cv_qwk_mean": float(np.mean(fold_scores)), "cv_qwk_std": float(np.std(fold_scores)),
        "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in fold_scores),
        "cv_mae": float(mean_absolute_error(y_tr_np, oof)),
        "cv_spearman": float(spearmanr(y_tr_np, oof).correlation),
        "n_iter": 0, "space": "{}",
        "params": f"lr=1.5e-3, batch=512, AdamW(wd=1e-4), Cosine, dropout=0.2, "
                  f"hidden={'(256,128,64)' if kind=='mlp' else '(256,128)'}",
        "best_cv_mae": float(mean_absolute_error(y_tr_np, oof)),
        "search_seconds": 0.0,
        "nested_seconds": round(time.time() - t0, 1),
        "cutpoints": __import__("json").dumps([round(float(c), 4) for c in cuts]),
        "fold_cuts": "[]", "n_iter_hint": 0, "note": f"早停轮数 {eps}（训练折内 10% 早停集）",
        "seconds": round(time.time() - t0, 1),
    }
    np.save(PRED_S1 / f"{name}_oof.npy", oof)
    print(f"  {name}: CV QWK={row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="S2-1d：单 seed 也接受，但换 seed 要能换（原为硬编码 42）")
    ap.add_argument("--imb", choices=["none", "weighted"], default="none",
                    help="S2-1c 消融：none=不加权，weighted=按类别频率倒数加权")
    args = ap.parse_args()
    print(f"设备 {DEVICE.type} | torch {torch.__version__} | seed={args.seed} "
          f"| imb={args.imb} | epochs={args.epochs}", flush=True)
    rows = [
        run("mlp", "MLP回归", args.epochs, args.seed, args.imb),
        run("coral", "深度有序回归CORAL", args.epochs, args.seed, args.imb),
    ]
    fname = "stage2_dl.csv" if args.imb == "none" else f"stage2_dl_{args.imb}.csv"
    d = pd.DataFrame(rows)
    d["imb"] = args.imb
    d.to_csv(OUT / fname, index=False, encoding="utf-8-sig")
    print("\n" + pd.DataFrame(rows)[["model", "cv_qwk_mean", "cv_qwk_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
