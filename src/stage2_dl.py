"""Stage-2：两个深度学习模型，与 Stage-1 同划分、同 5 折 CV、同切点后处理、同调参口径。

    1. MLP 回归（MSE 损失）：d_in → hidden → 1，GELU + BatchNorm + Dropout
    2. 深度有序回归（CORAL）：共享主干输出一个标量分数 s + 7 个递增偏置 b_i，
       P(y>i) = σ(s − b_i)，用 7 个二分类交叉熵训练 → 对 F1..F7 求和当连续分数

调参口径（与 `stage1_models.py` 对齐）：
    搜索   训练集 50,473 行 + 同一个 `cv_splitter()`（StratifiedKFold 5, shuffle, seed=42）
           随机采样 n_iter 组配置，打分 = 折内 OOF 连续分数的负 MAE（neg_MAE，
           与 Stage-1 回归线一致；分类线用的是"概率期望的 neg MAE"，本质同一个代理）
    评估   最优配置跑同一套 5 折，报 QWK（切点用其余 4 折 OOF 学，与集成同口径）

与 Stage-1 一样，搜索与评估共用同一份 5 折划分，CV 分数含轻度的"在验证折上选参"
乐观偏差；这一点在 `stage1_protocol.md` 里如实写明，不假装是嵌套搜索。

用法：
    python src/stage2_dl.py                      # 调参 + 评估（12 组搜索）
    python src/stage2_dl.py --n-iter 16          # 加大搜索预算
    python src/stage2_dl.py --n-iter 0           # 复用已存最优配置，不重搜
    python src/stage2_dl.py --imb weighted       # S2-1c 消融（用同一份最优配置）
    python src/stage2_dl.py --epochs 60 --seed 42
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "6"

import argparse
import json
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
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, fit_cuts, qwk  # noqa: E402
from split import SEED, cv_splitter, make_split  # noqa: E402

PRED_S1 = OUT / "preds_s1"
TUNING = OUT / "stage2_tuning"
TUNING.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("S2_THREADS", 6)))

# ---------------------------------------------------------------- 搜索空间
# 与 Stage-1 的 stage1_tuning/*.csv 同一套落盘格式，便于 audit / 方法卡统一读
SPACE_DESC = {
    "lr": "loguniform(3e-4, 5e-3)",
    "weight_decay": "loguniform(1e-6, 1e-2)",
    "dropout": "[0.0, 0.1, 0.2, 0.3, 0.4]",
    "hidden": "[(256,128,64), (512,256), (256,128), (512,256,128), (128,64)]",
    "batch_size": "[256, 512, 1024]",
}
HIDDENS = [(256, 128, 64), (512, 256), (256, 128), (512, 256, 128), (128, 64)]
DROPOUTS = [0.0, 0.1, 0.2, 0.3, 0.4]
BATCHES = [256, 512, 1024]

# 未调参时的原始配置（仅作兜底；--n-iter 0 且没有 best json 时使用）
DEFAULT_CFG = {
    "mlp": {"hidden": (256, 128, 64), "dropout": 0.2, "lr": 1.5e-3,
            "weight_decay": 1e-4, "batch_size": 512},
    "coral": {"hidden": (256, 128), "dropout": 0.2, "lr": 1.5e-3,
              "weight_decay": 1e-4, "batch_size": 512},
}


def sample_cfg(rng) -> dict:
    """随机采样一组超参（等价于 RandomizedSearchCV 的一次 draw）。"""
    return {
        "lr": float(np.exp(rng.uniform(np.log(3e-4), np.log(5e-3)))),
        "weight_decay": float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-2)))),
        "dropout": float(DROPOUTS[int(rng.integers(len(DROPOUTS)))]),
        "hidden": [int(x) for x in HIDDENS[int(rng.integers(len(HIDDENS)))]],
        "batch_size": int(BATCHES[int(rng.integers(len(BATCHES)))]),
    }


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

    def __init__(self, d_in, hidden=(256, 128), p=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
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


def train_nn(kind, Xa, ya, Xv, yv, epochs, seed, sw=None, cfg=None):
    """sw：样本权重（None = 不加权）。S2-1c 的"有/无不平衡处理"对照靠它。

    cfg：超参 dict（lr / weight_decay / dropout / hidden / batch_size）。
         None 时用该网络的默认配置。
    """
    cfg = {**DEFAULT_CFG[kind], **(cfg or {})}
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = Xa.shape[1]
    hidden = tuple(cfg["hidden"])
    if kind == "mlp":
        model = MLPReg(d_in, hidden=hidden, p=float(cfg["dropout"]))
    else:
        model = CorralOrdinal(d_in, hidden=hidden, p=float(cfg["dropout"]))
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xa_t = torch.tensor(Xa, dtype=torch.float32).to(DEVICE)
    ya_t = torch.tensor(ya - 1, dtype=torch.float32).to(DEVICE)
    sw_t = None if sw is None else torch.tensor(np.asarray(sw), dtype=torch.float32).to(DEVICE)
    Xv_t = torch.tensor(Xv, dtype=torch.float32).to(DEVICE)
    yv_t = np.asarray(yv)

    best, best_state, bad, best_ep = np.inf, None, 0, 0
    n = len(Xa)
    bs = int(cfg["batch_size"])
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


# ---------------------------------------------------------------- 折缓存
def prep_folds(X_tr, y_tr, pre, folds, seed):
    """把 5 折的预处理与早停切分一次性做好。

    折内 fit_transform / 折内 10% 早停集这两步与超参无关，搜索时每个配置都重做
    纯属浪费；缓存后每折只付一次预处理的成本。
    """
    cache = []
    for k, (tr_idx, va_idx) in enumerate(folds, 1):
        pre_k = clone(pre)          # 每折重新拟合预处理，避免用验证折的统计量
        Xa_all = pre_k.fit_transform(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        Xb = pre_k.transform(X_tr.iloc[va_idx])
        ya_all = np.asarray(y_tr)[tr_idx]
        Xa, Xv, ya, yv = train_test_split(
            Xa_all, ya_all, test_size=0.1, random_state=seed + k, stratify=ya_all)
        cache.append({"Xa": Xa, "ya": ya, "Xv": Xv, "yv": yv,
                      "Xa_all": Xa_all, "ya_all": ya_all,
                      "Xb": Xb, "va_idx": va_idx})
    return cache


def class_weights(ya):
    """按类别频率倒数给训练样本加权（只作用于训练样本）。"""
    cls, cnt = np.unique(ya, return_counts=True)
    w_map = {c: len(ya) / (len(cls) * n) for c, n in zip(cls, cnt)}
    return np.array([w_map[v] for v in ya], dtype=np.float32)


def cv_folds(kind, cfg, cache, epochs, seed, imb="none"):
    """跑一遍 5 折，返回 (OOF 分数, 每折训练集 MAE, 每折早停轮)。"""
    n = int(sum(len(c["Xb"]) for c in cache))   # OOF 行数 = 训练集行数
    oof = np.zeros(n)
    tr_maes, eps = [], []
    for k, c in enumerate(cache, 1):
        sw = class_weights(c["ya"]) if imb == "weighted" else None
        model, ep = train_nn(kind, c["Xa"], c["ya"], c["Xv"], c["yv"],
                             epochs, seed + k, sw=sw, cfg=cfg)
        oof[c["va_idx"]] = predict(model, c["Xb"], kind)
        tr_maes.append(float(mean_absolute_error(
            c["ya_all"], predict(model, c["Xa_all"], kind))))
        eps.append(ep)
    return oof, tr_maes, eps


def _safe(name):
    return name.replace("(", "").replace(")", "").replace(" ", "_").replace("/", "_")


# ---------------------------------------------------------------- 搜索
def search(kind, name, n_iter, cache, y_tr, epochs, seed):
    """随机搜索：n_iter 组 × 同一套 5 折，打分 = 折内 OOF 分数的 MAE。

    落盘格式与 stage1_tuning/*.csv 一致（mean_test_score 为正 MAE，越小越好；
    rank_test_score 1 = 最优）。
    """
    rng = np.random.default_rng(seed)
    y_np = np.asarray(y_tr)
    rows = []
    t0 = time.time()
    for i in range(1, n_iter + 1):
        cfg = sample_cfg(rng)
        oof, tr_maes, eps = cv_folds(kind, cfg, cache, epochs, seed)
        fold_mae = [float(mean_absolute_error(y_np[c["va_idx"]], oof[c["va_idx"]]))
                    for c in cache]
        rows.append({
            "mean_test_score": float(np.mean(fold_mae)),
            "mean_train_score": float(np.mean(tr_maes)),
            "std_test_score": float(np.std(fold_mae)),
            "params": json.dumps(cfg, ensure_ascii=False),
            "early_stop_epochs": " ".join(str(e) for e in eps),
            "_fold_mae": " ".join(f"{v:.4f}" for v in fold_mae),
        })
        print(f"    [{i}/{n_iter}] MAE={np.mean(fold_mae):.4f}±{np.std(fold_mae):.4f} "
              f"lr={cfg['lr']:.2e} wd={cfg['weight_decay']:.1e} p={cfg['dropout']} "
              f"h={cfg['hidden']} bs={cfg['batch_size']} ({time.time()-t0:.0f}s)",
              flush=True)

    df = pd.DataFrame(rows).sort_values("mean_test_score", kind="mergesort").reset_index(drop=True)
    df["rank_test_score"] = np.arange(1, len(df) + 1)
    cols = ["mean_test_score", "mean_train_score", "std_test_score",
            "rank_test_score", "params"]
    df[cols].to_csv(TUNING / f"{_safe(name)}.csv", index=False, encoding="utf-8-sig")
    df[["mean_test_score", "std_test_score", "_fold_mae", "early_stop_epochs", "params"]] \
        .to_csv(TUNING / f"{_safe(name)}_folds.csv", index=False, encoding="utf-8-sig")

    best = json.loads(df.iloc[0]["params"])
    meta = {"model": name, "kind": kind, "n_iter": int(n_iter),
            "space": SPACE_DESC, "best_cfg": best,
            "best_score": float(df.iloc[0]["mean_test_score"]),
            "best_std": float(df.iloc[0]["std_test_score"]),
            "scoring": "neg_mean_absolute_error（折内 OOF 连续分数）",
            "cv": "StratifiedKFold(5, shuffle=True, random_state=42) on 50,473 train rows",
            "search_seconds": round(time.time() - t0, 1),
            "early_stop": "每折训练部分再切 10% 作早停集，patience=8"}
    with open(TUNING / f"{_safe(name)}_best.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"    最优 MAE={meta['best_score']:.4f}  {best}", flush=True)
    return best, meta


def load_best(name):
    p = TUNING / f"{_safe(name)}_best.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 主流程
def run(kind, name, epochs, seed, imb="none", n_iter=12, cache=None):
    X_tr, _, y_tr_, _, pre, info = make_split()
    y_tr_np = y_tr_.values
    folds = list(cv_splitter().split(X_tr, y_tr_))
    t0 = time.time()
    if cache is None:
        cache = prep_folds(X_tr, y_tr_, pre, folds, seed)

    prev = load_best(name)
    if n_iter > 0:
        print(f"\n[{name}] 随机搜索 {n_iter} 组 × 5 折，打分=neg_MAE", flush=True)
        best_cfg, meta = search(kind, name, n_iter, cache, y_tr_, epochs, seed)
        search_s = meta["search_seconds"]
        n_iter_used = n_iter
        best_mae = meta["best_score"]
    else:
        best_cfg = prev["best_cfg"] if prev else DEFAULT_CFG[kind]
        # 复用最优配置时，"搜索耗时"仍记当初那次搜索的真实成本，不是 0
        search_s = float(prev.get("search_seconds", 0.0)) if prev else 0.0
        n_iter_used = prev["n_iter"] if prev else 0
        best_mae = prev["best_score"] if prev else float("nan")
        print(f"\n[{name}] 跳过搜索，复用 {'已存最优' if prev else '默认'}配置：{best_cfg}",
              flush=True)

    print("    正式 5 折（最优配置）...", flush=True)
    tn = time.time()
    oof, tr_maes, eps = cv_folds(kind, best_cfg, cache, epochs, seed, imb=imb)
    nested_s = time.time() - tn

    fold_scores = []
    for k, c in enumerate(cache, 1):
        m = c["va_idx"]
        rest = np.ones(len(y_tr_np), dtype=bool)
        rest[m] = False
        cuts = fit_cuts(y_tr_np[rest], oof[rest], n_restarts=2, seed=SEED + k)
        fold_scores.append(qwk(y_tr_np[m], apply_cuts(oof[m], cuts)))
        print(f"    折{k}: 早停轮 {eps[k-1]}, 验证 MAE "
              f"{np.mean(np.abs(oof[m] - y_tr_np[m])):.4f}", flush=True)
    cuts = fit_cuts(y_tr_np, oof, n_restarts=3, seed=SEED)

    row = {
        "model": name, "family": "深度学习", "route": "连续分数 + 切点",
        "loss": "MSE（回归头）" if kind == "mlp" else "7 × 二分类 BCE（累积 logit，CORAL）",
        "cv_qwk_mean": float(np.mean(fold_scores)),
        "cv_qwk_std": float(np.std(fold_scores)),
        "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in fold_scores),
        "cv_mae": float(mean_absolute_error(y_tr_np, oof)),
        "cv_spearman": float(spearmanr(y_tr_np, oof).correlation),
        "n_iter": int(n_iter_used),
        "space": json.dumps(SPACE_DESC, ensure_ascii=False),
        "params": json.dumps(best_cfg, ensure_ascii=False),
        "best_cv_mae": float(best_mae),
        "search_seconds": round(float(search_s), 1),
        "nested_seconds": round(nested_s, 1),
        "cutpoints": json.dumps([round(float(c), 4) for c in cuts]),
        "fold_cuts": "[]",
        "n_iter_hint": 0,
        "note": (f"早停轮数 {eps}（训练折内 10% 早停集）；"
                 + (f"复用主版本最优超参、未重搜（该超参的搜索预算 {n_iter_used} 组 × 5 折）"
                    if imb != "none" else f"搜索 {n_iter_used} 组 × 5 折")),
        "seconds": round(time.time() - t0, 1),
    }
    # OOF 只留"不加权"主版本：加权版是消融对照，不能覆盖 eval_test_dl.py
    # 学切点用的那份 OOF，否则测试集的 7 个切点会建立在加权分数分布上。
    oof_name = f"{name}_oof.npy" if imb == "none" else f"{name}_oof_{imb}.npy"
    np.save(PRED_S1 / oof_name, oof)
    print(f"  {name}: CV QWK={row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f}"
          f"  MAE={row['cv_mae']:.4f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="S2-1d：单 seed 也接受，但换 seed 要能换（原为硬编码 42）")
    ap.add_argument("--imb", choices=["none", "weighted"], default="none",
                    help="S2-1c 消融：none=不加权，weighted=按类别频率倒数加权")
    ap.add_argument("--n-iter", type=int, default=12,
                    help="随机搜索配置数（0 = 复用已存最优，不重搜）")
    args = ap.parse_args()
    print(f"设备 {DEVICE.type} | torch {torch.__version__} | seed={args.seed} "
          f"| imb={args.imb} | epochs={args.epochs} | n_iter={args.n_iter}", flush=True)

    X_tr, _, y_tr, _, pre, _ = make_split()
    folds = list(cv_splitter().split(X_tr, y_tr))
    cache = prep_folds(X_tr, y_tr, pre, folds, args.seed)
    print(f"训练集 {len(X_tr)} 行 | {len(folds)} 折 | 折训练 "
          f"{len(cache[0]['Xa_all'])} + 早停 {len(cache[0]['Xv'])} | "
          f"特征 {cache[0]['Xa'].shape[1]} 维", flush=True)

    rows = []
    for kind, name in [("mlp", "MLP回归"), ("coral", "深度有序回归CORAL")]:
        rows.append(run(kind, name, args.epochs, args.seed, args.imb,
                        n_iter=args.n_iter, cache=cache))
        # 边跑边落盘，防中断丢结果
        fname = "stage2_dl.csv" if args.imb == "none" else f"stage2_dl_{args.imb}.csv"
        d = pd.DataFrame(rows)
        d["imb"] = args.imb
        d.to_csv(OUT / fname, index=False, encoding="utf-8-sig")
    print("\n" + pd.DataFrame(rows)[["model", "cv_qwk_mean", "cv_qwk_std", "cv_mae"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
