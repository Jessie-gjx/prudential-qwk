"""深度学习模型的测试集评估：补 S2-1 主表的 test_qwk 列。

流程（与传统模型同一套协议）：
    1. 在训练集 50,473 行上重训（结构与超参固定，10% 内部集早停）；
    2. 对测试集 8,908 行出连续分数；
    3. 7 个切点在**训练集 OOF**（outputs/preds_s1/<模型>_oof.npy）上学，再套到测试分数上；
    4. 写 outputs/stage2_dl_test.csv。

用法：
    python src/eval_test_dl.py                 # 两个网络都评
    python src/eval_test_dl.py --epochs 60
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
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, fit_cuts, qwk  # noqa: E402
import stage2_dl as D  # noqa: E402
from split import make_split  # noqa: E402

PRED = OUT / "preds_s1"
TABLE = OUT / "stage2_dl_test.csv"

MODELS = [("mlp", "MLP回归"), ("coral", "深度有序回归CORAL")]


def quantile_align(ref: np.ndarray, new: np.ndarray) -> np.ndarray:
    """把 new 的分数按秩映射到 ref 的分布上，再套用 ref 学到的切点。

    为什么需要：切点是在 5 折 OOF 分数上学的，而全量重训的模型分数尺度会整体漂移
    （网络权重不同、无折平均效应），直接套旧切点会把分档整体推偏。分位映射只用
    分数的分布、不碰任何标签，属于允许的后处理校准。
    """
    r = rankdata(new, method="average") / (len(new) + 1.0)
    return np.quantile(ref, r)


def eval_one(kind: str, name: str, epochs: int, seed: int) -> dict:
    X_tr, X_te, y_tr, y_te, pre, _ = make_split()
    y_tr_np = np.asarray(y_tr)
    t0 = time.time()

    # 超参取 stage2_dl.py 调参落盘的那一份（与 5 折 CV 用的是同一组）
    _dl = pd.read_csv(OUT / "stage2_dl.csv", encoding="utf-8-sig").set_index("model")
    cfg = json.loads(_dl.loc[name, "params"]) if name in _dl.index else None

    pre_full = clone(pre)
    Xa_all = pre_full.fit_transform(X_tr, y_tr)
    X_te_t = pre_full.transform(X_te)

    Xa, Xv, ya, yv = train_test_split(
        Xa_all, y_tr_np, test_size=0.1, random_state=seed, stratify=y_tr_np)
    model, ep = D.train_nn(kind, Xa, ya, Xv, yv, epochs, seed, cfg=cfg)

    s_te_raw = D.predict(model, X_te_t, kind)

    oof = np.load(PRED / f"{name}_oof.npy")
    cuts = fit_cuts(y_tr_np, oof, n_restarts=3, seed=seed)
    s_te = quantile_align(oof, s_te_raw)
    pred = apply_cuts(s_te, cuts)
    pred_raw = apply_cuts(s_te_raw, cuts)

    _dl = pd.read_csv(OUT / "stage2_dl.csv", encoding="utf-8-sig").set_index("model")
    cv_qwk = float(_dl.loc[name, "cv_qwk_mean"])      # 用原始 CV 值，不在这里重算
    rec = {
        "model": name,
        "family": "深度学习",
        "cv_qwk_mean": cv_qwk,
        "test_qwk_noalign": float(qwk(y_te, pred_raw)),
        "test_qwk": float(qwk(y_te, pred)),
        "test_qwk_naive": float(qwk(y_te, np.clip(np.rint(s_te_raw), 1, 8).astype(int))),
        "test_mae": float(mean_absolute_error(y_te, s_te)),
        "test_spearman": float(spearmanr(y_te, s_te).correlation),
        "cuts": " ".join(f"{c:.3f}" for c in cuts),
        "early_stop_epoch": int(ep),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  {name}: 测试 QWK {rec['test_qwk']:.4f}（未对齐 {rec['test_qwk_noalign']:.4f}，"
          f"CV {rec['cv_qwk_mean']:.4f}，落差 {rec['cv_qwk_mean'] - rec['test_qwk']:+.4f}）"
          f"{rec['seconds']:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=D.SEED)
    args = ap.parse_args()

    print(f"设备 {D.DEVICE.type} | torch {D.torch.__version__} | seed={args.seed} "
          f"| epochs={args.epochs}", flush=True)
    rows = []
    for kind, name in MODELS:
        print(f"[{name}] 全量重训 → 评测试集", flush=True)
        rows.append(eval_one(kind, name, args.epochs, args.seed))
        pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")
    print(f"→ {TABLE.name}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
