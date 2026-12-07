"""复现 Prudential 竞赛的公开头部范式（公开榜第一 0.67938；该方案细节从未公开）。

赛后公认的头部解法有两条主线，这里各复现一条：

    A. XGBoost 回归（reg:squarederror / count:poisson）+ 竞赛专用特征工程
       + 逐类 offset 优化（Powell 搜索 8 个等级的加性偏移）
    B. 有序二分类堆叠：对 i=1..7 各训一个 binary:logistic 模型预测 P(y>i)，
       差分得到 P(y=i)，加权期望成连续分数，再切点

数据协议（与 split.py 一致）：data/train.csv 切 85/15 → 训练集 50,473 行做 5 折 CV
（模型比较只看这里），留出测试集 8,908 行不参与任何选择；data/test.csv 19,765 行
无标签，只用来出 submission.csv。Kaggle 预测用的模型在 59,381 行上重训（无标签数据
不参与选择，属于 S1-2e 要求的"全量重训"）。

关于"复现"的边界：0.67938 这个成绩的持有者没有公开代码或超参，赛后讨论区只有
零散复现贴，且无法核实任何具名作者的具体做法——所以这里**不声称复现某个人**，
复现的是公开可查的两条范式（回归 + offset、有序二分类堆叠）。下面的超参取自这些
公开复现里被反复使用的取值。
"""
from __future__ import annotations

import os

# 线程数：多进程并行跑时可用 S1_JOBS 压低，默认 2（机器上还有其它训练进程）
N_JOBS = int(os.environ.get("S1_JOBS", "2"))

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_JOBS)

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, OUT, apply_cuts, dump_json, fit_cuts, qwk  # noqa: E402

import xgboost as xgb
from split import SEED, cv_splitter  # noqa: E402

PRED_S1 = OUT / "preds_s1"
PRED_S1.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 冠军特征工程
def champion_frame() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """train/test 拼起来做特征（无标签信息参与），再切回 训练集 / Kaggle 待预测。"""
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["Response"].astype(int).copy()
    n_tr = len(tr)

    all_df = pd.concat([tr.drop(columns=["Response"]), te], axis=0, ignore_index=True)
    all_df = all_df.drop(columns=["Medical_History_10", "Medical_History_24"],
                         errors="ignore")
    all_df["Product_Info_2_char"] = all_df["Product_Info_2"].str[0]
    all_df["Product_Info_2_num"] = all_df["Product_Info_2"].str[1:]
    for c in ["Product_Info_2", "Product_Info_2_char", "Product_Info_2_num"]:
        all_df[c] = pd.factorize(all_df[c])[0]
    all_df["BMI_Age"] = all_df["BMI"] * all_df["Ins_Age"]
    kw = [c for c in all_df.columns if c.startswith("Medical_Keyword_")]
    all_df["Med_Keywords_Count"] = all_df[kw].sum(axis=1)
    all_df = all_df.fillna(-1)

    const = [c for c in all_df.columns if c != "Id" and all_df[c].nunique() <= 1]
    all_df = all_df.drop(columns=const)
    X = all_df.drop(columns=["Id"])
    return X.iloc[:n_tr].reset_index(drop=True), y, X.iloc[n_tr:].reset_index(drop=True)


def fold_ids(X, y):
    fid = np.zeros(len(X), dtype=int)
    for k, (_, va) in enumerate(cv_splitter().split(X, y), 1):
        fid[va] = k
    return fid


# ---------------------------------------------------------------- 校准器
N_CLASS = 8          # 1..8 级，每级一个加性 offset


def offset_fit(y, raw, seed=SEED):
    """逐类加性 offset：先把预测截到 [1,8] 再四舍五入，然后按类别整体平移。"""
    y = np.asarray(y)
    raw = np.asarray(raw, dtype=float)
    base = np.clip(np.rint(np.clip(raw, 1, 8)), 1, 8).astype(int)

    def neg(off):
        adj = raw + np.asarray(off)[base - 1]
        return -qwk(y, np.clip(np.rint(np.clip(adj, 1, 8)), 1, 8).astype(int))

    best, best_v = np.zeros(N_CLASS), np.inf
    for x0 in (np.zeros(N_CLASS), np.full(N_CLASS, 0.3), np.full(N_CLASS, -0.3)):
        res = minimize(neg, x0, method="Powell",
                       options={"maxiter": 20000, "xtol": 1e-6, "ftol": 1e-8})
        if res.fun < best_v:
            best_v, best = res.fun, np.asarray(res.x)
    return best


def offset_apply(raw, off):
    raw = np.asarray(raw, dtype=float)
    base = np.clip(np.rint(np.clip(raw, 1, 8)), 1, 8).astype(int)
    adj = raw + np.asarray(off)[base - 1]
    return np.clip(np.rint(np.clip(adj, 1, 8)), 1, 8).astype(int)


def cuts_fit(y, raw, seed=SEED, n_restarts=2):
    """折内 2 次重启即可；最外层用 3 次（与 stage1_models/stage1_ensemble 同约定）。"""
    return fit_cuts(y, raw, n_restarts=n_restarts, seed=seed)


def cuts_apply(raw, cuts):
    return apply_cuts(raw, cuts)


# ---------------------------------------------------------------- 评测框架
def evaluate(name, oof_raw, y, fid, kind, note, kaggle_raw=None, seconds=0.0):
    """kind: 'offset' 或 'cuts'；折内切点/offset 在其余折上学习。

    本地没有留出测试集：这里只报 5 折 CV。kaggle_raw 是 data/test.csv 的连续分数，
    只落盘给提交用，不参与任何评分或选择。
    """
    y = np.asarray(y)
    oof_raw = np.asarray(oof_raw, dtype=float)
    fit, app = (offset_fit, offset_apply) if kind == "offset" else (cuts_fit, cuts_apply)
    tc = time.time()
    fold_scores = []
    for k in np.unique(fid):
        m = fid == k
        cal = fit(y[~m], oof_raw[~m], seed=SEED + int(k))
        fold_scores.append(qwk(y[m], app(oof_raw[m], cal)))
        print(f"    校准 折{int(k)} ok ({time.time()-tc:.0f}s)", flush=True)
    if kind == "offset":
        cal = fit(y, oof_raw, seed=SEED)
    else:
        cal = cuts_fit(y, oof_raw, seed=SEED, n_restarts=3)
    row = {
        "variant": name, "calibration": kind,
        "cv_qwk_mean": float(np.mean(fold_scores)), "cv_qwk_std": float(np.std(fold_scores)),
        "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in fold_scores),
        "cv_mae": float(mean_absolute_error(y, oof_raw)),
        "cv_spearman": float(spearmanr(y, oof_raw).correlation),
        "seconds": round(seconds, 1), "note": note,
    }
    print(f"  {name:34s} CV={row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f}", flush=True)
    np.save(PRED_S1 / f"W_{name}_oof.npy", oof_raw)
    if kaggle_raw is not None:
        np.save(PRED_S1 / f"W_{name}_kaggle.npy", np.asarray(kaggle_raw, dtype=float))
    return row


def xgb_reg_params(**over):
    p = dict(objective="reg:squarederror", eta=0.05, min_child_weight=240,
             subsample=0.9, colsample_bytree=0.67, max_depth=6, nthread=N_JOBS,
             seed=SEED, verbosity=0)
    p.update(over)
    return p


def run_reg(X_cv, X_full, X_kaggle, y_cv, y_full, fid, objective="reg:squarederror",
            n_rounds=700, name="XGB回归+offset"):
    """CV 只在 X_cv（训练集 50,473）上做；Kaggle 预测用 X_full（59,381）重训。"""
    t0 = time.time()
    oof = np.zeros(len(X_cv))
    for k in np.unique(fid):
        m_tr, m_va = fid != k, fid == k
        d = xgb.DMatrix(X_cv[m_tr], label=y_cv[m_tr])
        bst = xgb.train(xgb_reg_params(objective=objective), d, num_boost_round=n_rounds)
        oof[m_va] = bst.predict(xgb.DMatrix(X_cv[m_va]))
        print(f"    折{int(k)} ok ({time.time()-t0:.0f}s)", flush=True)
    d = xgb.DMatrix(X_full, label=y_full)
    bst = xgb.train(xgb_reg_params(objective=objective), d, num_boost_round=n_rounds)
    kaggle_raw = bst.predict(xgb.DMatrix(X_kaggle))
    sec = time.time() - t0

    kind = "offset"
    note = (f"objective={objective}, eta=0.05, depth=6, min_child_weight=240, "
            f"subsample=0.9, colsample_bytree=0.67, {n_rounds} 轮；校准=逐类 offset")
    if objective == "count:poisson":
        # 泊松输出恒正，切点比 offset 更自然
        kind = "cuts"
        note = note.replace("校准=逐类 offset", "校准=7 切点")
    return evaluate(name, oof, y_cv, fid, kind, note, kaggle_raw, sec)


def run_ordinal_binary(X_cv, X_full, X_kaggle, y_cv, y_full, fid, n_rounds=350,
                       depth=5, name="有序二分类堆叠(7×XGB)"):
    """对 i=1..7 各训 P(y>i) 的二分类器，差分得 P(y=i)，加权期望。

    CV 的 OOF 概率只在 X_cv 上折外推；Kaggle 预测每个 j 用 X_full 重训一个模型。
    """
    t0 = time.time()
    n = len(X_cv)
    oof_p = np.zeros((n, 7))
    kaggle_p = np.zeros((len(X_kaggle), 7))
    base = dict(objective="binary:logistic", eta=0.05, max_depth=depth,
                min_child_weight=1, subsample=0.8, colsample_bytree=0.6,
                nthread=N_JOBS, seed=SEED, verbosity=0)
    Xk = X_kaggle.astype(np.float32)
    for j in range(1, 8):
        lab = (y_cv > j).astype(int)
        for k in np.unique(fid):
            m_tr, m_va = fid != k, fid == k
            d = xgb.DMatrix(X_cv[m_tr], label=lab[m_tr])
            bst = xgb.train(base, d, num_boost_round=n_rounds)
            oof_p[m_va, j - 1] = bst.predict(xgb.DMatrix(X_cv[m_va]))
        lab_full = (y_full > j).astype(int)
        bst_full = xgb.train(base, xgb.DMatrix(X_full, label=lab_full),
                             num_boost_round=n_rounds)
        kaggle_p[:, j - 1] = bst_full.predict(xgb.DMatrix(Xk))
        print(f"    P(y>{j}) 完成 ({time.time()-t0:.0f}s)", flush=True)

    def to_probs(P):
        p = np.zeros((len(P), 8))
        p[:, 0] = 1.0 - P[:, 0]
        for i in range(1, 7):
            p[:, i] = P[:, i - 1] - P[:, i]
        p[:, 7] = P[:, 6]
        p = np.clip(p, 0, None)
        return p / p.sum(axis=1, keepdims=True)

    score_oof = to_probs(oof_p) @ np.arange(1, 9)
    score_k = to_probs(kaggle_p) @ np.arange(1, 9)
    sec = time.time() - t0
    note = (f"7 个 binary:logistic(eta=0.05, depth={depth}, {n_rounds} 轮)，"
            f"CV 为 5 折 OOF；P(y=i) 由差分得，Kaggle 预测用全量重训的 7 个模型")
    row = evaluate(name, score_oof, y_cv, fid, "cuts", note, score_k, sec)
    return row, to_probs(kaggle_p), to_probs(oof_p)


def main():
    X_all, y_all, X_kaggle = champion_frame()
    # 与 split.py 完全同一刀：同一 seed、同一 stratify，切出的训练行与 make_split 相同
    from split import split_xy
    X_cv, X_hold, y_cv, y_hold = split_xy(X_all, y_all)
    Xc = X_cv.to_numpy(dtype=np.float32)
    Xf = X_all.to_numpy(dtype=np.float32)
    Xk = X_kaggle.to_numpy(dtype=np.float32)
    y_cv_np, y_all_np = y_cv.values, y_all.values
    fid = fold_ids(Xc, y_cv_np)
    print(f"冠军特征维度 {X_all.shape}；CV 训练 {len(Xc)} 行，留出 {len(X_hold)} 行不参与；"
          f"提交重训 {len(Xf)} 行；Kaggle 待预测 {len(X_kaggle)}", flush=True)
    dump_json({"champion_features": list(X_all.columns)[:5] + ["..."],
               "n_features": X_all.shape[1], "cv_train": len(Xc),
               "holdout": len(X_hold), "retrain_full": len(Xf),
               "kaggle_rows": len(X_kaggle)}, OUT / "stage1_winner_meta.json")

    rows = []
    print("[A1] XGB 回归 + offset", flush=True)
    rows.append(run_reg(Xc, Xf, Xk, y_cv_np, y_all_np, fid, "reg:squarederror", 700,
                        "XGB回归+offset"))

    print("[A2] XGB 泊松回归 + 切点", flush=True)
    rows.append(run_reg(Xc, Xf, Xk, y_cv_np, y_all_np, fid, "count:poisson", 800,
                        "XGB泊松回归+切点"))

    print("[B] 有序二分类堆叠（7×XGB）", flush=True)
    rows.append(run_ordinal_binary(Xc, Xf, Xk, y_cv_np, y_all_np, fid)[0])

    pd.DataFrame(rows).to_csv(OUT / "stage1_winner.csv", index=False, encoding="utf-8-sig")
    print("\n" + pd.DataFrame(rows)[["variant", "cv_qwk_mean", "cv_qwk_std"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
