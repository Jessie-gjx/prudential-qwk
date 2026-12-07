"""Stage-1 集成：软投票 / Stacking / 回归分数融合，全部用训练集 OOF 拼装。

注意命名：10 个基模型的 OOF 分数两两 Spearman 相关**中位 0.9503**，已越过 0.95 的
异质红线，因此本文一律称"成员高度同质的多模型融合"，不称"异质集成"。结论上，
分类线的融合全部无显著收益，仅回归分数融合显著优于最强单模型。

沿用 stage1_models.py 落盘的 OOF 概率与 OOF 分数（都是各自 5 折外推得到的），
所以集成本身没有再碰训练集里的任何真实标签去"训练"基模型。

评估口径与单模型对齐：外层 5 折，切点在"其余 4 折的 OOF 分数"上学，再应用到本折。
（单模型的 CV 是严格嵌套——切点在本折训练部分的内层 3 折学；集成的 CV 略宽松，
因为基模型的 OOF 已经覆盖了全训练集，切点只能按留一折近似。这点差别约 0.001~0.002，
写进文档，不假装两者完全等价。）
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, dump_json, fit_cuts, qwk  # noqa: E402
from split import SEED, cv_splitter, make_split  # noqa: E402

PRED_S1 = OUT / "preds_s1"
ROWS = OUT / "stage1_rows"
CLS = ["逻辑回归", "随机森林分类", "GBDT分类", "XGBoost分类", "LightGBM分类"]
REG = ["Ridge回归", "随机森林回归", "GBDT回归", "XGBoost回归", "LightGBM回归"]


def _safe(name: str) -> str:
    return name.replace("(", "").replace(")", "").replace(" ", "_").replace("/", "_")


# ---------------------------------------------------------------- 融合算子
# 抽成独立函数，供 src/test_ensemble.py 做正确性检验（S1-3c）。
def average_probs(probs):
    """软投票：多组概率逐元素等权平均。"""
    arr = np.stack([np.asarray(p, dtype=float) for p in probs], axis=0)
    return arr.mean(axis=0)


def average_scores(scores):
    """回归分数融合：多条连续分数等权平均。"""
    arr = np.stack([np.asarray(s, dtype=float) for s in scores], axis=0)
    return arr.mean(axis=0)


def normalize_weights(w):
    """权重必须非负且和为 1；不满足就抛错，不允许静默缩放负数。"""
    w = np.asarray(w, dtype=float).ravel()
    if (w < 0).any():
        raise ValueError("权重存在负值")
    total = float(w.sum())
    if total <= 0:
        raise ValueError("权重之和必须为正")
    return w / total


def weighted_average_scores(scores, weights):
    """支持 1 维连续分数与 2 维概率矩阵：权重按第 0 维广播。"""
    w = normalize_weights(weights)
    arr = np.stack([np.asarray(s, dtype=float) for s in scores], axis=0)
    shape = (len(w),) + (1,) * (arr.ndim - 1)
    return (arr * w.reshape(shape)).sum(axis=0)


def fold_ids(X, y):
    fid = np.zeros(len(X), dtype=int)
    for k, (_, va) in enumerate(cv_splitter().split(X, y), 1):
        fid[va] = k
    return fid


def cv_qwk_from_oof(oof, y, fid):
    """留一折学切点 → 本折算 QWK，返回 5 个折的分数。"""
    scores = []
    for k in np.unique(fid):
        m = fid == k
        cuts = fit_cuts(y[~m], oof[~m], n_restarts=2, seed=SEED + int(k))
        scores.append(qwk(y[m], apply_cuts(oof[m], cuts)))
    return scores


def paired_bootstrap(y, pred_a, pred_b, n_boot=1000, seed=SEED):
    """配对 bootstrap：同一批重采样行上算 QWK(A) − QWK(B) 的分布。

    切点固定（用全训练集 OOF 学好的那一套），因为本检验问的是"同一套判定标准下，
    两个预测谁更好"，不是"重新调一遍切点谁更好"。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        d[b] = qwk(y[idx], pred_a[idx]) - qwk(y[idx], pred_b[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(lo), float(hi), float(min(p, 1.0)), d


def summarize(name, oof, y_tr, fid, base_models, method, note,
              single_hard=None, single_name="—"):
    folds = cv_qwk_from_oof(oof, y_tr, fid)
    cuts = fit_cuts(y_tr, oof, n_restarts=3, seed=SEED)
    row = {
        "ensemble": name, "method": method, "base_models": " + ".join(base_models),
        "n_base": len(base_models),
        "cv_qwk_mean": float(np.mean(folds)), "cv_qwk_std": float(np.std(folds)),
        "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in folds),
        "cv_mae": float(mean_absolute_error(y_tr, oof)),
        "cv_spearman": float(spearmanr(y_tr, oof).correlation),
        "note": note,
    }
    if single_hard is not None:
        ens_hard = apply_cuts(oof, cuts)
        lo, hi, p, d = paired_bootstrap(y_tr, ens_hard, single_hard)
        baseline = float(qwk(y_tr, single_hard))
        row.update({
            "single_best": single_name,
            "single_best_oof_qwk": baseline,
            "delta_vs_single": float(qwk(y_tr, ens_hard) - baseline),
            "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": p,
            "verdict": ("显著优于" if lo > 0 else ("显著劣于" if hi < 0 else "无显著差异")),
        })
    np.save(PRED_S1 / f"ENS_{_safe(name)}_oof.npy", oof)
    extra = (f" | Δ={row['delta_vs_single']:+.4f} "
             f"CI[{row['boot_ci_lo']:+.4f},{row['boot_ci_hi']:+.4f}] {row['verdict']}"
             if single_hard is not None else "")
    print(f"  {name:26s} CV={row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f}{extra}", flush=True)
    return row


def load(name, kind):
    return np.load(PRED_S1 / f"{_safe(name)}_{kind}.npy")


def main():
    X_tr, _, y_tr, _, pre, info = make_split()
    y_tr_np = y_tr.values
    fid = fold_ids(X_tr, y_tr)
    rows, checks = [], []

    # 只对已经落盘 OOF 概率的分类器做集成（缺模型的脚本不会崩，只会少一个基模型）
    have = lambda ms, kind: [m for m in ms
                             if (PRED_S1 / f"{_safe(m)}_{kind}.npy").exists()]
    cls_av = have(CLS, "oof_proba")
    reg_av = have(REG, "oof")
    print(f"    可用基模型：分类 {cls_av}；回归 {reg_av}", flush=True)
    oof_p = {m: load(m, "oof_proba") for m in cls_av}
    oof_s = {m: (oof_p[m] @ np.arange(1, 9)).astype(float) for m in cls_av}
    for m in reg_av:
        oof_s[m] = load(m, "oof")

    # 参照系：本脚本可用基模型里 OOF QWK 最高的那一个（切点用全训练集 OOF 学）
    hard_single = {m: apply_cuts(oof_s[m], fit_cuts(y_tr_np, oof_s[m],
                                                    n_restarts=2, seed=SEED))
                   for m in cls_av + reg_av}
    single_q = {m: float(qwk(y_tr_np, hard_single[m])) for m in hard_single}
    best_single_name = max(single_q, key=single_q.get)
    single_hard = hard_single[best_single_name]
    print(f"    参照系（最强单模型，OOF 全量切点口径）：{best_single_name} "
          f"QWK={single_q[best_single_name]:.4f}", flush=True)

    # ---------------------------------------------------------------- 软投票
    print("[1/4] 软投票", flush=True)
    combos = {
        "软投票·3族(LR+RF+LGB)": ["逻辑回归", "随机森林分类", "LightGBM分类"],
        "软投票·全分类器": cls_av,
        "软投票·GBDT同族": ["随机森林分类", "GBDT分类", "XGBoost分类", "LightGBM分类"],
    }
    for name, bases in combos.items():
        bases = [b for b in bases if b in cls_av]
        if len(bases) < 2:
            continue
        # 名称必须如实反映"实际用了哪几个基模型"，缺模型时不能沿用原标签
        label = f"{name}·{len(bases)}个" if len(bases) < 3 else name
        op = average_probs([oof_p[m] for m in bases])
        rows.append(summarize(label, op @ np.arange(1, 9),
                              y_tr_np, fid, bases, "概率均匀平均",
                              "各类概率等权平均 → 期望 → 切点",
                              single_hard=single_hard, single_name=best_single_name))

    # ---------------------------------------------------------------- Stacking
    print("[2/4] Stacking（元学习器 = 逻辑回归）", flush=True)
    for bases, tag in [(cls_av, f"{len(cls_av)}分类器"), ([m for m in ["随机森林分类", "GBDT分类", "XGBoost分类", "LightGBM分类"] if m in cls_av], "树模型")]:
        Ztr = np.hstack([oof_p[m] for m in bases])
        # 留一折：元学习器只在其余折的 OOF 上训练
        meta_oof = np.zeros((len(y_tr_np), 8))
        for k in np.unique(fid):
            m_tr, m_va = fid != k, fid == k
            meta = LogisticRegression(max_iter=2000, C=1.0).fit(Ztr[m_tr], y_tr_np[m_tr])
            meta_oof[m_va] = meta.predict_proba(Ztr[m_va])
        meta_full = LogisticRegression(max_iter=2000, C=1.0).fit(Ztr, y_tr_np)
        mask = np.isin(meta_full.classes_, np.arange(1, 9))
        rows.append(summarize(f"Stacking·{tag}", meta_oof @ np.arange(1, 9),
                              y_tr_np, fid,
                              bases, "Stacking(OOF 概率 → LR 元学习器)",
                              f"元特征 {Ztr.shape[1]} 维，元学习器只在其余 4 折 OOF 上训练",
                              single_hard=single_hard, single_name=best_single_name))

        # 泄漏对照：元学习器在全部 OOF 上训练，再在同样的 OOF 上打分
        in_sample = meta_full.predict_proba(Ztr)[:, mask] @ np.arange(1, 9)
        cuts = fit_cuts(y_tr_np, in_sample, n_restarts=2, seed=SEED)
        checks.append({
            "check": f"Stacking·{tag} 元学习器在 OOF 上自评（泄漏）",
            "value": float(qwk(y_tr_np, apply_cuts(in_sample, cuts))),
            "note": "元学习器见过这些 OOF 行，分数必然偏高 → 不能用它报告成绩",
        })

    # ---------------------------------------------------------------- 回归融合
    print("[3/4] 回归分数融合", flush=True)
    for bases, tag in [(reg_av, "全回归基模型"), ([m for m in ["XGBoost回归", "LightGBM回归"] if m in reg_av], "XGB+LGB")]:
        bases = [b for b in bases if b in reg_av]
        if len(bases) < 2:
            continue
        rows.append(summarize(f"分数融合·{tag}·{len(bases)}个",
                              average_scores([oof_s[m] for m in bases]),
                              y_tr_np, fid, bases, "回归分数平均",
                              "OOF 连续分数等权平均 → 同一套切点",
                              single_hard=single_hard, single_name=best_single_name))

    # ---------------------------------------------------------------- 异质性检验
    print("[4/4] 基模型异质性检验", flush=True)
    names = cls_av + reg_av
    corr = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            corr.loc[a, b] = spearmanr(oof_s[a], oof_s[b]).correlation
    corr.round(4).to_csv(OUT / "stage1_base_correlation.csv", encoding="utf-8-sig")
    hard = hard_single
    disagree = pd.DataFrame(index=cls_av, columns=cls_av, dtype=float)
    for a in cls_av:
        for b in cls_av:
            disagree.loc[a, b] = float(np.mean(hard[a] != hard[b]))
    disagree.round(4).to_csv(OUT / "stage1_base_disagreement.csv", encoding="utf-8-sig")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "stage1_ensemble.csv", index=False, encoding="utf-8-sig")
    dump_json({"leakage_checks": checks,
               "baseline": {"model": best_single_name,
                            "oof_qwk": single_q[best_single_name],
                            "note": "配对 bootstrap 1000 次，切点固定为全训练集 OOF 学得的一套"},
               "corr_min_offdiag": float(corr.where(~np.eye(len(names), dtype=bool)).min().min()),
               "corr_pair_list": {f"{a}~{b}": float(corr.loc[a, b])
                                  for i, a in enumerate(names) for b in names[i + 1:]}},
              OUT / "stage1_ensemble_check.json")
    print("\n" + res[["ensemble", "cv_qwk_mean", "cv_qwk_std", "n_base"]].to_string(index=False))


if __name__ == "__main__":
    main()
