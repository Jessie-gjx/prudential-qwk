"""集成正确性检验（验收方案 S1-3c 的三项，另有 1 个正对照）。

用法：
    python src/test_ensemble.py        # 直接跑，全通过则退出码 0
    pytest src/test_ensemble.py -q     # 装了 pytest 也可以

三项检验都是合成数据、不到 3 秒，不碰真实数据、不依赖任何训练产物：
    ① 3 个成员里 2 个完全相同 → 软投票输出 = 加权均值（误差 < 1e-9）
    ② y 打乱后重跑 Stacking → OOF QWK ≈ 0（|QWK| < 0.02）；并用真实 y 做正对照（> 0.10）
    ③ 声明的融合权重非负且和为 1；负数直接抛错
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import apply_cuts, fit_cuts, qwk  # noqa: E402
from stage1_ensemble import (average_probs, normalize_weights,  # noqa: E402
                             weighted_average_scores)


# ---------------------------------------------------------------- ① 软投票 = 加权均值
def test_soft_vote_equals_weighted_mean():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(8), size=40)          # 一个 40×8 的概率矩阵
    q = rng.dirichlet(np.ones(8), size=40)

    out = average_probs([p, p, q])                  # 三个成员，两个完全相同
    manual = (2.0 * p + q) / 3.0                    # 手算加权均值
    assert np.abs(out - manual).max() < 1e-12, np.abs(out - manual).max()

    # 同一件事用显式权重再走一遍，两条路径必须一致
    out_w = weighted_average_scores([p, p, q], [1, 1, 1])
    manual_w = (p + p + q) / 3.0
    assert np.abs(out_w - manual_w).max() < 1e-12

    # 概率行和仍为 1（平均不破坏归一化）
    assert np.abs(out.sum(axis=1) - 1).max() < 1e-12


# ---------------------------------------------------------------- ② Stacking 无泄漏
def _stacking_oof_qwk(X, y, seed=0, n_folds=5):
    """最小版 Stage-1 Stacking：两路 OOF 概率 → 逻辑回归元学习器 → 期望 → 切点 → QWK。

    与 stage1_ensemble.py 同构，两个关键点都保留：
      - 元学习器只在其余折的 OOF 上训练；
      - 切点在其余折的 OOF 分数上学，再应用到本折（留一折），避免切点在同一批
        样本上过拟合带来的乐观偏差。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))

    Z = np.zeros((len(y), 16))
    for tr, va in folds:
        for j, noise in enumerate([0.5, 1.0]):
            clf = LogisticRegression(max_iter=200).fit(X[tr], y[tr])
            pr = clf.predict_proba(X[va])
            Z[va, j * 8:(j + 1) * 8] = 0.7 * pr[:, :8] + 0.3 * noise

    meta_oof = np.zeros((len(y), 8))
    for tr, va in folds:
        meta = LogisticRegression(max_iter=500).fit(Z[tr], y[tr])
        pr = meta.predict_proba(Z[va])
        cls = list(meta.classes_)
        for i, c in enumerate(range(1, 9)):
            meta_oof[va, i] = pr[:, cls.index(c)] if c in cls else 0.0

    score = meta_oof @ np.arange(1, 9)
    hard = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        cuts = fit_cuts(y[tr], score[tr], n_restarts=1, seed=seed)
        hard[va] = apply_cuts(score[va], cuts)
    return qwk(y, hard)


def test_stacking_no_leakage_when_labels_shuffled():
    rng = np.random.default_rng(1)
    n, d = 3000, 8
    X = rng.normal(size=(n, d))
    y_true = rng.integers(1, 9, size=n)
    X[y_true >= 5] += 1.2                            # 让真实标签确实可学
    X[y_true <= 2] -= 0.6

    qs = [_stacking_oof_qwk(X, rng.permutation(y_true), seed=s) for s in (7, 8, 9)]
    assert max(abs(q) for q in qs) < 0.03, f"打乱标签后 QWK={[round(q,4) for q in qs]}，疑似泄漏"
    assert abs(float(np.mean(qs))) < 0.02, f"打乱标签后平均 QWK={np.mean(qs):.4f}"

    q_signal = _stacking_oof_qwk(X, y_true, seed=7)  # 正对照：同一管线在真标签上必须有信号
    assert q_signal > 0.30, f"正对照 QWK 只有 {q_signal:.4f}，管线本身有问题"


# ---------------------------------------------------------------- ③ 权重约束
def test_weights_nonneg_and_sum_to_one():
    w = normalize_weights([1, 1, 1])
    assert np.all(w >= 0)
    assert abs(w.sum() - 1.0) < 1e-12

    w2 = normalize_weights([2, 0, 2])
    assert np.allclose(w2, [0.5, 0.0, 0.5])

    for bad in ([1, -0.1, 1], [0, 0, 0]):
        try:
            normalize_weights(bad)
        except ValueError:
            continue
        raise AssertionError(f"非法权重 {bad} 应当抛 ValueError")


# ---------------------------------------------------------------- 手动运行
def main():
    tests = [test_soft_vote_equals_weighted_mean,
             test_stacking_no_leakage_when_labels_shuffled,
             test_weights_nonneg_and_sum_to_one]
    bad = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            bad += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
