"""数据划分与交叉验证协议的唯一入口。

协议（方案 A：训练集 + 测试集，两份带标签的本地数据）：

    data/train.csv 59,381 行
      ├── 训练集 85%  50,473 行  ← 选超参 / 比模型 / 学切点，全在内部 5 折 CV
      └── 测试集 15%   8,908 行  ← 只由 evaluate_test.py 评一次，评完封存

    data/test.csv 19,765 行（无 Response） ← 59,381 全量重训后出 submission

"验证集"不是第三份数据，是训练集内部的 5 折：外层 5 折评估，内层 3 折只为在该折
训练部分学 7 个切点。切点一律在折内学，绝不在测试集上学。

函数：
    split_xy(X, y)      切成 训练 / 测试
    make_split(df)      返回 X_tr, X_te, y_tr, y_te, pre, info（主入口）
    make_full(df)       全部 59,381 行，仅用于最终 Kaggle 提交重训
    cv_splitter()       外层 5 折
    inner_splitter()    内层 3 折（折内学切点）
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from common import add_features, build_xy, load_raw  # noqa: E402

SEED = 42
TEST_SIZE = 0.15          # 8,908 行，与旧三层方案的本地测试集同规模
N_FOLDS = 5               # 外层交叉验证：模型比较 + QWK 评估
N_FOLDS_INNER = 3         # 内层交叉验证：每折内部学 7 个切点
HAS_HOLDOUT = True        # 本地留出带标签的测试集


def split_xy(X, y, test_size=TEST_SIZE, seed=SEED):
    """切成 训练 / 测试 两份（分层，同一 seed）。切分只在这里发生。"""
    return train_test_split(X, y, test_size=test_size, random_state=seed,
                            stratify=y)


def make_split(df=None, test_size=TEST_SIZE, seed=SEED):
    """返回 X_tr, X_te, y_tr, y_te, pre, info。

    建模脚本只该用训练部分，解包成 `X_tr, _, y_tr, _, pre, info`。
    X_te / y_te 只允许 evaluate_test.py 在模型锁定后使用一次。
    """
    if df is None:
        df = add_features(load_raw())
    X, y, pre, info = build_xy(df)
    X_tr, X_te, y_tr, y_te = split_xy(X, y, test_size=test_size, seed=seed)
    info["sizes"] = {"train": len(X_tr), "test": len(X_te)}
    return X_tr, X_te, y_tr, y_te, pre, info


def make_full(df=None):
    """全部 59,381 行，仅用于最终 Kaggle 提交重训（超参已锁定，不参与任何选择）。"""
    if df is None:
        df = add_features(load_raw())
    X, y, pre, info = build_xy(df)
    info["sizes"] = {"full": len(X)}
    return X, y, pre, info


def cv_splitter(n_splits=N_FOLDS, seed=SEED):
    """外层交叉验证：分层 + 洗牌。用于模型比较与 QWK 评估。"""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def inner_splitter(n_splits=N_FOLDS_INNER, seed=SEED):
    """内层交叉验证：在某一折的训练部分里再切，仅用于学切点。"""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def fingerprint(arr) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.md5(a.tobytes()).hexdigest()[:12]
