"""公共工具：数据加载、特征工程、QWK 指标与阈值(切点)优化。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PRED = OUT / "preds"
for _d in (OUT, FIG, PRED):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "Response"
CLASSES = np.arange(1, 9)


# ---------------------------------------------------------------- 数据
def load_raw(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "train.csv")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造少量有业务含义的派生特征（竞赛中的常见做法）。"""
    df = df.copy()
    kw = [c for c in df.columns if c.startswith("Medical_Keyword_")]
    med = [c for c in df.columns if c.startswith("Medical_History_")]
    fam = [c for c in df.columns if c.startswith("Family_Hist_")]
    emp = ["Employment_Info_1", "Employment_Info_4", "Employment_Info_6"]

    df["Medical_Keyword_Count"] = df[kw].sum(axis=1)          # 疾病关键词总数
    df["Medical_History_Missing"] = df[med].isna().sum(axis=1)  # 病史未填项数
    df["Family_Hist_Missing"] = df[fam].isna().sum(axis=1)
    df["Employment_Missing"] = df[emp].isna().sum(axis=1)
    df["BMI_x_Age"] = df["BMI"] * df["Ins_Age"]                # 体重与年龄交互
    df["Wt_over_Ht"] = df["Wt"] / df["Ht"].replace(0, np.nan)
    return df


def build_xy(df: pd.DataFrame):
    """返回 X, y, 预处理 ColumnTransformer, 特征分组信息。"""
    y = df[TARGET].astype(int)
    X = df.drop(columns=["Id", TARGET])

    cat = ["Product_Info_2"]
    num = [c for c in X.columns if c not in cat]

    # 去掉常量列（对模型零信息量）
    const = [c for c in num if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=const)
    num = [c for c in num if c not in const]

    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("sc", StandardScaler()),
                    ]
                ),
                num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="NA")),
                        (
                            "oh",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat,
            ),
        ],
        verbose_feature_names_out=False,
    )
    info = {"n_const_dropped": len(const), "const_cols": const, "n_num": len(num)}
    return X, y, pre, info


# ---------------------------------------------------------------- 指标
def qwk(y_true, y_pred) -> float:
    """二次加权 kappa，与 sklearn.cohen_kappa_score(labels=1..8) 数值等价。

    用 8×8 混淆矩阵的 bincount 实现，单次 ~0.5ms（sklearn 版 32ms）。
    切点搜索里 qwk 被调用上万次，这里的 60 倍加速是必要的。
    """
    n = 8
    yt = np.asarray(y_true, dtype=np.int64).ravel() - 1
    yp = np.asarray(y_pred, dtype=np.int64).ravel() - 1
    ok = (yt >= 0) & (yt < n) & (yp >= 0) & (yp < n)
    obs = np.bincount(yt[ok] * n + yp[ok], minlength=n * n).reshape(n, n)
    levels = np.arange(n)
    w = (levels[:, None] - levels[None, :]) ** 2 / (n - 1) ** 2
    total = obs.sum()
    if total == 0:
        return 0.0
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / total
    den = float((w * exp).sum())
    return float(1.0 - (w * obs).sum() / den) if den > 0 else 0.0


def apply_cuts(score: np.ndarray, cuts) -> np.ndarray:
    """把连续风险分数按切点映射回 1-8 级。"""
    return np.digitize(np.asarray(score), np.sort(np.asarray(cuts))) + 1


def _cuts_from_z(z: np.ndarray) -> np.ndarray:
    """把无约束向量重参数化为严格递增的切点：c0, c0+e^d1, ..."""
    return z[0] + np.concatenate(([0.0], np.cumsum(np.exp(z[1:]))))


def _z_from_cuts(cuts) -> np.ndarray:
    c = np.sort(np.asarray(cuts, dtype=float))
    d = np.maximum(np.diff(c), 1e-3)
    return np.concatenate(([c[0]], np.log(d)))


def fit_cuts(y_true, score, n_restarts: int = 3, seed: int = 0) -> np.ndarray:
    """在(样本外)连续分数上搜索 7 个切点，使 QWK 最大。

    这是本竞赛最关键的后处理：模型输出的是连续风险度，直接四舍五入到
    1-8 会严重损失 QWK，因为各等级样本量极不平衡。用重参数化保证切点
    严格递增，避免相邻等级被"压缩"成同一个值。
    """
    y_true = np.asarray(y_true)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)

    def neg(z):
        return -qwk(y_true, apply_cuts(score, _cuts_from_z(z)))

    base = np.percentile(score, np.arange(1, 8) * 100 / 8)
    starts = [_z_from_cuts(base)]
    for _ in range(n_restarts - 1):
        jitter = base + rng.normal(0, max(np.std(score) * 0.02, 1e-2), 7)
        starts.append(_z_from_cuts(jitter))

    best_c, best_v = None, np.inf
    for z0 in starts:
        res = minimize(neg, z0, method="Powell",
                       options={"maxiter": 20000, "xtol": 1e-6, "ftol": 1e-8})
        if res.fun < best_v:
            best_v, best_c = res.fun, _cuts_from_z(res.x)
    return np.sort(best_c)


def dump_json(obj, path: Path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)
