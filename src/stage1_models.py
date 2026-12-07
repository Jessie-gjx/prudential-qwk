"""Stage-1 主实验：10 个传统模型 × 训练集内部 5 折交叉验证。

协议（与 split.py 一致）：
    训练集 85%（50,473 行）
      ├─ 超参搜索：RandomizedSearchCV + StratifiedKFold(5, shuffle)，打分 = neg_MAE
      ├─ 模型比较：嵌套 5 折 CV 的 QWK（每折切点在该折训练部分的内层 3 折 OOF 上学）
    测试集 15%（8,908 行）
      └─ 每个模型评一次，只作验收；最终模型的挑选**只看 CV**

与旧版差异：
    1. 没有"选择集"。模型比较走 CV，测试集只出一次数字。
    2. 分类线的调参打分改为「概率期望的 MAE」（= 最终输出路线的代理损失），
       不再是 argmax 硬标签的 MAE——避免用一条不用的输出路线去挑超参。
    3. 分类线新增 GBDT（sklearn HistGradientBoosting）与 XGBoost；
       删掉 KNN / 单棵决策树 / 朴素贝叶斯 / Nystroem-SVM（旧榜尾方法）。

用法：
    python src/stage1_models.py                 # 全部
    python src/stage1_models.py --only GBDT分类  # 单个
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import (OUT, apply_cuts, dump_json, fit_cuts, qwk)  # noqa: E402

import lightgbm as lgb
import xgboost as xgb
from split import (N_FOLDS, N_FOLDS_INNER, SEED, cv_splitter, inner_splitter,
                   make_split)

N_JOBS = int(os.environ.get("S1_JOBS", 4))
SEARCH_JOBS = int(os.environ.get("S1_SEARCH_JOBS", 3))
PRED_S1 = OUT / "preds_s1"
TUNING = OUT / "stage1_tuning"
ROWS = OUT / "stage1_rows"
ROWS_BAK = OUT / "stage1_rows_bak"
for _d in (PRED_S1, TUNING, ROWS):
    _d.mkdir(parents=True, exist_ok=True)

MODELS: dict[str, dict] = {}


def add(name, family, builder, space, n_iter, loss, route, note):
    MODELS[name] = dict(name=name, family=family, builder=builder, space=space,
                        n_iter=n_iter, loss=loss, route=route, note=note)


class XGBCls(BaseEstimator, ClassifierMixin):
    """XGBoost 3.x 要求标签从 0 开始，这里把 1-8 平移成 0-7 再平移回来。

    predict_proba 的列顺序固定为类别 1..8（因为训练标签被固定映射为 0..7）。
    """

    def __init__(self, **kw):
        self.kw = kw

    def get_params(self, deep=True):
        return dict(self.kw)

    def set_params(self, **p):
        self.kw.update(p)
        return self

    def fit(self, X, y, **kw):
        self.model_ = xgb.XGBClassifier(**self.kw)
        self.model_.fit(np.asarray(X), np.asarray(y) - 1)
        self.classes_ = np.arange(1, 9)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X) + 1


# ------------------------------------------------------------------ 分类线
add("逻辑回归", "cls",
    lambda pre: Pipeline([("pre", pre), ("m", LogisticRegression(max_iter=3000))]),
    {"m__C": loguniform(1e-3, 20)}, 8,
    "优化目标 multinomial 交叉熵（对数损失）", "概率期望 + 切点",
    "线性软分类基线：8 类 softmax")

add("随机森林分类", "cls",
    lambda pre: Pipeline([("pre", pre), ("m", RandomForestClassifier(
        n_estimators=300, n_jobs=N_JOBS, random_state=SEED))]),
    {"m__max_depth": [None, 14, 20, 28], "m__min_samples_leaf": [1, 3, 6, 12],
     "m__max_features": ["sqrt", 0.25, 0.5]}, 6,
    "优化目标 Gini 不纯度（分类树的分裂准则）", "概率期望 + 切点",
    "Bagging 集成：300 棵分类树投票")

add("GBDT分类", "cls",
    lambda pre: Pipeline([("pre", pre), ("m", HistGradientBoostingClassifier(
        max_iter=300, early_stopping=True, n_iter_no_change=20,
        validation_fraction=0.1, random_state=SEED))]),
    {"m__learning_rate": [0.03, 0.05, 0.08], "m__max_leaf_nodes": [15, 31, 63],
     "m__min_samples_leaf": [20, 50, 100], "m__l2_regularization": loguniform(1e-3, 10.0),
     "m__max_bins": [128, 255]}, 6,
    "优化目标 多分类对数损失（每轮为 8 个类各拟合一棵树）", "概率期望 + 切点",
    "★新增：sklearn 直方图梯度提升（GBDT），与 LightGBM 同族不同实现")

add("XGBoost分类", "cls",
    lambda pre: Pipeline([("pre", pre), ("m", XGBCls(
        objective="multi:softprob", tree_method="hist", n_estimators=400,
        learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
        reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbosity=0))]),
    {"m__n_estimators": [300, 500], "m__learning_rate": [0.03, 0.05, 0.1],
     "m__max_depth": [4, 6, 8], "m__min_child_weight": [10, 50, 120],
     "m__colsample_bytree": [0.5, 0.7, 0.9], "m__subsample": [0.7, 0.9]}, 6,
    "优化目标 softmax 交叉熵 + L2 叶子正则", "概率期望 + 切点",
    "★新增：XGBoost（level-wise GBDT），与 LightGBM 对照")

add("LightGBM分类", "cls",
    lambda pre: Pipeline([("pre", pre), ("m", lgb.LGBMClassifier(
        n_jobs=N_JOBS, random_state=SEED, verbose=-1))]),
    {"m__n_estimators": [400, 600], "m__learning_rate": [0.03, 0.05, 0.08],
     "m__num_leaves": [31, 63, 127], "m__min_child_samples": [20, 60, 120],
     "m__colsample_bytree": [0.6, 0.8]}, 5,
    "优化目标 多分类交叉熵（leaf-wise 生长）", "概率期望 + 切点",
    "旧冠军线：LightGBM 多分类（8 类 × 数千棵树，搜索预算压到 5 组）")

# ------------------------------------------------------------------ 回归线
add("Ridge回归", "reg",
    lambda pre: Pipeline([("pre", pre), ("m", Ridge())]),
    {"m__alpha": loguniform(1e-2, 1e3)}, 8,
    "优化目标 平方损失（L2 正则）", "连续分数 + 切点",
    "线性回归基线：把 1-8 当连续值")

add("随机森林回归", "reg",
    lambda pre: Pipeline([("pre", pre), ("m", RandomForestRegressor(
        n_estimators=300, n_jobs=N_JOBS, random_state=SEED))]),
    {"m__max_depth": [None, 14, 20, 28], "m__min_samples_leaf": [1, 3, 6, 12],
     "m__max_features": ["sqrt", 0.25, 0.5]}, 6,
    "优化目标 平方误差（回归树的分裂准则）", "连续分数 + 切点",
    "Bagging 集成：300 棵回归树平均")

add("GBDT回归", "reg",
    lambda pre: Pipeline([("pre", pre), ("m", HistGradientBoostingRegressor(
        max_iter=300, early_stopping=True, n_iter_no_change=20,
        validation_fraction=0.1, random_state=SEED))]),
    {"m__learning_rate": [0.03, 0.05, 0.08], "m__max_leaf_nodes": [15, 31, 63],
     "m__min_samples_leaf": [20, 50, 100], "m__l2_regularization": loguniform(1e-3, 10.0),
     "m__max_bins": [128, 255]}, 6,
    "优化目标 平方损失（每轮拟合残差）", "连续分数 + 切点",
    "★新增：sklearn 直方图 GBDT 回归")

add("XGBoost回归", "reg",
    lambda pre: Pipeline([("pre", pre), ("m", xgb.XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=400,
        learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
        reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED, verbosity=0))]),
    {"m__n_estimators": [300, 500], "m__learning_rate": [0.03, 0.05, 0.1],
     "m__max_depth": [4, 6, 8], "m__min_child_weight": [10, 50, 120],
     "m__colsample_bytree": [0.5, 0.7, 0.9], "m__subsample": [0.7, 0.9]}, 6,
    "优化目标 平方损失 + L2 叶子正则", "连续分数 + 切点",
    "★新增：XGBoost 回归（公开头部方案的常用基座）")

add("LightGBM回归", "reg",
    lambda pre: Pipeline([("pre", pre), ("m", lgb.LGBMRegressor(
        n_jobs=N_JOBS, random_state=SEED, verbose=-1))]),
    {"m__n_estimators": [400, 700], "m__learning_rate": [0.03, 0.05, 0.1],
     "m__num_leaves": [31, 63, 127], "m__min_child_samples": [20, 60, 120],
     "m__colsample_bytree": [0.5, 0.7, 0.9], "m__subsample": [0.8, 1.0]}, 8,
    "优化目标 L2 损失（leaf-wise 生长）", "连续分数 + 切点",
    "旧最强回归线")


# ------------------------------------------------------------------ 工具
def _safe(name: str) -> str:
    return (name.replace("(", "").replace(")", "").replace(" ", "_")
            .replace("/", "_"))


def expected_scorer(est, X, y):
    """分类线的调参打分：概率期望（= 最终输出路线的连续分数）的负 MAE。"""
    p = est.predict_proba(X)
    return -float(mean_absolute_error(y, p @ est.classes_))


def score_of(est, X, family):
    if family == "cls":
        return est.predict_proba(X) @ est.classes_
    return est.predict(X)


def oof_score(spec, pre, params, X, y, splitter):
    """给定折划分器，返回样本外连续分数（分类线同时返回 OOF 概率）。"""
    fam = spec["family"]
    n = len(X)
    s = np.zeros(n, dtype=float)
    p = None
    if fam == "cls":
        p = np.zeros((n, 8), dtype=np.float32)
    classes = np.arange(1, 9)
    for tr_idx, va_idx in splitter.split(X, y):
        est = spec["builder"](pre).set_params(**params)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        if fam == "cls":
            prob = est.predict_proba(X.iloc[va_idx])
            order = [list(est.classes_).index(c) for c in classes]
            p[np.ix_(va_idx, np.arange(8))] = prob[:, order].astype(np.float32)
        s[va_idx] = score_of(est, X.iloc[va_idx], fam)
    return s, p


def nested_cv(spec, pre, params, X, y):
    """嵌套 5 折：外层评估，内层 3 折只为在该折训练部分学切点。"""
    fam, name = spec["family"], spec["name"]
    outer, inner = cv_splitter(), inner_splitter()
    n = len(X)
    oof_s = np.zeros(n, dtype=float)
    oof_p = np.zeros((n, 8), dtype=np.float32) if fam == "cls" else None
    fold_scores, fold_cuts = [], []
    for k, (tr_idx, va_idx) in enumerate(outer.split(X, y), 1):
        Xa, ya = X.iloc[tr_idx], y.iloc[tr_idx]
        Xb, yb = X.iloc[va_idx], y.iloc[va_idx]

        inner_s, inner_p = oof_score(spec, pre, params, Xa, ya, inner)
        cuts = fit_cuts(ya, inner_s, n_restarts=2, seed=SEED + k)

        est = spec["builder"](pre).set_params(**params)
        est.fit(Xa, ya)
        if fam == "cls":
            prob = est.predict_proba(Xb)
            order = [list(est.classes_).index(c) for c in np.arange(1, 9)]
            oof_p[np.ix_(va_idx, np.arange(8))] = prob[:, order].astype(np.float32)
        s = score_of(est, Xb, fam)
        oof_s[va_idx] = s
        fold_scores.append(qwk(yb, apply_cuts(s, cuts)))
        fold_cuts.append([float(c) for c in cuts])
        print(f"      折{k}: n_train={len(Xa)} QWK={fold_scores[-1]:.4f}", flush=True)
    return oof_s, oof_p, fold_scores, fold_cuts


def run_one(name: str) -> dict:
    spec = MODELS[name]
    t0 = time.time()
    X_tr, _, y_tr, _, pre, info = make_split()
    fam = spec["family"]
    scoring = expected_scorer if fam == "cls" else "neg_mean_absolute_error"
    print(f"\n[{name}] 搜索：{spec['n_iter']} 组 × 5 折，打分={scoring if isinstance(scoring, str) else 'neg_expected_MAE'}", flush=True)

    base = spec["builder"](pre)
    search = RandomizedSearchCV(base, spec["space"], n_iter=spec["n_iter"],
                               cv=cv_splitter(), scoring=scoring,
                               n_jobs=SEARCH_JOBS, random_state=SEED, refit=True,
                               return_train_score=True)
    ts = time.time()
    search.fit(X_tr, y_tr)
    search_s = time.time() - ts
    params = {k: (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    print(f"    搜索完成 {search_s:.0f}s  best CV MAE={-search.best_score_:.4f}  {params}", flush=True)

    cv = pd.DataFrame(search.cv_results_)
    log = cv[["mean_test_score", "mean_train_score", "std_test_score",
              "rank_test_score", "params"]].copy()
    log[["mean_test_score", "mean_train_score"]] = -log[["mean_test_score", "mean_train_score"]]
    log.sort_values("rank_test_score").to_csv(
        TUNING / f"{_safe(name)}.csv", index=False, encoding="utf-8-sig")

    print("    嵌套 5 折 QWK ...", flush=True)
    tn = time.time()
    oof_s, oof_p, fold_scores, fold_cuts = nested_cv(spec, pre, params, X_tr, y_tr)
    nested_s = time.time() - tn

    cuts = fit_cuts(y_tr, oof_s, n_restarts=3, seed=SEED)
    est = spec["builder"](pre).set_params(**params)
    est.fit(X_tr, y_tr)
    # 本地没有留出测试集：这里不再产出 test 预测，submission 由 predict_kaggle.py
    # 用同一份训练集 + cuts 生成。
    if fam == "cls":
        prob_tr = est.predict_proba(X_tr)
        order = [list(est.classes_).index(c) for c in np.arange(1, 9)]
        np.save(PRED_S1 / f"{_safe(name)}_train_proba.npy", prob_tr[:, order].astype(np.float32))
    np.save(PRED_S1 / f"{_safe(name)}_oof.npy", oof_s)
    np.save(PRED_S1 / f"{_safe(name)}_oof_proba.npy", oof_p)

    row = {
        "model": name, "family": "分类" if fam == "cls" else "回归",
        "route": spec["route"], "loss": spec["loss"],
        "cv_qwk_mean": float(np.mean(fold_scores)),
        "cv_qwk_std": float(np.std(fold_scores)),
        "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in fold_scores),
        "cv_mae": float(mean_absolute_error(y_tr, oof_s)),
        "cv_spearman": float(spearmanr(y_tr, oof_s).correlation),
        "n_iter": spec["n_iter"],
        "space": json.dumps({k: str(v) for k, v in spec["space"].items()},
                            ensure_ascii=False),
        "params": json.dumps(params, ensure_ascii=False, default=str),
        "best_cv_mae": float(-search.best_score_),
        "search_seconds": round(search_s, 1),
        "nested_seconds": round(nested_s, 1),
        "cutpoints": json.dumps([round(float(c), 4) for c in cuts]),
        "fold_cuts": json.dumps(fold_cuts),
        "note": spec["note"],
        "seconds": round(time.time() - t0, 1),
    }
    print(f"    CV QWK={row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f} | "
          f"切点={[round(float(c),2) for c in cuts]}", flush=True)
    dump_json(row, ROWS / f"{_safe(name)}.json")
    # 冗余备份：并行跑多个进程时曾出现过 rows 目录里的 json 被外部清掉的情况。
    # 备份目录用 ASCII 文件名（下标），audit 在主目录缺行时回落到这里。
    idx = sorted(MODELS).index(name) if name in MODELS else 0
    ROWS_BAK.mkdir(parents=True, exist_ok=True)
    dump_json(row, ROWS_BAK / f"m{idx:02d}.json")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="忽略已有行，强制重跑")
    args = ap.parse_args()
    names = args.only or list(MODELS)
    rows = []
    for i, name in enumerate(names, 1):
        print(f"\n=== [{i}/{len(names)}] {name} ===", flush=True)
        done = ROWS / f"{_safe(name)}.json"
        if done.exists() and not args.force:
            print(f"    已有结果行，跳过（--force 可重跑）", flush=True)
            rows.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        rows.append(run_one(name))
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "stage1_models_part.csv", index=False, encoding="utf-8-sig")
    print("\n" + pd.DataFrame(rows)[["model", "cv_qwk_mean", "cv_qwk_std"]]
          .sort_values("cv_qwk_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
