"""补跑被中断的三个模型：只做嵌套 CV 评估（超参已由同协议搜索确定），或小预算搜索。

    GBDT分类     搜索已完成（6 组），参数已知，只补嵌套 5 折 + 测试集
    XGBoost分类  未跑，3 组小预算搜索 + 嵌套 5 折
    随机森林回归  搜索已完成（6 组），参数已知，只补嵌套 5 折 + 测试集

行格式与 stage1_models.py 完全一致（同一个 stage1_rows/*.json 消费端）。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "8"

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, dump_json, fit_cuts, qwk  # noqa: E402
from split import SEED, cv_splitter, make_split  # noqa: E402

import stage1_models as S  # noqa: E402

S.N_JOBS = 8
ROWS = OUT / "stage1_rows"

KNOWN = {
    "GBDT分类": ({"m__l2_regularization": 0.24400607090817547, "m__learning_rate": 0.05,
                 "m__max_bins": 128, "m__max_leaf_nodes": 63,
                 "m__min_samples_leaf": 100}, 6, 2107.0),
    "随机森林回归": ({"m__min_samples_leaf": 1, "m__max_features": 0.25,
                   "m__max_depth": 28}, 6, 3196.0),
}

SMALL_SPACE = {
    "XGBoost分类": ({"m__n_estimators": [300, 500], "m__learning_rate": [0.05, 0.1],
                    "m__max_depth": [4, 6], "m__min_child_weight": [10, 60],
                    "m__colsample_bytree": [0.6, 0.8]}, 3),
}


def run(name, params, n_iter, search_s):
    spec = S.MODELS[name]
    X_tr, _, y_tr, _, pre, info = make_split()
    fam = spec["family"]
    t0 = time.time()
    print(f"\n[{name}] 参数 {params}；嵌套 5 折 ...", flush=True)
    oof_s, oof_p, fold_scores, fold_cuts = S.nested_cv(spec, pre, params, X_tr, y_tr)
    cuts = fit_cuts(y_tr, oof_s, n_restarts=3, seed=SEED)
    est = spec["builder"](pre).set_params(**params)
    est.fit(X_tr, y_tr)
    # 没有留出测试集：只缓存 OOF，Kaggle 预测由 predict_kaggle.py 现算
    np.save(S.PRED_S1 / f"{S._safe(name)}_oof.npy", oof_s)
    if fam == "cls":
        np.save(S.PRED_S1 / f"{S._safe(name)}_oof_proba.npy", oof_p)

    row = {"model": name, "family": "分类" if fam == "cls" else "回归",
           "route": spec["route"], "loss": spec["loss"],
           "cv_qwk_mean": float(np.mean(fold_scores)),
           "cv_qwk_std": float(np.std(fold_scores)),
           "cv_qwk_folds": " | ".join(f"{v:.4f}" for v in fold_scores),
           "cv_mae": float(mean_absolute_error(y_tr, oof_s)),
           "cv_spearman": float(spearmanr(y_tr, oof_s).correlation),
           "n_iter": n_iter,
           "space": json.dumps({k: str(v) for k, v in spec["space"].items()},
                               ensure_ascii=False),
           "params": json.dumps({k: (v.item() if hasattr(v, "item") else v)
                                 for k, v in params.items()}, default=str),
           "best_cv_mae": float(mean_absolute_error(y_tr, oof_s)),
           "search_seconds": search_s,
           "nested_seconds": round(time.time() - t0, 1),
           "cutpoints": json.dumps([round(float(c), 4) for c in cuts]),
           "fold_cuts": json.dumps(fold_cuts), "note": spec["note"],
           "seconds": round(search_s + time.time() - t0, 1)}
    dump_json(row, ROWS / f"{S._safe(name)}.json")
    print(f"  {name}: CV {row['cv_qwk_mean']:.4f}±{row['cv_qwk_std']:.4f}", flush=True)


def main():
    for name, (params, n_iter, sec) in KNOWN.items():
        run(name, params, n_iter, sec)
    for name, (space, n_iter) in SMALL_SPACE.items():
        spec = S.MODELS[name]
        X_tr, _, y_tr, _, pre, info = make_split()
        print(f"\n[{name}] 小预算搜索 {n_iter} 组 × 5 折", flush=True)
        t = time.time()
        search = RandomizedSearchCV(spec["builder"](pre), space, n_iter=n_iter,
                                   cv=cv_splitter(), scoring=S.expected_scorer,
                                   n_jobs=2, random_state=SEED, refit=True,
                                   return_train_score=True)
        search.fit(X_tr, y_tr)
        sec = time.time() - t
        params = {k: (v.item() if hasattr(v, "item") else v)
                  for k, v in search.best_params_.items()}
        cv = pd.DataFrame(search.cv_results_)
        cv[["mean_test_score", "mean_train_score"]] = -cv[["mean_test_score", "mean_train_score"]]
        cv.sort_values("rank_test_score").to_csv(
            OUT / "stage1_tuning" / f"{S._safe(name)}.csv", index=False,
            encoding="utf-8-sig")
        print(f"    搜索完成 {sec:.0f}s best {params}", flush=True)
        run(name, params, n_iter, sec)


if __name__ == "__main__":
    main()
