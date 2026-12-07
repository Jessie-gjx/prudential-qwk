"""补跑缺失的 3 个模型（2026-12-07 17:11~18:00 三个后台进程被静默杀掉，无 Traceback）。

    python src/stage1_fill_missing.py 随机森林回归     # 参数已知，只补嵌套 5 折
    python src/stage1_fill_missing.py LightGBM分类 3   # 小预算搜索 3 组 + 嵌套 5 折
    python src/stage1_fill_missing.py 随机森林分类 3

协议不变：85/15 划分（seed=42, stratify）、外层 StratifiedKFold(5, shuffle, 42)、
切点只在训练集 OOF 上按内层 3 折学。只是把搜索预算压到 3 组，并在 row 的
n_iter 字段如实记录，审计表会照实写出来。
"""
from __future__ import annotations

import os

os.environ.setdefault("S1_JOBS", "6")

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV  # noqa: E402
from split import SEED, cv_splitter, make_split  # noqa: E402

import stage1_models as S  # noqa: E402
import stage1_resume as R  # noqa: E402


def small_search(name: str, n_iter: int) -> None:
    spec = S.MODELS[name]
    X_tr, _, y_tr, _, pre, info = make_split()
    scoring = S.expected_scorer if spec["family"] == "cls" else "neg_mean_absolute_error"
    print(f"\n[{name}] 小预算搜索 {n_iter} 组 × 5 折（scoring={scoring}）", flush=True)
    t = time.time()
    search = RandomizedSearchCV(spec["builder"](pre), spec["space"], n_iter=n_iter,
                                cv=cv_splitter(), scoring=scoring,
                                n_jobs=2, random_state=SEED, refit=True,
                                return_train_score=True)
    search.fit(X_tr, y_tr)
    sec = time.time() - t
    params = {k: (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    cv = pd.DataFrame(search.cv_results_)
    if "mean_test_score" in cv:
        cv[["mean_test_score", "mean_train_score"]] = -cv[["mean_test_score", "mean_train_score"]]
    (OUT / "stage1_tuning").mkdir(exist_ok=True)
    cv.sort_values("rank_test_score").to_csv(
        OUT / "stage1_tuning" / f"{S._safe(name)}.csv", index=False, encoding="utf-8-sig")
    print(f"    搜索完成 {sec:.0f}s best {params}", flush=True)
    R.run(name, params, n_iter, sec)


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit("用法: 模型名 [搜索组数]")
    name = args[0]
    n_iter = int(args[1]) if len(args) > 1 else 6
    if name in R.KNOWN:
        params, it, sec = R.KNOWN[name]
        print(f"[{name}] 沿用已完成搜索的参数（{it} 组），只补嵌套 5 折", flush=True)
        R.run(name, params, it, sec)
    else:
        small_search(name, n_iter)


if __name__ == "__main__":
    main()
