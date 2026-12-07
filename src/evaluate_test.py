"""测试集验收：每个模型在测试集上评一次，只作验收，不参与任何挑人。

流程：
    1. 从 outputs/stage1_rows/<模型>.json 读回 CV 阶段学到的超参与 7 个切点；
    2. 在训练集 50,473 行上重训（超参不再动）；
    3. 对测试集 8,908 行出分数，按切点映射成 1-8，算 QWK；
    4. 写 outputs/stage1_test.csv（逐模型）+ stage1_lock.json（CV 冠军的锁定凭据）。

规则：
    - 挑人只看 CV；这一列分数不回流到任何选择；
    - 同一模型已有记录时跳过，除非 --force；
    - 测试集只在这里被读，建模脚本一律不碰。

用法：
    python src/evaluate_test.py                        # 只评 CV 冠军（默认）
    python src/evaluate_test.py --all                  # 评全部模型，结果进主表 test_qwk 列
    python src/evaluate_test.py --model XGBoost回归    # 只评指定模型
    python src/evaluate_test.py --force                # 重评（覆盖已有记录）

说明：`--all` 是把每个模型在测试集上的泛化性一次性补齐，作为报告主表的
`test_qwk` 列。冠军仍由 CV 决定（不看这一列），锁定记录只写一次。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, apply_cuts, dump_json, qwk  # noqa: E402
import stage1_models as S  # noqa: E402
from split import make_split  # noqa: E402

ROWS = OUT / "stage1_rows"
LOCK = OUT / "stage1_lock.json"
RESULT = OUT / "stage1_test.json"
TABLE = OUT / "stage1_test.csv"


def _coerce(v):
    """JSON 里数值可能被存成字符串，这里还原。"""
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            return v
    return v


def load_rows() -> pd.DataFrame:
    rows = []
    for p in sorted(ROWS.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"model": r["model"], "cv_qwk_mean": r["cv_qwk_mean"],
                     "path": str(p), "row": r})
    if not rows:
        raise SystemExit(f"{ROWS} 里没有结果行，先跑 stage1_models.py")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true", help="评全部模型（主表 test_qwk 列）")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = load_rows().sort_values("cv_qwk_mean", ascending=False)
    done = {}
    if TABLE.exists() and not args.force:
        done = {r["model"]: r for r in
                pd.read_csv(TABLE, encoding="utf-8-sig").to_dict("records")}

    if args.model:
        hit = df[df["model"] == args.model]
        if hit.empty:
            raise SystemExit(f"{args.model} 不在 stage1_rows 里")
        targets = hit.to_dict("records")
    elif args.all:
        targets = df.to_dict("records")          # 已按 CV 降序，第 0 个即冠军
    else:
        targets = [df.iloc[0].to_dict()]

    X_tr, X_te, y_tr, y_te, pre, info = make_split()
    print(f"训练 {len(X_tr)} / 测试 {len(X_te)}；待评 {len(targets)} 个模型")

    # S1-2c：锁定必须早于任何一次测试集评估。这里先把候选模型写进 lock，
    # 再去碰测试集，保证 locked_at < 每一条 test 记录的时间戳。
    _t0 = df.iloc[0].to_dict()
    _params0 = {k: _coerce(v) for k, v in json.loads(_t0["row"]["params"]).items()}
    dump_json({"model": _t0["model"], "locked_at": datetime.now().isoformat(timespec="seconds"),
               "params_md5": hashlib.md5(json.dumps(_params0, sort_keys=True,
                                                   default=str).encode()).hexdigest()[:12],
               "params": {k: str(v) for k, v in _params0.items()},
               "cv_qwk_mean": float(_t0["row"]["cv_qwk_mean"])}, LOCK)
    print(f"已锁定 CV 冠军 {_t0['model']}（CV {_t0['row']['cv_qwk_mean']:.4f}）→ {LOCK.name}")

    rows, champion = [], None
    for t in targets:
        row, name = t["row"], t["model"]
        if name in done:
            rows.append(done[name])
            print(f"  {name}: 已有测试分 {done[name]['test_qwk']:.4f}，跳过")
            continue
        params = {k: _coerce(v) for k, v in json.loads(row["params"]).items()}
        cuts = np.array(json.loads(row["cutpoints"]), dtype=float)
        spec = S.MODELS[name]
        if champion is None:
            champion = (name, params, row)

        t0 = time.time()
        est = spec["builder"](pre).set_params(**params)
        est.fit(X_tr, y_tr)
        s_te = S.score_of(est, X_te, spec["family"])
        pred = apply_cuts(s_te, cuts)
        rec = {
            "model": name,
            "family": "分类" if spec["family"] == "cls" else "回归",
            "cv_qwk_mean": float(row["cv_qwk_mean"]),
            "cv_qwk_std": float(row["cv_qwk_std"]),
            "cv_qwk_folds": row["cv_qwk_folds"],
            "test_qwk": float(qwk(y_te, pred)),
            "test_qwk_naive": float(qwk(y_te, np.clip(np.rint(s_te), 1, 8).astype(int))),
            "test_mae": float(mean_absolute_error(y_te, s_te)),
            "test_spearman": float(spearmanr(y_te, s_te).correlation),
            "gap_cv_minus_test": float(row["cv_qwk_mean"]) - float(qwk(y_te, pred)),
            "cuts": json.dumps([round(float(c), 4) for c in cuts]),
            "params": json.dumps({k: str(v) for k, v in params.items()},
                                 ensure_ascii=False),
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(rec)
        print(f"  {name}: 测试 QWK {rec['test_qwk']:.4f}（CV {rec['cv_qwk_mean']:.4f}，"
              f"落差 {rec['gap_cv_minus_test']:+.4f}）{rec['seconds']:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")

    pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")

    _best = max(rows, key=lambda r: r["cv_qwk_mean"])
    _lock = json.loads(LOCK.read_text(encoding="utf-8"))
    print(f"\n锁定模型（CV 冠军）{_lock['model']}，CV {_lock['cv_qwk_mean']:.4f}"
          f"（测试 QWK {next((r['test_qwk'] for r in rows if r['model'] == _lock['model']), float('nan')):.4f}）")
    print(f"已评 {len(rows)} 个模型 → {TABLE.name}；测试集上最高的是 {_best['model']}"
          f"（{_best['test_qwk']:.4f}），但冠军仍由 CV 决定，未据此改选。")


if __name__ == "__main__":
    main()
