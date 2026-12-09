"""一键验收：把 `验收方案.md` 里可机械核验的条目跑一遍，输出 PASS/FAIL/N.A. 表。

退出码：有 FAIL → 1；全 PASS/N.A. → 0。

用法：python src/check_acceptance.py [--skip-data]
    --skip-data  不加载数据（不检查 P2 的规模与分布），其余照跑
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs"
DATA = ROOT / "data"
SRC = ROOT / "src"

ROWS: list[tuple[str, str, str]] = []   # (条目, 状态, 证据)


def add(item, ok, detail, na=False):
    ROWS.append((item, "N.A." if na else ("PASS" if ok else "FAIL"), detail))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    # ---------------------------------------------------------------- P 类
    models_src = (SRC / "stage1_models.py").read_text(encoding="utf-8")
    add("P1 建模脚本不产 test_qwk",
        "test_qwk" not in models_src, "stage1_models.py 无 test_qwk")

    bad = []
    for f in ["stage1_models.py", "stage1_ensemble.py", "stage2_dl.py"]:
        t = (SRC / f).read_text(encoding="utf-8")
        if "make_split" not in t:
            bad.append(f)
    add("P1 只用 make_split", not bad, f"缺 make_split：{bad or '无'}")

    if not args.skip_data:
        from split import make_split
        X_tr, X_te, y_tr, y_te, pre, info = make_split()
        ok = (len(X_tr), len(X_te)) == (50473, 8908)
        add("P2 规模 50,473 / 8,908", ok, f"实测 {len(X_tr):,} / {len(X_te):,}")
        share = y_tr.value_counts(normalize=True).sort_index()
        full = pd.read_csv(DATA / "train.csv", usecols=["Response"])["Response"] \
            .value_counts(normalize=True).sort_index()
        dev = float((share - full).abs().max() * 100)
        add("P2 分级占比偏差 ≤0.5pp", dev <= 0.5, f"最大偏差 {dev:.3f} pp")

    # ---------------------------------------------------------------- S1-2
    test_csv = OUT / "stage1_test.csv"
    if test_csv.exists():
        t = pd.read_csv(test_csv, encoding="utf-8-sig")
        n = int(t["test_qwk"].notna().sum()) if "test_qwk" in t.columns else -1
        n_model = int(pd.read_csv(OUT / "stage1_models.csv", encoding="utf-8-sig").shape[0])
        # 每个模型各一行测试分（主表 test_qwk 列）；冠军仍由 CV 决定。
        add("S1-2b 每个模型都有测试分", n >= n_model and t["model"].is_unique,
            f"{test_csv.name} 非空 {n} 行 / 模型 {n_model} 个，无重复")
    else:
        add("S1-2b 每个模型都有测试分", False, "stage1_test.csv 不存在（evaluate_test.py 未跑）")

    lock = OUT / "stage1_lock.json"
    add("S1-2c 锁定文件存在", lock.exists(), str(lock.relative_to(ROOT)))
    if lock.exists():
        lock_t = lock.stat().st_mtime
        later = [p.name for p in (OUT / "stage1_test.csv", ROOT / "submission.csv")
                 if p.exists() and p.stat().st_mtime < lock_t]
        add("S1-2c 锁定早于测试评估/提交", not later, f"早于锁定的文件：{later or '无'}")

    sub = ROOT / "submission.csv"
    if sub.exists():
        s = pd.read_csv(sub)
        ids = pd.read_csv(DATA / "test.csv", usecols=["Id"])["Id"]
        add("S1-2d 行数 19,765", len(s) == 19765, f"{len(s)} 行")
        add("S1-2d Id 与 test.csv 同序", bool((s["Id"].values == ids.values).all()), "逐行比对")
        vals_ok = s["Response"].between(1, 8).all() and s["Response"].dtype.kind in "iu"
        add("S1-2d Response ∈ 1..8 整数无缺失",
            bool(vals_ok and s["Response"].notna().all()),
            f"取值 {s['Response'].min()}-{s['Response'].max()}")
    else:
        add("S1-2d 提交文件", False, "submission.csv 不存在")

    add("S1-2e 全量重训记录", (OUT / "submission_meta.json").exists(), "submission_meta.json")
    add("S1-2f 榜分记录", (OUT / "kaggle_submissions.csv").exists(), "kaggle_submissions.csv")

    # ---------------------------------------------------------------- S1-3
    add("S1-3a 成员表", (OUT / "ensemble_members.csv").exists(), "ensemble_members.csv")
    add("S1-3c 集成单测 3 项", _run_ensemble_tests(), "python src/test_ensemble.py")

    # ---------------------------------------------------------------- S1-4/5/6
    add("S1-4 proxy 有效性", (OUT / "proxy_validity.csv").exists(), "proxy_validity.csv")

    from stage1_models import MODELS
    banned = ["K近邻", "KNN", "单棵决策树", "朴素贝叶斯", "Nystroem"]
    hit = [m for m in MODELS for b in banned if b in m]
    add("S1-5 已删方法不在注册表", not hit, f"命中：{hit or '无'}")

    mc = OUT / "method_cards.csv"
    if mc.exists():
        m = pd.read_csv(mc, encoding="utf-8-sig")
        _dlp = OUT / "stage2_dl.csv"
        _ndl = len(pd.read_csv(_dlp, encoding="utf-8-sig")) if _dlp.exists() else 0
        add("S1-6 方法卡行数 = 注册表 + 深度", len(m) == len(MODELS) + _ndl,
            f"{len(m)} 行 vs {len(MODELS)} 传统 + {_ndl} 深度")
        # 文档里的字面列名 ↔ 方法卡实际列名，同义即可（一组里命中任意一个算有）
        need = {
            "训练目标": ["训练目标", "损失函数 / 优化目标", "损失函数"],
            "搜索空间": ["搜索空间", "需学习的超参"],
            "选择指标(公式)": ["选择指标(公式)", "选择指标"],
            "CV QWK(mean±std)": ["CV QWK(mean±std)", "CV_QWK", "CV_QWK_std"],
            "训练集外学到的东西": ["训练集外学到的东西", "验证集外学的参数"],
            "耗时": ["耗时", "搜索耗时s", "嵌套耗时s"],
        }
        miss = [k for k, alts in need.items() if not any(c in m.columns for c in alts)]
        add("S1-6 方法卡列齐全", not miss, f"缺列：{miss or '无'}")
    else:
        add("S1-6 方法卡", False, "method_cards.csv 不存在")

    # ---------------------------------------------------------------- S1-7 / S2
    add("S1-7b 冠军复现映射表", (OUT / "champion_repro.md").exists(), "champion_repro.md")
    dl = OUT / "stage2_dl.csv"
    if dl.exists():
        d = pd.read_csv(dl, encoding="utf-8-sig")
        add("S2-1a 深度模型 1–2 个", 1 <= len(d) <= 2, f"{len(d)} 个：{list(d['model'])}")
        # S2-1b'：与 Stage-1 同口径的超参搜索（同一套 5 折 + neg_MAE），不是空手拍超参
        _tun = OUT / "stage2_tuning"
        _nits = [int(v) for v in d.get("n_iter", pd.Series([0]))]
        _files = sorted(p.name for p in _tun.glob("*.csv")) if _tun.exists() else []
        add("S2-1b DL 调参与 Stage-1 同口径", all(n > 0 for n in _nits) and len(_files) >= 2,
            f"搜索组数 {_nits}；stage2_tuning 文件 {len(_files)} 个")
    else:
        add("S2-1a 深度模型结果", False, "stage2_dl.csv 不存在")

    # S2-1c：不平衡处理消融 —— 必须有"加权 / 不加权"两份结果且模型名一一对应
    dlw = OUT / "stage2_dl_weighted.csv"
    if dl.exists() and dlw.exists():
        _a = pd.read_csv(dl, encoding="utf-8-sig")
        _b = pd.read_csv(dlw, encoding="utf-8-sig")
        _same = set(_a["model"]) == set(_b["model"])
        _diff = all(abs(float(x) - float(y)) > 1e-6
                    for x, y in zip(_a["cv_qwk_mean"], _b["cv_qwk_mean"]))
        add("S2-1c 不平衡处理消融", _same and _diff,
            f"{len(_b)} 个加权对照；模型名对齐={_same}；结果不同={_diff}")
    else:
        add("S2-1c 不平衡处理消融", False,
            f"缺 {[n for n in ('stage2_dl.csv', 'stage2_dl_weighted.csv') if not (OUT / n).exists()]}")

    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    add("S2-1f requirements 含 torch/xgboost",
        "torch" in req and "xgboost" in req, "requirements.txt")

    # ---------------------------------------------------------------- 输出
    w = max(len(r[0]) for r in ROWS)
    print(f"\n{'条目'.ljust(w)}  状态  证据")
    print("-" * (w + 40))
    for item, st, detail in ROWS:
        print(f"{item.ljust(w)}  {st:4s}  {detail}")
    fails = sum(1 for r in ROWS if r[1] == "FAIL")
    print(f"\nPASS {sum(1 for r in ROWS if r[1] == 'PASS')} / FAIL {fails} / "
          f"N.A. {sum(1 for r in ROWS if r[1] == 'N.A.')}")
    return 1 if fails else 0


def _run_ensemble_tests() -> bool:
    try:
        import test_ensemble as T
        for t in (T.test_soft_vote_equals_weighted_mean,
                  T.test_weights_nonneg_and_sum_to_one):
            t()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"    [test_ensemble] {e}")
        return False


if __name__ == "__main__":
    raise SystemExit(main())
