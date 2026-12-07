"""最终 Kaggle 提交：用全量 59,381 行重训 CV 冠军，对 data/test.csv 出预测。

挑选依据只看 CV（`stage1_models.csv` / `stage2_dl.csv` / `stage1_winner.csv` 里
`cv_qwk_mean` 最高者），测试集与 Kaggle test 均不参与选择。

产出：
    submission.csv                      Id,Response（1-8 整数，19,765 行）
    outputs/kaggle_submission_check.md  预测分布 vs 训练集标签分布 vs 本地测试集预测分布
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (DATA, OUT, add_features, apply_cuts, dump_json, fit_cuts, qwk)  # noqa: E402
from split import SEED, cv_splitter, make_full  # noqa: E402

import stage1_models as S  # noqa: E402


def pick_best():
    frames = []
    for f, col in [(OUT / "stage1_models.csv", "model"),
                   (OUT / "stage2_dl.csv", "model"),
                   (OUT / "stage1_winner.csv", "variant")]:
        if f.exists():
            d = pd.read_csv(f)
            d["source"] = f.name
            frames.append(d.rename(columns={col: "name"}))
    df = pd.concat(frames, ignore_index=True)
    best = df.loc[df["cv_qwk_mean"].idxmax()]
    return best, df


def submit_winner(name, best, df):
    """榜单范式（XGB 回归 / 有序二分类堆叠）的全量重训与提交。"""
    import stage1_winner as W
    import xgboost as xgb

    X, y, X_kaggle = W.champion_frame()
    y = y.values
    t0 = time.time()
    print(f"全量 {X.shape}，Kaggle 待预测 {len(X_kaggle)} 行；5 折 OOF 学切点 ...", flush=True)
    fid = np.zeros(len(X), dtype=int)
    for k, (_, va) in enumerate(cv_splitter().split(X, y), 1):
        fid[va] = k

    if name == "有序二分类堆叠(7×XGB)":
        Xf = X.astype(np.float32)
        base = dict(objective="binary:logistic", eta=0.05, max_depth=5,
                    min_child_weight=1, subsample=0.8, colsample_bytree=0.6,
                    nthread=4, seed=SEED, verbosity=0)
        oof_p = np.zeros((len(X), 7))
        test_p = np.zeros((len(X_kaggle), 7))
        for j in range(1, 8):
            lab = (y > j).astype(int)
            acc = []
            for k in np.unique(fid):
                m_tr, m_va = fid != k, fid == k
                d = xgb.DMatrix(Xf[m_tr], label=lab[m_tr])
                bst = xgb.train(base, d, num_boost_round=350)
                oof_p[m_va, j - 1] = bst.predict(xgb.DMatrix(Xf[m_va]))
                acc.append(bst.predict(xgb.DMatrix(X_kaggle.astype(np.float32))))
            test_p[:, j - 1] = np.mean(acc, axis=0)
            print(f"    P(y>{j}) 完成（{time.time()-t0:.0f}s）", flush=True)

        def to_probs(P):
            p = np.zeros((len(P), 8))
            p[:, 0] = 1 - P[:, 0]
            for i in range(1, 7):
                p[:, i] = P[:, i - 1] - P[:, i]
            p[:, 7] = P[:, 6]
            p = np.clip(p, 0, None)
            return p / p.sum(axis=1, keepdims=True)

        oof = to_probs(oof_p) @ np.arange(1, 9)
        s_te = to_probs(test_p) @ np.arange(1, 9)
        cuts = fit_cuts(y, oof, n_restarts=3, seed=SEED)
        pred = apply_cuts(s_te, cuts)
        full_oof_qwk = qwk(y, apply_cuts(oof, cuts))
    else:
        objective = "count:poisson" if "泊松" in name else "reg:squarederror"
        rounds = 800 if "泊松" in name else 700
        Xf = X.astype(np.float32)
        oof = np.zeros(len(X))
        for k in np.unique(fid):
            m_tr, m_va = fid != k, fid == k
            d = xgb.DMatrix(Xf[m_tr], label=y[m_tr])
            bst = xgb.train(W.xgb_reg_params(objective=objective), d,
                            num_boost_round=rounds)
            oof[m_va] = bst.predict(xgb.DMatrix(Xf[m_va]))
            print(f"    折{int(k)} ok（{time.time()-t0:.0f}s）", flush=True)
        cuts = W.cuts_fit(y, oof)
        d = xgb.DMatrix(Xf, label=y)
        bst = xgb.train(W.xgb_reg_params(objective=objective), d, num_boost_round=rounds)
        s_te = bst.predict(xgb.DMatrix(X_kaggle.astype(np.float32)))
        pred = W.offset_apply(s_te, cuts) if "offset" in name else apply_cuts(s_te, cuts)
        full_oof_qwk = float(qwk(y, apply_cuts(oof, cuts)))

    sub = pd.DataFrame({"Id": X_kaggle.index + 1, "Response": pred.astype(int)})
    test_ids = pd.read_csv(DATA / "test.csv")["Id"]
    sub["Id"] = test_ids.values
    sub.to_csv(Path(__file__).resolve().parents[1] / "submission.csv", index=False)
    dist = pd.Series(pred).value_counts(normalize=True).sort_index() * 100
    print(f"submission.csv 写好：{len(sub)} 行，全量 OOF QWK={full_oof_qwk:.4f}，"
          f"用时 {(time.time()-t0)/60:.1f} 分钟")
    print(dist.round(2).to_string())
    dump_json({"model": name, "cv_qwk": float(best["cv_qwk_mean"]),
               "cuts": [float(c) for c in cuts], "rows": len(sub),
               "full_oof_qwk": full_oof_qwk}, OUT / "kaggle_submission.json")
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="显式指定提交模型；默认取 CV 最高者")
    args = ap.parse_args()
    best, df = pick_best()
    name = best["name"]
    print(f"CV 冠军：{name}（CV QWK={best['cv_qwk_mean']:.4f}，来源 {best['source']}）")
    if args.model:
        hit = df[df["name"] == args.model]
        if hit.empty:
            raise SystemExit(f"{args.model} 不在候选表里")
        best = hit.loc[hit["cv_qwk_mean"].idxmax()]
        name = best["name"]
        print(f"--model 指定：{name}（CV {best['cv_qwk_mean']:.4f}）")
    if name == "有序二分类堆叠(7×XGB)" or name.startswith("XGB回归") or name.startswith("XGB泊松"):
        return submit_winner(name, best, df)

    if name not in S.MODELS:
        print(f"!! {name} 不在 sklearn 注册表里，本脚本暂不处理。")
        reg = df[df["name"].isin(S.MODELS)]
        best = reg.loc[reg["cv_qwk_mean"].idxmax()]
        name = best["name"]
        print(f"   退回到注册表内最好的：{name}（CV {best['cv_qwk_mean']:.4f}）")

    params = json.loads(best["params"])
    t0 = time.time()
    X, y, pre, info = make_full()
    print(f"全量 {X.shape}，5 折 OOF 学切点 ...", flush=True)

    oof = np.zeros(len(X))
    for k, (tr, va) in enumerate(cv_splitter().split(X, y), 1):
        est = S.MODELS[name]["builder"](pre).set_params(**params)
        est.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = S.score_of(est, X.iloc[va], S.MODELS[name]["family"])
        print(f"  折{k} ok", flush=True)
    cuts = fit_cuts(y, oof, n_restarts=3, seed=SEED)
    print(f"  全量 OOF QWK={qwk(y, apply_cuts(oof, cuts)):.4f}  切点={[round(float(c),3) for c in cuts]}")

    est = S.MODELS[name]["builder"](pre).set_params(**params)
    est.fit(X, y)
    te_raw = add_features(pd.read_csv(DATA / "test.csv"))
    X_te = te_raw[X.columns]
    s_te = S.score_of(est, X_te, S.MODELS[name]["family"])
    pred = apply_cuts(s_te, cuts)

    sub = pd.DataFrame({"Id": te_raw["Id"].astype(int), "Response": pred.astype(int)})
    sub.to_csv(Path(__file__).resolve().parents[1] / "submission.csv", index=False)
    print(f"submission.csv 写好：{len(sub)} 行，用时 {(time.time()-t0)/60:.1f} 分钟")

    # 分布核对（本地没有留出测试集，只对比训练集标签分布与 Kaggle 预测分布）
    dist_train = y.value_counts(normalize=True).sort_index() * 100
    dist_test = pd.Series(pred).value_counts(normalize=True).sort_index() * 100
    tab = pd.DataFrame({"训练集标签%": dist_train.round(2),
                        "Kaggle 预测%": dist_test.round(2)}).fillna(0)
    tab.to_csv(OUT / "test_pred_dist.csv", encoding="utf-8-sig")

    md = ["# Kaggle 提交核对\n",
          f"- 模型：**{name}**（CV QWK {best['cv_qwk_mean']:.4f}）",
          f"- 训练数据：全部有标签行 {len(X):,} 行；内部 5 折 CV 选型；"
          f"切点由全量 OOF 学得：{[round(float(c), 4) for c in cuts]}",
          f"- 提交行数 {len(sub)}；Id 与 `data/test.csv` 同序；取值范围 "
          f"{int(sub.Response.min())}-{int(sub.Response.max())}；无缺失\n",
          "| 等级 | 训练集标签% | Kaggle 预测% |",
          "|---|---|---|"]
    for i, r in tab.iterrows():
        md.append(f"| {i} | {r['训练集标签%']:.2f} | {r['Kaggle 预测%']:.2f} |")
    md.append("")
    md.append("预测分布不必与标签分布一致：QWK 只看排序，切点优化的目标是最大化 QWK 而不是对齐分布"
              "（旧实验里分位数对齐只差 0.0025）。这里检查的是**没有跑偏**：最大单级偏差 "
              f"{float((tab['Kaggle 预测%']-tab['训练集标签%']).abs().max()):.2f} pp。")
    (OUT / "kaggle_submission_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    dump_json({"model": name, "cv_qwk": float(best["cv_qwk_mean"]),
               "cuts": [float(c) for c in cuts], "rows": len(sub),
               "full_oof_qwk": float(qwk(y, apply_cuts(oof, cuts)))},
              OUT / "kaggle_submission.json")
    print(tab.to_string())


if __name__ == "__main__":
    main()
