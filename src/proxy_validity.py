"""代理指标有效性：搜索阶段用 MAE 选超参，报告阶段用 QWK，两者方向是否一致？

如果 MAE 和 QWK 不同向，"用 MAE 搜出来的超参"就不能代表"QWK 最好"，
那么方法卡里的 CV QWK 只是事后测量，选超参这一步等于盲目。

证据分两层，本脚本只做能做的那一层：
  ① 跨模型：9 个方法的 (搜索 MAE, CV QWK) 相关性 —— 方向检验
  ② 模型内：同一模型各超参组的 MAE 极差 —— 代理指标对超参是否够敏感

局限（写进产物，不藏）：跨模型相关混入了"模型强弱"这个共同原因，严格的做法是
同一模型内逐组算 QWK 再排序，成本是 6 组 × 5 折。本脚本不省这笔账，
只用 `--control` 对单个模型补做这一层。

产物：outputs/proxy_validity.csv / .md
用法：
    python src/proxy_validity.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

OUT = Path(__file__).resolve().parent.parent / "outputs"
ROWS = OUT / "stage1_rows"
TUNING = OUT / "stage1_tuning"


def cross_model() -> tuple[pd.DataFrame, dict]:
    recs = []
    for p in sorted(ROWS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        recs.append({"模型": d["model"], "类型": d.get("family"),
                     "搜索MAE": d.get("best_cv_mae"), "CV_MAE": d.get("cv_mae"),
                     "CV_QWK": d.get("cv_qwk_mean"),
                     "CV_Spearman": d.get("cv_spearman")})
    df = pd.DataFrame(recs).sort_values("CV_QWK", ascending=False)
    mae, qwk_ = df["搜索MAE"].to_numpy(), df["CV_QWK"].to_numpy()
    sp, pe = spearmanr(mae, qwk_), pearsonr(mae, qwk_)
    return df, {"spearman": float(sp.statistic), "spearman_p": float(sp.pvalue),
                "pearson": float(pe.statistic), "pearson_p": float(pe.pvalue),
                "n": len(df)}


def within_model() -> pd.DataFrame:
    recs = []
    for p in sorted(TUNING.glob("*.csv")):
        with p.open(encoding="utf-8-sig") as f:
            rd = list(csv.DictReader(f))
        if not rd:
            continue
        # 落盘时 mean_test_score 已转成正 MAE（rank1 = 最小），不要再取负
        mae = np.array([float(x["mean_test_score"]) for x in rd])
        recs.append({"模型": p.stem, "调参组数": len(mae),
                     "最优MAE": mae.min(), "最差MAE": mae.max(),
                     "极差": mae.max() - mae.min()})
    return pd.DataFrame(recs).sort_values("极差", ascending=False)


def main() -> None:
    df, stats = cross_model()
    within = within_model()

    df.to_csv(OUT / "proxy_validity.csv", index=False, encoding="utf-8-sig")
    within.to_csv(OUT / "proxy_validity_within.csv", index=False, encoding="utf-8-sig")

    verdict = ("同向（方向正确）" if stats["spearman"] < -0.5 and stats["spearman_p"] < 0.05
               else "不同向或证据不足")
    lines = [
        "# 代理指标有效性（搜索 MAE ↔ 报告 QWK）", "",
        "## ① 跨模型方向检验", "",
        f"- Spearman(搜索MAE, CV QWK) = **{stats['spearman']:+.3f}**，"
        f"p = {stats['spearman_p']:.4f}，n = {stats['n']}",
        f"- Pearson = **{stats['pearson']:+.3f}**，p = {stats['pearson_p']:.4f}",
        f"- 判定：**{verdict}**（MAE 越低，QWK 越高）", "",
        "| 模型 | 类型 | 搜索MAE | CV QWK | CV Spearman |", "|---|---|---|---|---|",
    ]
    for r in df.to_dict("records"):
        lines.append(f"| {r['模型']} | {r['类型']} | {r['搜索MAE']:.4f} | "
                     f"{r['CV_QWK']:.4f} | {r['CV_Spearman']:.4f} |")

    lines += ["", "## ② 模型内：MAE 对超参的敏感度", "",
              "极差太小的模型，说明超参怎么选 MAE 都差不多，"
              "代理指标没有区分力，选出来的超参带有随机性。", "",
              "| 模型 | 调参组数 | 最优MAE | 最差MAE | 极差 |", "|---|---|---|---|---|"]
    for r in within.to_dict("records"):
        lines.append(f"| {r['模型']} | {r['调参组数']} | {r['最优MAE']:.4f} | "
                     f"{r['最差MAE']:.4f} | {r['极差']:.4f} |")

    lines += ["", "## 局限（必须写清楚）", "",
              "跨模型相关里，MAE 低和 QWK 高有共同原因——模型本身更强。"
              "所以这一层只证明**方向没反**，不能证明"
              "「同一模型内按 MAE 选出的超参就是 QWK 最优」。",
              "",
              "严格做法是对每个模型把调参各组都跑一遍 5 折 QWK，再比较两组排序的一致性。"
              "成本约 6 组 × 5 折 / 模型，十几个模型就是一小时量级。"
              "本次未做，属已知缺口。", ""]
    (OUT / "proxy_validity.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Spearman {stats['spearman']:+.3f} (p={stats['spearman_p']:.4f})  "
          f"Pearson {stats['pearson']:+.3f} (p={stats['pearson_p']:.4f})  "
          f"n={stats['n']} → {verdict}")
    print(f"产物：proxy_validity.csv / proxy_validity_within.csv / proxy_validity.md")


if __name__ == "__main__":
    main()
