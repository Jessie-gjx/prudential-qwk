"""方法卡：每个方法一行，回答"验证集怎么划 / 要学什么 / 怎么搜 / 搜到了什么"。

数据来源：outputs/stage1_rows/<模型>.json（每次运行落盘的完整记录），
不重算任何东西，只做汇总与排版。缺行的模型在表里留空并标 `未完成`。

产物：
    outputs/method_cards.csv    机器可读，一行一个方法
    outputs/method_cards.md     人读版，按 CV QWK 排序

用法：
    python src/method_cards.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs"
ROWS = OUT / "stage1_rows"

# 验证集的口径由 split.py 固定，这里只描述，不重算
N_TRAIN, N_TEST = 50_473, 8_908
N_FOLD_TRAIN = 40_378      # 外层 5 折中每折的训练行数
N_FOLD_VALID = 10_095

VALID_TEXT = (f"训练集 {N_TRAIN:,} 行内 StratifiedKFold(5, shuffle, seed=42)"
              f"；每折训练 {N_FOLD_TRAIN:,} / 验证 ≈{N_FOLD_VALID:,}")
OUTSIDE_TEXT = ("7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；"
                "全量重训时的切点在全训练集 OOF 上学")


def fmt_space(space: dict) -> str:
    """把 sklearn 搜索空间压成一行可读文本。"""
    parts = []
    for k, v in space.items():
        name = k.replace("m__", "")
        if isinstance(v, str):
            parts.append(f"{name}∈{v}")
        elif isinstance(v, list):
            parts.append(f"{name}∈{v}")
        else:
            parts.append(f"{name}∈{v}")
    return "; ".join(parts) if parts else "—"


def fmt_params(params: dict) -> str:
    parts = [f"{k.replace('m__', '')}={v}" for k, v in params.items()]
    return "; ".join(parts) if parts else "—"


def load_rows() -> list[dict]:
    cards = []
    for p in sorted(ROWS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        space = json.loads(d.get("space", "{}"))
        params = json.loads(d.get("params", "{}"))
        cuts = d.get("cutpoints", [])
        if isinstance(cuts, str):
            cuts = json.loads(cuts) if cuts.strip().startswith("[") else \
                [float(x) for x in cuts.split() if x]
        folds = [x for x in d.get("cv_qwk_folds", "").split("|") if x.strip()]
        family = d.get("family", "")
        is_cls = family == "分类"
        metric = "neg_expected_MAE（概率期望后算 MAE）" if is_cls \
            else "neg_mean_absolute_error"
        cards.append({
            "模型": d.get("model"),
            "类型": family,
            "损失函数 / 优化目标": d.get("loss", "").replace("优化目标 ", ""),
            "验证集": VALID_TEXT,
            "需学习的超参": fmt_space(space),
            "搜索方法": f"RandomizedSearchCV，{d.get('n_iter')} 组 × 5 折",
            "选择指标": metric,
            "学到的超参": fmt_params(params),
            "验证集外学的参数": OUTSIDE_TEXT,
            "切点(7个)": " ".join(f"{float(c):.3f}" for c in cuts),
            "CV_QWK": round(d.get("cv_qwk_mean", float("nan")), 4),
            "CV_QWK_std": round(d.get("cv_qwk_std", float("nan")), 4),
            "CV_QWK_逐折": " ".join(folds),
            "CV_MAE": round(d.get("cv_mae", float("nan")), 4),
            "CV_Spearman": round(d.get("cv_spearman", float("nan")), 4),
            "搜索耗时s": round(d.get("search_seconds", float("nan")), 1),
            "嵌套耗时s": round(d.get("nested_seconds", float("nan")), 1),
            "备注": d.get("note", ""),
        })
    return cards


def load_dl_rows() -> list[dict]:
    """深度学习两行来自 stage2_dl.csv（不是 stage1_rows/*.json）。

    口径与 Stage-1 一致：同一套 5 折、同一个 neg_MAE 选择指标；差别只在
    搜索器是自实现的随机采样，不套 sklearn 的 RandomizedSearchCV。
    """
    p = OUT / "stage2_dl.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p, encoding="utf-8-sig")
    cards = []
    for r in d.to_dict("records"):
        try:
            space = json.loads(r.get("space") or "{}")
        except (json.JSONDecodeError, TypeError):
            space = {}
        try:
            params = json.loads(r.get("params") or "{}")
        except (json.JSONDecodeError, TypeError):
            params = {}
        try:
            cuts = json.loads(r.get("cutpoints") or "[]")
        except (json.JSONDecodeError, TypeError):
            cuts = []
        n_iter = int(r.get("n_iter") or 0)
        cards.append({
            "模型": r.get("model"),
            "类型": "深度学习",
            "损失函数 / 优化目标": str(r.get("loss", "")).replace("优化目标 ", ""),
            "验证集": VALID_TEXT,
            "需学习的超参": fmt_space(space),
            "搜索方法": (f"随机搜索（自实现 numpy RNG），{n_iter} 组 × 5 折"
                         if n_iter else "未搜索（固定超参）"),
            "选择指标": "neg_mean_absolute_error（连续分数）",
            "学到的超参": fmt_params(params),
            "验证集外学的参数": OUTSIDE_TEXT,
            "切点(7个)": " ".join(f"{float(c):.3f}" for c in cuts),
            "CV_QWK": round(float(r.get("cv_qwk_mean", float("nan"))), 4),
            "CV_QWK_std": round(float(r.get("cv_qwk_std", float("nan"))), 4),
            "CV_QWK_逐折": r.get("cv_qwk_folds", "").replace(" | ", " "),
            "CV_MAE": round(float(r.get("cv_mae", float("nan"))), 4),
            "CV_Spearman": round(float(r.get("cv_spearman", float("nan"))), 4),
            "搜索耗时s": round(float(r.get("search_seconds", float("nan"))), 1),
            "嵌套耗时s": round(float(r.get("nested_seconds", float("nan"))), 1),
            "备注": r.get("note", ""),
        })
    return cards


def main() -> None:
    cards = load_rows() + load_dl_rows()
    df = pd.DataFrame(cards).sort_values("CV_QWK", ascending=False)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "method_cards.csv", index=False, encoding="utf-8-sig")

    lines = ["# 方法卡", "",
             f"共 {len(df)} 个方法。CV 数字来自 `outputs/stage1_rows/*.json`，"
             f"验证集口径由 `src/split.py` 固定。", "",
             "| 模型 | 类型 | 损失函数 | 选择指标 | 学到的超参 | CV QWK | 搜索/嵌套耗时 |",
             "|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        lines.append(
            f"| {r['模型']} | {r['类型']} | {r['损失函数 / 优化目标']} | {r['选择指标']} | "
            f"{r['学到的超参']} | {r['CV_QWK']:.4f}±{r['CV_QWK_std']:.4f} | "
            f"{r['搜索耗时s']:.0f}s / {r['嵌套耗时s']:.0f}s |")
    lines += ["", "## 逐方法明细", ""]
    for r in df.to_dict("records"):
        lines += [f"### {r['模型']}", "",
                  f"- **验证集**：{r['验证集']}",
                  f"- **损失函数**：{r['损失函数 / 优化目标']}",
                  f"- **需学习的超参**：{r['需学习的超参']}",
                  f"- **搜索方法**：{r['搜索方法']}",
                  f"- **选择指标**：{r['选择指标']}",
                  f"- **学到的超参**：{r['学到的超参']}",
                  f"- **验证集外学的参数**：{r['验证集外学的参数']}",
                  f"- **切点**：{r['切点(7个)']}",
                  f"- **CV QWK**：{r['CV_QWK']:.4f} ± {r['CV_QWK_std']:.4f}"
                  f"（逐折 {r['CV_QWK_逐折']}）",
                  f"- **CV MAE**：{r['CV_MAE']:.4f}；**Spearman**：{r['CV_Spearman']:.4f}",
                  f"- **耗时**：搜索 {r['搜索耗时s']:.0f}s，嵌套 {r['嵌套耗时s']:.0f}s",
                  ""]
    (OUT / "method_cards.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"方法卡 {len(df)} 行 → {OUT / 'method_cards.csv'}")
    print(df[["模型", "类型", "CV_QWK", "CV_QWK_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
