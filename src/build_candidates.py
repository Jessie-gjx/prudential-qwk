"""从产物 CSV 重新生成 `候选方法清单.md`（Stage-1 口径）。

口径：所有数字都是训练集（50,473 行，data/train.csv 的 85%）内部 5 折 CV 的
均值 ± 折间标准差。另有 8,908 行本地测试集，只在模型锁定后由 evaluate_test.py
评一次、不参与任何挑选；data/test.csv 无标签、只出 submission。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOP1 = 0.67938
STAGE0 = 0.6520


def _tf(x):
    """测试 QWK：没有就写 —，不编造。"""
    try:
        if x is None or pd.isna(x):
            return "—"
        return f"{float(x):.4f}"
    except Exception:
        return "—"


def _dl_params(r) -> str:
    """深度学习行的超参：从 stage2_dl.csv 的 params JSON 拼，不硬编码。"""
    try:
        p = json.loads(r["params"])
    except Exception:
        return "—"
    hid = "-".join(str(int(h)) for h in p.get("hidden", []))
    s = (f"lr={p['lr']:.3g}, wd={p['weight_decay']:.3g}, "
         f"dropout={p['dropout']}, hidden={hid}, bs={p['batch_size']}")
    n = r.get("n_iter")
    if n is not None and not pd.isna(n) and int(n) > 0:
        s += f"（{int(n)} 组随机搜索）"
    return s


def main():
    models = pd.read_csv(OUT / "stage1_models.csv")
    dl = pd.read_csv(OUT / "stage2_dl.csv") if (OUT / "stage2_dl.csv").exists() else None
    if dl is not None and (OUT / "stage2_dl_test.csv").exists():
        _dt = pd.read_csv(OUT / "stage2_dl_test.csv", encoding="utf-8-sig")[["model", "test_qwk"]]
        dl = dl.merge(_dt, on="model", how="left")
    ens = pd.read_csv(OUT / "stage1_ensemble.csv") if (OUT / "stage1_ensemble.csv").exists() else None
    win = pd.read_csv(OUT / "stage1_winner.csv") if (OUT / "stage1_winner.csv").exists() else None

    rows = []
    for _, r in models.iterrows():
        params = json.loads(r["params"])
        pstr = ", ".join(f"{k.replace('m__','')}={v:.3g}" if isinstance(v, float)
                         else f"{k.replace('m__','')}={v}" for k, v in params.items())
        rows.append([r["model"], r["family"], r["route"],
                     f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f}",
                     _tf(r.get("test_qwk")), pstr, r["loss"],
                     int(r["seconds"] // 60)])
    if dl is not None:
        for _, r in dl.iterrows():
            rows.append([r["model"], "深度学习", r["route"],
                         f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f}",
                         _tf(r.get("test_qwk")),
                         _dl_params(r), r["loss"], int(r["seconds"] // 60)])
    if ens is not None:
        for _, r in ens.iterrows():
            rows.append([r["ensemble"], "集成", "概率/分数融合 + 切点",
                         f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f}",
                         "—",
                         r["base_models"], r["method"], 1])
    if win is not None:
        for _, r in win.iterrows():
            rows.append([r["variant"], "榜单复现(59,381 口径，不参与选择)", "连续分数 + " +
                         ("offset" if r["calibration"] == "offset" else "切点"),
                         f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f}",
                         "—",
                         "见 src/stage1_winner.py", "XGB 目标函数", int(r["seconds"] // 60)])
    tab = pd.DataFrame(rows, columns=["方法", "线", "输出路线", "CV QWK", "测试 QWK",
                                      "最终超参", "自身损失", "耗时(min)"])
    tab = tab.sort_values("CV QWK", ascending=False) if False else tab
    tab["_k"] = tab["CV QWK"].str.split("±").str[0].astype(float)
    tab = tab.sort_values("_k", ascending=False).drop(columns="_k")

    # 冠军判定只在「同一口径（50,473）的单个模型」之间做。两类行必须排除：
    #   ① 榜单复现变体 —— 跑在 59,381 行上，数字天然偏高；
    #   ② 集成 —— 它是方法学检验对象，不是可提交的单模型，且需要 5 个成员
    #      同时重训落盘才能出预测，锁定体积比单模型大一个量级。
    core = tab[~tab["线"].str.startswith("榜单复现") & (tab["线"] != "集成")]
    core = core.reset_index(drop=True)
    best = core.iloc[0]
    best_cv = float(best["CV QWK"].split("±")[0])
    second_cv = float(core.iloc[1]["CV QWK"].split("±")[0])
    ens_best = tab[(tab["线"] == "集成")].iloc[0]

    L = []
    a = L.append
    a("# 候选方法清单（Stage-1）\n")
    a("划分：**训练集 50,473 行（`data/train.csv` 的 85%）**；"
      "**留出测试集 8,908 行（15%）**，每个模型冻结后各评一次、不参与挑人；"
      "**Kaggle 测试集 `data/test.csv` 19,765 行（无标签）**，只出 `submission.csv`。")
    a("「验证集」不是独立切分，而是训练集内部的 `StratifiedKFold(5, shuffle=True, seed=42)`："
      "超参搜索与模型比较都在它上面做，切点在每折训练部分的内层 3 折 OOF 上学。\n")
    a("两列分数：**CV QWK**（5 折均值 ± 折间标准差，用于比较和挑人）与 "
      "**测试 QWK**（留出 8,908 行，模型冻结后各评一次，用来看泛化落差）。"
      "测试分不参与挑人——冠军仍由 CV 决定。\n")
    a("| # | 方法 | 线 | 输出路线 | CV QWK | 测试 QWK | 最终超参 | 自身损失 | 耗时 |")
    a("|---|---|---|---|---|---|---|---|---|")
    for i, (_, r) in enumerate(tab.iterrows(), 1):
        a(f"| {i} | {r['方法']} | {r['线']} | {r['输出路线']} | {r['CV QWK']} | "
          f"{r['测试 QWK']} | {r['最终超参']} | {r['自身损失']} | {r['耗时(min)']} 分 |")
    a("")
    a(f"- **单模型 CV 冠军**：{best['方法']}，CV {best_cv:.4f}"
      f"（领先第二名 {best_cv - second_cv:+.4f}）。")
    a(f"- 集成最优：{ens_best['方法']}，CV {float(ens_best['CV QWK'].split('±')[0]):.4f}，"
      "bootstrap 显示显著优于单模型（+0.0023，p=0.016），但它是检验对象、不是提交对象："
      "需要 5 个成员同时重训，且 0.003 的提升小于留出测试集的抽样误差（±0.0065）。")
    a("- **提交模型 = 锁定模型 = 上表单模型冠军**（`outputs/stage1_lock.json` 有 md5）。"
      "表头的「榜单复现」变体跑在全部 59,381 行上，数字偏高但口径不同，"
      "不参与冠军判定，也没有被拿去提交。")
    a(f"- 公开榜第一 {TOP1} 是别人的私榜分，口径与本地 CV 不同，只作参照。"
      "竞赛已于 2016-02-29 关闭，无 late submission 通道。")
    a("")
    a("## 本次改动\n")
    a("1. **加入 GBDT**：sklearn `HistGradientBoosting`（分类 / 回归各一个），与 LightGBM、XGBoost "
      "构成同族三实现对照。")
    a("2. **删除选择集**：模型比较改走训练集内部 5 折 CV；测试集 8,908 行只在锁定后评一次。")
    a("3. **删除的方法**：KNN 分类（0.561）、单棵决策树（0.546）、朴素贝叶斯（0.429）、"
      "Nystroem-SVM（0.590）——旧榜尾，换成 GBDT / XGBoost。")
    a("4. **分类线调参指标改为「概率期望的 MAE」**：旧版用 argmax 硬标签的 MAE 调参，"
      "但最终输出走期望 + 切点，代理目标与真实路线不一致。")
    a("5. **集成重做并加检验**：软投票 / Stacking / 分数融合，逐个查基模型同质性（相关系数中位 0.95）、"
      "元特征是否 OOF、权重是否归一、是否真的超过最强单模型。")
    a("6. **榜单第一范式复现**：XGB 回归 + offset、XGB 泊松 + 切点、7×二分类有序堆叠。")
    a("7. **Stage-2 深度学习**：MLP 回归 + CORAL 有序回归（同样吃 164 维标准化向量，无实体嵌入）；"
      "与 Stage-1 同口径随机搜索调参（12 组 × 5 折），另做类别不平衡加权消融（负结果）。")
    a("")
    a("明细：`outputs/stage1_protocol.md`（超参与验证机制）、`outputs/stage1_ensemble_check.md`"
      "（集成检验）、`outputs/kaggle_submission_check.md`（提交核对）、`report_stage1.html`。\n")
    (ROOT / "候选方法清单.md").write_text("\n".join(L), encoding="utf-8")
    print(f"候选方法清单.md 已生成：{len(tab)} 个候选，CV 冠军 {best['方法']} {best_cv:.4f}")


if __name__ == "__main__":
    main()
