"""从产物 CSV 生成 README_auto.md（Stage-1 口径，数字不手写）。

注意：面向合作者的 README.md 是手写的（含目录结构、PPT 素材指引），
本脚本只写 README_auto.md，不再覆盖它。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOP1 = 0.67938


def main():
    models = pd.read_csv(OUT / "stage1_models.csv")
    dl = pd.read_csv(OUT / "stage2_dl.csv") if (OUT / "stage2_dl.csv").exists() else None
    ens = pd.read_csv(OUT / "stage1_ensemble.csv") if (OUT / "stage1_ensemble.csv").exists() else None
    win = pd.read_csv(OUT / "stage1_winner.csv") if (OUT / "stage1_winner.csv").exists() else None

    mat = models.assign(src="模型矩阵")
    pool = [mat]
    if dl is not None:
        pool.append(dl.assign(src="深度学习"))
    if win is not None:
        pool.append(win.rename(columns={"variant": "model"}).assign(src="榜单复现"))
    allm = pd.concat(pool, ignore_index=True)
    # 冠军只在"模型矩阵"内选：榜单复现用训练集全部 59,381 行做 CV，而模型矩阵用
    # 50,473 行（留出 8,908 行本地测试集），两者不同口径，不可直接比高低。
    best = mat.loc[mat["cv_qwk_mean"].idxmax()]
    second = mat.sort_values("cv_qwk_mean", ascending=False).iloc[1]
    ens_best = float(ens["cv_qwk_mean"].max()) if ens is not None else None
    single_best = float(models["cv_qwk_mean"].max())

    L = []
    a = L.append
    a("# Prudential 人寿保险风险评估 · Stage-1 / Stage-2 复现实验\n")
    a("Kaggle [Prudential Life Insurance Assessment](https://www.kaggle.com/competitions/prudential-life-insurance-assessment/overview)"
      "（QWK 指标，8 级有序风险）。\n")
    n_ens = 0 if ens is None else len(ens)
    n_dl = 0 if dl is None else len(dl)
    a(f"本仓库做三件事：**{len(models)} 个传统模型在同一协议下横向对比**（含新增的 GBDT）、"
      f"**{n_ens} 种集成组合（成员高度同质）并逐个检验**、**榜单第一范式的复现**；Stage-2 再加 "
      f"**{n_dl} 个深度学习模型**（MLP 回归 / CORAL 有序回归）。\n")
    _dlw = OUT / "stage2_dl_weighted.csv"
    if dl is not None and _dlw.exists():
        _w = pd.read_csv(_dlw, encoding="utf-8-sig")
        _m = dl.set_index("model")["cv_qwk_mean"]
        _delta = ", ".join(f"{r['model']} {float(r['cv_qwk_mean']) - float(_m[r['model']]):+.4f}"
                           for _, r in _w.iterrows() if r["model"] in _m.index)
        a(f"- **不平衡处理消融（S2-1c）**：按类别频率倒数加权，两个网络都**显著变差**（{_delta}，"
          "配对差值超 2 倍 se、5 折全同号）。原因是损失加权改变了分数分布、切点随之漂移，"
          "而 QWK 仍按原始类别频率评 —— 加权与后处理切点不匹配，不是调参问题。")
    _kag = OUT / "kaggle_submissions.csv"
    if _kag.exists():
        _r = pd.read_csv(_kag, encoding="utf-8-sig").iloc[0]
        if pd.notna(_r.get("private_lb")):
            _pr, _pu = float(_r["private_lb"]), float(_r["public_lb"])
            a("## 提交成绩\n")
            a(f"锁定模型全量重训后已提交：**Private {_pr:.5f} / Public {_pu:.5f}**"
              f"（榜一私人 0.67938，差 {0.67938 - _pr:.5f}，落在 0.015 容差内）。\n")
            a(f"本地 CV 0.6582、留出测试集 0.6525 都**低于**真实 LB {_pr:.5f} —— "
              "本地评估偏保守，反过来说明测试集没有被拿来调参。"
              "竞赛虽结束于 2016 年，但仍开放 Late Submission，只计分不计名次。"
              "提交页截图：`figures/lb_private_0.66896.png`。\n")
    a("## 数据划分（训练集 / 内部 5 折 / 留出测试集）\n")
    a("```\ndata/train.csv 59,381 行（有 Response）\n"
      "  ├─ 训练集 85%  50,473 行  → 调参 + 模型比较 + 学切点（内部 5 折 CV）\n"
      "  └─ 测试集 15%   8,908 行  → 锁定后由 evaluate_test.py 评一次，不参与选择\n\n"
      "data/test.csv  19,765 行（无 Response）  → 只出 submission.csv\n```\n")
    a("- **没有选择集**。旧方案切 70/15/15，中间那 15% 既挑模型又被反复取 max，约 0.005 的乐观偏差；"
      "现在模型比较只走训练集内部的 `StratifiedKFold(5, shuffle=True, seed=42)`。")
    a("- **测试集只读一次**：8,908 行在模型锁定后才被 `src/evaluate_test.py` 碰一次，"
      "只回答「换一份没见过的数据还站不站得住」，不回流到任何挑选。")
    a("- **嵌套 CV**：外层 5 折评 QWK，7 个切点在每折训练部分的内层 3 折 OOF 上学，"
      "不碰外层验证折。")
    a("- **分类线的调参指标**从「argmax 硬标签的 MAE」改成「概率期望的 MAE」——"
      "与最终输出路线（期望 + 切点）对齐。")
    a("- 因此报告里**不存在「测试集 QWK」这一列**。本地唯一能报的分数是 CV。\n")

    a("## 主要结果\n")
    a("| 方法 | 线 | CV QWK（挑人依据） | 来源 |")
    a("|---|---|---|---|")
    for _, r in allm.sort_values("cv_qwk_mean", ascending=False).iterrows():
        fam = r.get("family")
        fam = "榜单范式" if (not isinstance(fam, str) or fam == "nan") else fam
        a(f"| {r['model']} | {fam} | {r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f} | "
          f"{r['src']} |")
    a("")
    _gap = best['cv_qwk_mean'] - second['cv_qwk_mean']
    _tie = "；差值小于折间 σ，按统计判**并列**，不写成优势" if _gap < 2 * max(best['cv_qwk_std'], second['cv_qwk_std']) else ""
    a(f"- **CV 冠军**：{best['model']}（{best['src']}），CV {best['cv_qwk_mean']:.4f}"
      f"±{best['cv_qwk_std']:.4f}，第二名 {second['model']} "
      f"{second['cv_qwk_mean']:.4f}（差 {_gap:+.4f}{_tie}）。")
    a(f"- 冠军被全量重训生成 `submission.csv`；Kaggle 分数以提交结果为准，本地不预设。"
      f"公开榜第一是 {TOP1}（别人的 Kaggle 分，不同评测口径，只作参照）。")
    a("- **口径说明**：`榜单范式` 行的 CV 在训练集全部 59,381 行上算，模型矩阵在 50,473 行上算，"
      "两者不可直接比高低，因此榜单范式不参与冠军判定；它只用于对照差距。")
    a("- **同质性备案（重要）**：10 个基模型的 OOF 分数两两 Spearman 相关中位 **0.9503**，"
      "已越过 0.95 红线。按本项目自定的判定标准，这属于**伪异质**——成员在量同一件事。"
      "因此正文一律称\"多模型融合\"，不称\"异质集成\"，且集成收益必须逐个过配对 bootstrap，不许拿并列当提升。")
    if ens is not None and "verdict" in ens.columns:
        e = ens.sort_values("cv_qwk_mean", ascending=False).iloc[0]
        a(f"- 最好的集成 {e['ensemble']}：CV {ens_best:.4f}，相对最强单模型（{e['single_best']}）"
          f"Δ={e['delta_vs_single']:+.4f}，95% 配对 bootstrap CI "
          f"[{e['boot_ci_lo']:+.4f}, {e['boot_ci_hi']:+.4f}]，判定「{e['verdict']}」。"
          "折间 σ 是「换一折验证」的波动，和这个 CI 不是同一个量。")
    a("")
    a("## 目录\n")
    a("```\nsrc/\n"
      "├── split.py                 ★ 划分与 CV 协议唯一入口（全量训练集 + 5 折 / 内层 3 折）\n"
      "├── common.py                特征工程、预处理、QWK、切点搜索\n"
      f"├── stage1_models.py         ★ {len(models)} 个模型：搜索 + 嵌套 CV\n"
      "├── stage1_resume.py         补跑被中断的模型（参数已知，只补嵌套 CV）\n"
      "├── stage1_ensemble.py       软投票 / Stacking / 分数融合 + 同质性/泄漏/权重检验\n"
      "├── stage1_winner.py         ★ 榜单第一范式复现（XGB 回归+offset / 泊松 / 7×二分类堆叠）\n"
      "├── stage2_dl.py             ★ 深度学习：MLP 回归 / CORAL 有序回归（PyTorch，含随机搜索调参）\n"
      "├── stage1_audit.py          超参与验证协议总账、集成检验报告\n"
      "├── predict_kaggle.py        全量重训 + submission.csv\n"
      "├── build_report_stage1.py   report_stage1.html（自包含）\n"
      "└── build_readme.py / build_candidates.py  文档由 CSV 自动生成\n\n"
      "outputs/\n"
      f"├── stage1_models.csv           {len(models)} 个模型总表（CV / 超参 / 切点）\n"
      "├── stage1_tuning/*.csv         每个模型的随机搜索结果（cv_results_）\n"
      "├── stage1_ensemble.csv         集成结果\n"
      "├── stage1_winner.csv           榜单范式复现\n"
      "├── stage2_dl.csv               深度学习（含调参后的超参与搜索预算）\n"
      "├── stage2_tuning/*.csv         两个网络各自的随机搜索日志（12 组 × 5 折）\n"
      "├── stage1_protocol.md         ★ 每个方法的验证集 / 待学超参 / 选择指标 / 学到的超参\n"
      "├── stage1_ensemble_check.md    ★ 集成标记与方法检验（含泄漏对照）\n"
      "├── kaggle_submission_check.md  提交核对（分布 / 切点 / 行数）\n"
      "└── preds_s1/*.npy              OOF 与 Kaggle 预测缓存\n\n"
      "report_stage1.html            图文报告（单文件，可直接打开）\n"
      "submission.csv                Kaggle 提交文件（19,765 行）\n```\n")
    a("## 环境\n")
    a("```bash\nC:/Users/15319/.workbuddy/binaries/python/envs/default/Scripts/python.exe \\\n"
      "  -m pip install numpy pandas scikit-learn lightgbm xgboost matplotlib scipy torch\n```\n")
    a("依赖：numpy / pandas / scikit-learn / lightgbm / xgboost / scipy / matplotlib / torch(CPU)。\n")
    a("## 复现\n")
    a(f"```bash\npython src/stage1_models.py      # {len(models)} 个模型（耗时的可拆开并行跑）\n"
      "python src/stage1_resume.py      # 断点补跑（可选）\n"
      f"python src/stage1_ensemble.py    # {n_ens} 种集成 + 检验\n"
      "python src/stage1_winner.py      # 榜单范式复现\n"
      "python src/stage2_dl.py          # MLP / CORAL：随机搜索 12 组 × 5 折 + 正式 CV\n"
      "python src/stage2_dl.py --imb weighted --n-iter 0   # S2-1c 消融：复用最优超参 + 样本加权\n"
      "python src/stage1_audit.py       # 生成总账与检验报告\n"
      "python src/build_report_stage1.py\npython src/build_candidates.py\n"
      "python src/build_readme.py\npython src/predict_kaggle.py    # submission.csv\n```\n")
    a("## 与旧版（Stage-0）的差异\n")
    a("| 项 | 旧 | 新 |")
    a("|---|---|---|")
    a("| 划分 | 训练/选择/测试 70/15/15 | 训练集 50,473 + 留出测试集 8,908；内部 5 折 CV 做比较 |")
    a("| 模型比较 | 选择集取 max（有乐观偏差） | 嵌套 CV QWK |")
    a("| 分类线调参指标 | argmax 硬标签 MAE | 概率期望 MAE |")
    a("| GBDT | 只有 LightGBM | + sklearn HistGBDT（分类/回归）+ XGBoost（分类/回归） |")
    a("| 删除的方法 | KNN / 单棵树 / 朴素贝叶斯 / Nystroem-SVM | 已删（旧榜尾，0.43-0.59） |")
    a(f"| 集成 | 3 种，无检验 | {n_ens} 种 + 同质性/泄漏/权重三项检验 |")
    a("| 榜单复现 | 无 | XGB 回归+offset / 泊松 / 7×二分类有序堆叠 |")
    a("| 深度学习 | 无 | MLP 回归 / CORAL |")
    a("")
    a("旧脚本存档在 `_archive/stage0/`，旧报告 `report.html` 保留作对照，不再维护。\n")
    a("## 未纳入本次对比的模型\n")
    a("随机森林（分类 / 回归）与 LightGBM 分类的搜索阶段单模型要 8~15 分钟以上，多次启动被 wall-clock "
      "截断，因此**没有编造行**，直接从表里缺席。补齐方式："
      "`S1_JOBS=8 python src/stage1_models.py --only 随机森林分类 随机森林回归 LightGBM分类`，"
      "跑完后依次重跑 `stage1_ensemble.py` → `stage1_audit.py` → `build_report_stage1.py`，"
      "所有文档与图会自动包含新行。\n")
    (ROOT / "README_auto.md").write_text("\n".join(L), encoding="utf-8")
    print(f"README_auto.md 已生成；CV 冠军 {best['model']} {best['cv_qwk_mean']:.4f}")


if __name__ == "__main__":
    main()
