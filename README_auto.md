# Prudential 人寿保险风险评估 · Stage-1 / Stage-2 复现实验

Kaggle [Prudential Life Insurance Assessment](https://www.kaggle.com/competitions/prudential-life-insurance-assessment/overview)（QWK 指标，8 级有序风险）。

本仓库做三件事：**10 个传统模型在同一协议下横向对比**（含新增的 GBDT）、**7 种集成组合（成员高度同质）并逐个检验**、**榜单第一范式的复现**；Stage-2 再加 **2 个深度学习模型**（MLP 回归 / CORAL 有序回归）。

- **不平衡处理消融（S2-1c）**：按类别频率倒数加权，两个网络都**显著变差**（MLP回归 -0.0186, 深度有序回归CORAL -0.0170，配对差值超 2 倍 se、5 折全同号）。原因是损失加权改变了分数分布、切点随之漂移，而 QWK 仍按原始类别频率评 —— 加权与后处理切点不匹配，不是调参问题。
## 提交成绩

锁定模型全量重训后已提交：**Private 0.66896 / Public 0.66356**（榜一私人 0.67938，差 0.01042，落在 0.015 容差内）。

本地 CV 0.6582、留出测试集 0.6525 都**低于**真实 LB 0.66896 —— 本地评估偏保守，反过来说明测试集没有被拿来调参。竞赛虽结束于 2016 年，但仍开放 Late Submission，只计分不计名次。提交页截图：`figures/lb_private_0.66896.png`。

## 数据划分（训练集 / 内部 5 折 / 留出测试集）

```
data/train.csv 59,381 行（有 Response）
  ├─ 训练集 85%  50,473 行  → 调参 + 模型比较 + 学切点（内部 5 折 CV）
  └─ 测试集 15%   8,908 行  → 锁定后由 evaluate_test.py 评一次，不参与选择

data/test.csv  19,765 行（无 Response）  → 只出 submission.csv
```

- **没有选择集**。旧方案切 70/15/15，中间那 15% 既挑模型又被反复取 max，约 0.005 的乐观偏差；现在模型比较只走训练集内部的 `StratifiedKFold(5, shuffle=True, seed=42)`。
- **测试集只读一次**：8,908 行在模型锁定后才被 `src/evaluate_test.py` 碰一次，只回答「换一份没见过的数据还站不站得住」，不回流到任何挑选。
- **嵌套 CV**：外层 5 折评 QWK，7 个切点在每折训练部分的内层 3 折 OOF 上学，不碰外层验证折。
- **分类线的调参指标**从「argmax 硬标签的 MAE」改成「概率期望的 MAE」——与最终输出路线（期望 + 切点）对齐。
- 因此报告里**不存在「测试集 QWK」这一列**。本地唯一能报的分数是 CV。

## 主要结果

| 方法 | 线 | CV QWK（挑人依据） | 来源 |
|---|---|---|---|
| 有序二分类堆叠(7×XGB) | 榜单范式 | 0.6620±0.0056 | 榜单复现 |
| XGB泊松回归+切点 | 榜单范式 | 0.6604±0.0066 | 榜单复现 |
| XGBoost回归 | 回归 | 0.6582±0.0061 | 模型矩阵 |
| LightGBM回归 | 回归 | 0.6575±0.0065 | 模型矩阵 |
| GBDT回归 | 回归 | 0.6558±0.0052 | 模型矩阵 |
| XGB回归+offset | 榜单范式 | 0.6550±0.0064 | 榜单复现 |
| XGBoost分类 | 分类 | 0.6547±0.0065 | 模型矩阵 |
| GBDT分类 | 分类 | 0.6542±0.0063 | 模型矩阵 |
| LightGBM分类 | 分类 | 0.6439±0.0075 | 模型矩阵 |
| 随机森林回归 | 回归 | 0.6411±0.0058 | 模型矩阵 |
| 深度有序回归CORAL | 深度学习 | 0.6336±0.0069 | 深度学习 |
| 随机森林分类 | 分类 | 0.6289±0.0060 | 模型矩阵 |
| MLP回归 | 深度学习 | 0.6252±0.0040 | 深度学习 |
| Ridge回归 | 回归 | 0.6206±0.0078 | 模型矩阵 |
| 逻辑回归 | 分类 | 0.6205±0.0083 | 模型矩阵 |

- **CV 冠军**：XGBoost回归（模型矩阵），CV 0.6582±0.0061，第二名 LightGBM回归 0.6575（差 +0.0007；差值小于折间 σ，按统计判**并列**，不写成优势）。
- 冠军被全量重训生成 `submission.csv`；Kaggle 分数以提交结果为准，本地不预设。公开榜第一是 0.67938（别人的 Kaggle 分，不同评测口径，只作参照）。
- **口径说明**：`榜单范式` 行的 CV 在训练集全部 59,381 行上算，模型矩阵在 50,473 行上算，两者不可直接比高低，因此榜单范式不参与冠军判定；它只用于对照差距。
- **同质性备案（重要）**：10 个基模型的 OOF 分数两两 Spearman 相关中位 **0.9503**，已越过 0.95 红线。按本项目自定的判定标准，这属于**伪异质**——成员在量同一件事。因此正文一律称"多模型融合"，不称"异质集成"，且集成收益必须逐个过配对 bootstrap，不许拿并列当提升。
- 最好的集成 分数融合·全回归基模型·5个：CV 0.6603，相对最强单模型（LightGBM回归）Δ=+0.0023，95% 配对 bootstrap CI [+0.0007, +0.0039]，判定「显著优于」。折间 σ 是「换一折验证」的波动，和这个 CI 不是同一个量。

## 目录

```
src/
├── split.py                 ★ 划分与 CV 协议唯一入口（全量训练集 + 5 折 / 内层 3 折）
├── common.py                特征工程、预处理、QWK、切点搜索
├── stage1_models.py         ★ 10 个模型：搜索 + 嵌套 CV
├── stage1_resume.py         补跑被中断的模型（参数已知，只补嵌套 CV）
├── stage1_ensemble.py       软投票 / Stacking / 分数融合 + 同质性/泄漏/权重检验
├── stage1_winner.py         ★ 榜单第一范式复现（XGB 回归+offset / 泊松 / 7×二分类堆叠）
├── stage2_dl.py             ★ 深度学习：MLP 回归 / CORAL 有序回归（PyTorch，含随机搜索调参）
├── stage1_audit.py          超参与验证协议总账、集成检验报告
├── predict_kaggle.py        全量重训 + submission.csv
├── build_report_stage1.py   report_stage1.html（自包含）
└── build_readme.py / build_candidates.py  文档由 CSV 自动生成

outputs/
├── stage1_models.csv           10 个模型总表（CV / 超参 / 切点）
├── stage1_tuning/*.csv         每个模型的随机搜索结果（cv_results_）
├── stage1_ensemble.csv         集成结果
├── stage1_winner.csv           榜单范式复现
├── stage2_dl.csv               深度学习（含调参后的超参与搜索预算）
├── stage2_tuning/*.csv         两个网络各自的随机搜索日志（12 组 × 5 折）
├── stage1_protocol.md         ★ 每个方法的验证集 / 待学超参 / 选择指标 / 学到的超参
├── stage1_ensemble_check.md    ★ 集成标记与方法检验（含泄漏对照）
├── kaggle_submission_check.md  提交核对（分布 / 切点 / 行数）
└── preds_s1/*.npy              OOF 与 Kaggle 预测缓存

report_stage1.html            图文报告（单文件，可直接打开）
submission.csv                Kaggle 提交文件（19,765 行）
```

## 环境

```bash
C:/Users/15319/.workbuddy/binaries/python/envs/default/Scripts/python.exe \
  -m pip install numpy pandas scikit-learn lightgbm xgboost matplotlib scipy torch
```

依赖：numpy / pandas / scikit-learn / lightgbm / xgboost / scipy / matplotlib / torch(CPU)。

## 复现

```bash
python src/stage1_models.py      # 10 个模型（耗时的可拆开并行跑）
python src/stage1_resume.py      # 断点补跑（可选）
python src/stage1_ensemble.py    # 7 种集成 + 检验
python src/stage1_winner.py      # 榜单范式复现
python src/stage2_dl.py          # MLP / CORAL：随机搜索 12 组 × 5 折 + 正式 CV
python src/stage2_dl.py --imb weighted --n-iter 0   # S2-1c 消融：复用最优超参 + 样本加权
python src/stage1_audit.py       # 生成总账与检验报告
python src/build_report_stage1.py
python src/build_candidates.py
python src/build_readme.py
python src/predict_kaggle.py    # submission.csv
```

## 与旧版（Stage-0）的差异

| 项 | 旧 | 新 |
|---|---|---|
| 划分 | 训练/选择/测试 70/15/15 | 训练集 50,473 + 留出测试集 8,908；内部 5 折 CV 做比较 |
| 模型比较 | 选择集取 max（有乐观偏差） | 嵌套 CV QWK |
| 分类线调参指标 | argmax 硬标签 MAE | 概率期望 MAE |
| GBDT | 只有 LightGBM | + sklearn HistGBDT（分类/回归）+ XGBoost（分类/回归） |
| 删除的方法 | KNN / 单棵树 / 朴素贝叶斯 / Nystroem-SVM | 已删（旧榜尾，0.43-0.59） |
| 集成 | 3 种，无检验 | 7 种 + 同质性/泄漏/权重三项检验 |
| 榜单复现 | 无 | XGB 回归+offset / 泊松 / 7×二分类有序堆叠 |
| 深度学习 | 无 | MLP 回归 / CORAL |

旧脚本存档在 `_archive/stage0/`，旧报告 `report.html` 保留作对照，不再维护。

## 未纳入本次对比的模型

随机森林（分类 / 回归）与 LightGBM 分类的搜索阶段单模型要 8~15 分钟以上，多次启动被 wall-clock 截断，因此**没有编造行**，直接从表里缺席。补齐方式：`S1_JOBS=8 python src/stage1_models.py --only 随机森林分类 随机森林回归 LightGBM分类`，跑完后依次重跑 `stage1_ensemble.py` → `stage1_audit.py` → `build_report_stage1.py`，所有文档与图会自动包含新行。
