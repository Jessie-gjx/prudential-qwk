# Prudential 保险风险分级 — 8 分类有序回归（Kaggle QWK）

课程大作业：把投保人的风险等级（`Response` 1–8）预测成 8 个有序类别，用 **QWK**（Quadratic Weighted Kappa）评分。

**一句话结论**：同一份数据协议下横向对比 **10 个传统模型 + 2 个深度模型 + 7 种集成**，
单模型冠军 **XGBoost回归 CV 0.6582**，留出测试集 **0.6525**，
Kaggle 实测 **Private 0.66896 / Public 0.66356**，与榜首 0.67938 差 **0.0104**。

> 竞赛页：https://www.kaggle.com/c/prudential-life-insurance-assessment
> 竞赛 2016-02-29 结束，但**仍开放 Late Submission**（只计分、不计名次），本仓库提交过 1 次。

---

## 0. 如果只是拿去做 PPT，看这三处

| 你要的东西 | 在哪 |
|---|---|
| **完整报告**（背景 / 方法 / 结果 / 结论，含图表） | **`report_stage1.html`** ← 浏览器直接打开，也能 Ctrl+P 打成 PDF |
| 同一份报告的 Markdown 版（复制文字用） | `outputs/stage1_report.md` |
| 可直接拖进 PPT 的图片 | `outputs/figures_s1/`（3 张结果图）+ `figures/`（Kaggle 提交截图） |
| 所有数字的出处（不要手抄，按需引用） | `outputs/*.csv`（第 4 节逐项标注） |

`outputs/figures_s1/` 三张图对应报告的三个核心论点：

| 文件 | 内容 | 适合放在哪一页 |
|---|---|---|
| `fig1_models.png` | 10 个单模型的 CV QWK 与折间方差 | 「模型对比」页 |
| `fig3_ensemble.png` | 7 种集成 vs 最佳单模型的差值 + bootstrap 置信区间 | 「集成是否有效」页 |
| `fig4_winner.png` | 榜一复现三个变体 vs 本地冠军 vs 榜一分数的位置 | 「复现榜一」页 |
| `figures/lb_private_0.66896.png` | Kaggle 提交页截图（Private 0.66896 / Public 0.66356） | 「最终成绩」页 |

---

## 1. 目录结构

```
.
├── README.md                  ← 你正在看的这份（手写，面向合作者）
├── README_auto.md             ← 数字版说明（build_readme.py 自动生成，不手抄数字）
├── report_stage1.html         ← 完整报告（主交付物）
├── 候选方法清单.md              ← 22 个候选方法按 CV 排序，标注口径
├── submission.csv             ← Kaggle 提交文件（19,765 行）
├── requirements.txt
│
├── docs/                      ← 过程文档（做 PPT 可不看）
│   ├── 交付说明.md              ← 一页纸清单：每个产物对应哪条要求
│   ├── 验收方案.md              ← 课程给的逐条判定标准
│   └── 验收差距.md              ← 自查记录 + 规则变更日志
│
├── src/                       ← 全部代码（见下表）
├── outputs/                   ← 所有结果产物（csv / json / 图 / 报告 md）
├── figures/                   ← 对外展示用图（Kaggle 截图）
├── data/                      ← 【不在仓库里】需要自己下载，见第 2 节
│
└── ml-course-map.html         ← 课程知识点地图（与本次建模无关）
```

### `src/` 代码地图

| 文件 | 作用 |
|---|---|
| `split.py` | **数据切分入口**：85/15 → 训练 50,473 / 留出测试 8,908，全局唯一的切分定义 |
| `common.py` | 特征工程、QWK、7 个切点的学习与应用、JSON 落盘等公共件 |
| `stage1_models.py` | 10 个传统模型：超参搜索 + 嵌套 5 折 CV（**最耗时**，全跑约 3 小时） |
| `stage1_ensemble.py` | 7 种集成（软投票 / 分数融合 / Stacking）+ 配对 bootstrap 显著性检验 |
| `stage1_winner.py` | 榜一范式复现：3 个变体（XGB 回归+offset / 泊松+切点 / 7×XGB 有序二分类） |
| `stage2_dl.py` | 深度学习：MLP 回归 + CORAL 有序回归，随机搜索调参（12 组 × 5 折）+ 类别不平衡消融（`--imb`） |
| `evaluate_test.py` | **只评 CV 冠军一次**，写 `outputs/stage1_lock.json` + `stage1_test.csv` |
| `predict_kaggle.py` | 用锁定模型全量重训，出 `submission.csv` |
| `method_cards.py` | 生成方法卡（S1-6）：验证集 / 超参空间 / 搜索方法 / 学到的超参 |
| `proxy_validity.py` | 检验「搜索用 MAE、报告用 QWK」两个指标是否同向 |
| `stage1_audit.py` | 把 `outputs/stage1_rows/*.json` 合成总账 `stage1_models.csv` |
| `build_report_stage1.py` | 生成 `report_stage1.html` + `outputs/stage1_report.md` |
| `build_candidates.py` | 生成 `候选方法清单.md` |
| `build_readme.py` | 生成 `README_auto.md`（数字自动填，不覆盖本文件） |
| `check_acceptance.py` | 一键验收：逐条判 PASS / FAIL |
| `test_ensemble.py` | 集成正确性三连检验（`python src/test_ensemble.py` 直接跑） |
| `build_submission_check.py` / `stage1_resume.py` / `stage1_fill_missing.py` | 提交格式核验 / 断点续跑辅助 |

---

## 2. 数据（仓库里没有，必须自己下载）

比赛数据受 Kaggle 条款约束，不再分发，所以 `data/` 是空的。手动下载：

1. 打开 https://www.kaggle.com/c/prudential-life-insurance-assessment/data
2. 下载解压，把两个文件放进 `data/`：

```
data/train.csv   59,381 行 × 128 列，含 Response（1–8）
data/test.csv    19,765 行 × 127 列，无 Response
```

**只做 PPT 不需要下载数据**——报告和所有 csv 都是现成的。要重跑才需要。

---

## 3. 环境与复现

```bash
pip install -r requirements.txt   # pandas numpy scikit-learn lightgbm xgboost mord torch matplotlib
```

主要版本：Python 3.12 / scikit-learn 1.5 / LightGBM 4.x / XGBoost 3.x / torch 2.15 (CPU)。
16 核机器全流程约 4 小时，其中 `stage1_models.py` 占 3 小时（LightGBM 单模型搜索就 61 分钟）。

**完整复现顺序**（产物已在仓库里，重跑会覆盖）：

```bash
python src/stage1_models.py            # ① 10 个模型：调参 + 嵌套 CV   【最慢】
python src/stage1_audit.py             # ② 合成总账 stage1_models.csv
python src/test_ensemble.py            # ③ 集成正确性 3 项检验（应全过）
python src/stage1_ensemble.py          # ④ 7 种集成 + bootstrap 显著性
python src/method_cards.py             # ⑤ 方法卡
python src/proxy_validity.py           # ⑥ 代理指标同向性
python src/evaluate_test.py            # ⑦ 锁定冠军 + 评一次留出测试集
python src/predict_kaggle.py           # ⑧ 出 submission.csv
python src/stage1_winner.py            # ⑨ 榜一复现（3 变体）
python src/stage2_dl.py                # ⑩ 深度学习：随机搜索 12 组 × 5 折 + 正式 CV
python src/stage2_dl.py --imb weighted # ⑩b 不平衡消融（复用同批最优超参，--n-iter 0）
python src/eval_test_dl.py             # ⑪ 两个网络评留出测试集（秩对齐后套切点）
python src/build_report_stage1.py      # ⑫ 生成报告
python src/check_acceptance.py         # ⑬ 一键验收
```

只复现某一个模型（几十秒到几分钟）：`python src/stage1_models.py --only Ridge回归`

---

## 4. 结果

### 4.1 十个单模型（训练集 50,473 行，内部 5 折）

| 模型 | CV QWK | 折间 σ | **测试 QWK** | CV−测试 | CV MAE | Spearman |
|---|---|---|---|---|---|---|
| XGBoost回归 | **0.6582** | 0.0061 | 0.6525 | +0.0057 | 1.342 | 0.718 |
| LightGBM回归 | 0.6575 | 0.0065 | **0.6552** | +0.0023 | 1.327 | 0.714 |
| GBDT回归 | 0.6558 | 0.0052 | 0.6540 | +0.0018 | 1.332 | 0.715 |
| XGBoost分类 | 0.6547 | 0.0065 | 0.6473 | +0.0074 | 1.339 | 0.721 |
| GBDT分类 | 0.6542 | 0.0063 | 0.6501 | +0.0040 | 1.327 | 0.720 |
| LightGBM分类 | 0.6439 | 0.0075 | 0.6491 | −0.0052 | 1.199 | 0.715 |
| 随机森林回归 | 0.6411 | 0.0058 | 0.6443 | −0.0032 | 1.384 | 0.708 |
| 随机森林分类 | 0.6289 | 0.0060 | 0.6255 | +0.0035 | 1.401 | 0.705 |
| Ridge回归 | 0.6206 | 0.0078 | 0.6176 | +0.0030 | 1.461 | 0.674 |
| 逻辑回归 | 0.6205 | 0.0083 | 0.6168 | +0.0038 | 1.405 | 0.683 |

**测试 QWK** = 每个模型用自己学到的超参在训练集 50,473 行上重训一次，再在留出 8,908 行上评一次
（`src/evaluate_test.py --all`，产出 `outputs/stage1_test.csv`）。**冠军仍由 CV 决定，测试列不参与挑人。**

出处：`outputs/stage1_models.csv`（每行对应 `outputs/stage1_rows/<模型>.json`，内含超参、切点、逐折分数）。
调参明细：`outputs/stage1_tuning/<模型>.csv`（6 组候选 × 5 折）。
方法卡（验证集怎么划 / 学什么超参 / 搜索方法 / 学到的超参）：`outputs/method_cards.csv`。

**两个共同规律**（PPT 可直接讲）：

- **回归路线 > 分类路线**：把 1–8 当连续值回归、再学 7 个切点切回整数，普遍高 0.003–0.014。
- **梯度提升 > Bagging > 线性**：GBDT / XGB / LGB 三族几乎并列前五。
- **CV 与测试集的口径差很小**：10 个模型的 CV−测试 在 −0.005 ~ +0.007 之间，方向随机，
  说明 5 折 CV 没有系统性乐观偏差。测试集上最高的是 LightGBM回归（0.6552），比 XGBoost回归 高 0.0027，
  但这个差小于 8,908 行的抽样误差（±0.006），不构成换模型的理由。

### 4.2 七种集成（基模型 OOF 拼接，配对 bootstrap 1000 次）

| 集成 | 基模型数 | CV QWK | 相对最佳单模型 | p 值 | 判定 |
|---|---|---|---|---|---|
| 分数融合·XGB+LGB | 2 | **0.6603** | **+0.0030** | **0.000** | 显著更好 |
| 分数融合·5 回归基模型 | 5 | 0.6603 | +0.0023 | 0.016 | 显著更好 |
| 软投票·全分类器 | 5 | 0.6591 | +0.0008 | 0.470 | 无差异 |
| 软投票·GBDT 同族 | 4 | 0.6578 | −0.0003 | 0.748 | 无差异 |
| 软投票·3 族(LR+RF+LGB) | 3 | 0.6548 | −0.0019 | 0.108 | 无差异 |
| Stacking·5 分类器 | 5 | 0.6544 | −0.0031 | 0.008 | **显著更差** |
| Stacking·树模型 | 4 | 0.6542 | −0.0037 | 0.004 | **显著更差** |

出处：`outputs/stage1_ensemble.csv`；成员族覆盖见 `outputs/ensemble_members.csv`；
基模型相关性与分歧矩阵见 `outputs/stage1_base_correlation.csv` / `stage1_base_disagreement.csv`。

**结论**：分数融合有效，但增益只有 0.003（低于留出测试集的抽样误差 ±0.0065）；
Stacking 在 5 万样本上过拟合元学习器，**显著变差**。所以最终提交用**单模型**，不用集成。

### 4.3 深度学习

两个网络与 10 个传统模型走**完全相同的数据协议**：同一个 `cv_splitter()`
（StratifiedKFold 5, shuffle, seed=42）、同一个选择指标（折内 OOF 连续分数的 MAE）、
同一套切点学习流程。区别只在搜索手段——传统模型用 `RandomizedSearchCV`，
网络用手写随机搜索 **12 组 × 5 折**（搜索空间：lr∈logU(3e-4,5e-3)、
weight_decay∈logU(1e-6,1e-2)、dropout∈{0,.1,.2,.3,.4}、hidden 5 种、batch∈{256,512,1024}）。

| 模型 | 搜到的超参 | CV 调参前 → **后** | **测试 QWK** | 加权后 CV |
|---|---|---|---|---|
| 深度有序回归 CORAL | lr=7.5e-4, wd=3.0e-5, dropout=0.4, 256-128-64, bs=512 | 0.6249 → **0.6336** | **0.6353** | 0.6166 |
| MLP 回归 | lr=4.6e-4, wd=5.4e-4, dropout=0.4, 512-256-128, bs=512 | 0.6227 → **0.6252** | **0.6273** | 0.6066 |

搜索耗时 1012s / 1435s（CPU，单折 MLP≈20s、CORAL≈16s）。两者都选了 dropout 0.4，
原来固定的 0.2 属于正则化不足。

出处：`outputs/stage2_dl.csv`、`outputs/stage2_dl_test.csv`、`outputs/stage2_dl_weighted.csv`、
逐组搜索日志 `outputs/stage2_tuning/*.csv`。

测试分比对树模型多一步：网络全量重训后的分数尺度与 5 折 OOF 未必一致，直接套 OOF
学的切点可能整体推偏。所以先按**秩**把测试分数映射到训练 OOF 的分布上再套切点——
只用分数分布、不用任何标签（`src/eval_test_dl.py` 的 `quantile_align`）。
调参后这一步已接近恒等：MLP 未对齐 0.6276 / 对齐 0.6273，CORAL 0.6351 / 0.6353。
之前 MLP 对齐前只有 0.4688，根因是超参没调好导致输出尺度偏离，不是训练/测试分布差异。

**结论**：两个都过 0.62 门槛。CORAL 0.6336 在 12 个模型里排第 8，超过随机森林分类（0.6289）、
Ridge（0.6206）、逻辑回归（0.6205），仍低于冠军 XGBoost 回归（0.6582）约 0.025。
类别不平衡加权**反而更差**（MLP −0.0186 / CORAL −0.0170，配对差值远超 2 倍 se）——
加权改变了分数分布、切点随之漂移，而 QWK 仍按原始类别频率评，两者不匹配。
这是有价值的负结果，报告里如实写了。

### 4.4 最终成绩（四个口径并排）

| 口径 | QWK | 与榜首 0.67938 的差 |
|---|---|---|
| 本地 CV（50,473 内部 5 折） | 0.6582 | −0.0212 |
| 留出测试集（8,908，冠军单评） | 0.6525 | −0.0269 |
| Kaggle Public LB | 0.66356 | −0.01582 |
| **Kaggle Private LB** | **0.66896** | **−0.01042** |

出处：`outputs/kaggle_submissions.csv`、`outputs/stage1_test.csv`、`outputs/stage1_lock.json`。

**本地比真实榜分低**（CV 低 0.011、留出测试低 0.016）——说明本地评估偏保守，
测试集没被拿去调参（否则会反过来：本地虚高、线上掉分）。这是报告里最有说服力的一张表。

---

## 5. 数据协议（为什么这么切）

```
data/train.csv  59,381 行（有 Response）
  ├─ 训练集 85%  50,473 行  → 调参 / 模型比较 / 学切点（内部 5 折 CV）
  └─ 测试集 15%   8,908 行  → 模型锁定后由 evaluate_test.py 评一次，不参与任何挑选

data/test.csv   19,765 行（无 Response）→ 只出 submission.csv
```

三条规则，`src/check_acceptance.py` 会机械核验：

1. **没有选择集**。旧方案 70/15/15 里中间那 15% 既挑模型又被反复取 max，约 0.005 乐观偏差，已废弃。
2. **测试集不参与挑人**。`evaluate_test.py --all` 会给每个模型各打一次分（`stage1_test.csv` 每模型一行），
   但冠军仍由 CV 排第一决定，测试列只作泛化读数与落差诊断。
3. **切点不外泄**。7 个切点在每折训练部分的内层 3 折 OOF 上学，不碰外层验证折。

---

## 6. 已知限制（PPT 里可以直接讲，别回避）

| 限制 | 说明 |
|---|---|
| 榜一数值复现未达标（本地口径） | 最好变体 CV 0.6620 vs 榜首 0.67938，差 0.0174 > 0.015 容差。按真实 LB 差 0.0104 达标。两条口径结论不同，两个数都给 |
| 深度模型没调优 | 只跑固定结构（2 层 256 / 60 epoch），没做超参搜索，0.62 不是它的天花板 |
| 代理指标只验了方向 | 调参用 MAE、报告用 QWK，跨模型 Spearman −0.65（同向），但没逐组回算 QWK |

---

## 7. 建议的 PPT 页序（10 页）

1. 题目 + 一句话结论（Private 0.66896，榜一 0.67938）
2. 问题定义：8 类有序分级，为什么用 QWK 而不是准确率
3. 数据与切分：85/15 + 内部 5 折（测试集不参与挑人）
4. 特征工程：原始 128 列 + 缺失指示 + 关键统计量
5. 方法总览：10 传统 + 2 深度 + 7 集成（一张表或一张架构图）
6. 单模型结果 → `fig1_models.png`
7. 集成检验 → `fig3_ensemble.png`（重点讲 Stacking 为什么变差）
8. 深度学习与不平衡消融（讲负结果）
9. 榜一复现 → `fig4_winner.png` + `figures/lb_private_0.66896.png`
10. 结论与局限：本地偏保守、真实榜分更高、四条已知限制

---

## 8. 常见问题

**Q：`submission.csv` 是集成还是单模型？**
A：单模型 XGBoost回归。集成虽高 0.003，但低于留出测试集的抽样误差，且需要 5 个成员同时重训。

**Q：`outputs/` 里一堆 `.log` 要管吗？**
A：不用。日志已被 `.gitignore` 排除，只是本地运行记录。
