# 数据划分 · 超参 · 训练集归属

生成依据：`src/split.py`、`src/train.py`、`src/addendum_models.py`、`src/three_tier.py`、`src/sklearn_zoo.py`、`src/ensemble.py`、`src/predict_test.py`、`outputs/results.csv`、`outputs/three_tier.csv`、`outputs/cutpoints.json`。

---

## 1. 划分：一份 `train.csv` 切三层

`data/train.csv` 59,381 行 × 128 列（126 特征 + `Id` + `Response`）。
`data/test.csv` 19,765 行 × 127 列，**无 `Response`**。

全项目只有 `src/split.py` 一处定义划分，`RATIO3=(0.70, 0.15, 0.15)`, `SEED=42`，两次二分、两次 `stratify=y`（先切 15% 测试，再从剩余 85% 切 15/85 = 17.65% 作选择集）。

| 层 | 行数 | 占比 | 用途 | 谁能读 |
|---|---|---|---|---|
| 训练集 | 41,566 | 70.0% | 拟合参数 + 3 折调参 + 学切点 | 所有建模脚本 |
| 选择集（验证） | 8,907 | 15.0% | 横向比模型，挑一个 | `train.py` / `ensemble.py` / `sklearn_zoo.py` / `three_tier.py` |
| 本地测试集 | 8,908 | 15.0% | 只评被挑中的一个 | 只有 `three_tier.py` |
| Kaggle `test.csv` | 19,765 | — | 无标签，只作提交落点 | `predict_test.py` |

- 三份两两交集 0，并集 = 59,381，最大类别占比偏差 0.004 pp。
- `make_split()` / `split_xy()` **不返回测试集**，建模脚本物理上拿不到第三层。

## 2. 共用特征与预处理参数（11 个模型完全一致）

| 环节 | 参数 |
|---|---|
| 派生特征（6 个） | `Medical_Keyword_Count`、`Medical_History_Missing`、`Family_Hist_Missing`、`Employment_Missing`、`BMI_x_Age`、`Wt_over_Ht` |
| 常量列 | 丢弃（本数据 0 个） |
| 数值列（131） | `SimpleImputer(strategy="median", add_indicator=True)` → `StandardScaler()` |
| 类别列（1，`Product_Info_2`） | `SimpleImputer(strategy="constant", fill_value="NA")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| 维度 | 132 特征 → 预处理后 164 维（32 个缺失指示变量） |
| 切点 | 7 个，`fit_cuts()` 在训练集 3 折 OOF 分数上用 Powell 法最大化 QWK，3 次随机重启，重参数化保证严格递增 |

## 3. 11 个主模型：最终超参 + 搜索预算

调参统一：`RandomizedSearchCV(cv=3, scoring="neg_mean_absolute_error", random_state=42, refit=True)`，搜索对象是**整个 Pipeline**（`m__` = 模型，`ny__` = Nystroem），拟合与搜索都只用训练集 41,566 行。

| 模型 | 线 | 选定超参 | 其余固定参数 | 搜索空间 | 组数 |
|---|---|---|---|---|---|
| 逻辑回归 | cls | `C=1.4071` | `max_iter=3000`，penalty=l2，solver=lbfgs | `C ~ loguniform(1e-3, 20)` | 8 |
| K近邻分类 | cls | `n_neighbors=29`, `p=1`(曼哈顿), `weights=distance` | 无 | `n_neighbors∈[15,120)`，`weights∈{uniform,distance}`，`p∈{1,2}` | 6 |
| 单棵决策树 | cls | `max_depth=6`, `min_samples_leaf=30` | `random_state=42` | `max_depth∈{6,10,14,None}`，`min_samples_leaf∈{10,30,80,150}` | 8 |
| 随机森林分类 | cls | `max_depth=28`, `min_samples_leaf=1`, `max_features=0.25` | `n_estimators=300` 固定，bootstrap=True | `max_depth∈{None,14,20,28}`，`leaf∈{1,3,6,12}`，`max_features∈{sqrt,0.25,0.5}` | 8 |
| **LightGBM分类** ★ | cls | `n_estimators=400`, `learning_rate=0.03`, `num_leaves=63`, `min_child_samples=20`, `colsample_bytree=0.7` | 其余默认（`subsample=1.0`、`reg_alpha=reg_lambda=0`，未进搜索空间） | 400/700 × 0.03/0.05/0.1 × 31/63/127 × 20/60/120 × 0.5/0.7/0.9 | 10 |
| 朴素贝叶斯 | cls | 无（`var_smoothing=1e-9` 默认） | GaussianNB 全默认 | — | 0 |
| Ridge回归 | reg | `alpha=9.8467` | 默认 solver | `alpha ~ loguniform(1e-2, 1e3)` | 8 |
| 随机森林回归 | reg | `max_depth=28`, `min_samples_leaf=1`, `max_features=0.25` | `n_estimators=300` 固定 | 同 RF 分类 | 8 |
| LightGBM回归 | reg | `n_estimators=400`, `learning_rate=0.03`, `num_leaves=63`, `min_child_samples=20`, `colsample_bytree=0.9` | 同 LightGBM 默认 | 同 LightGBM 分类 | 10 |
| SVM(RBF核) | reg | `ny__n_components=400`, `ny__gamma=1.9117e-3`, `m__alpha=1.2561e-4`, `m__epsilon=0.0` | `SGDRegressor(loss="epsilon_insensitive", max_iter=5000, tol=1e-4)`，learning_rate 默认 invscaling | `n_components∈{200,300,400}`，`gamma~loguniform(5e-4,5e-2)`，`alpha~loguniform(1e-6,1e-2)`，`epsilon∈{0,0.1,0.3}` | 8 |
| 核岭回归 | reg | `ny__n_components=400`, `ny__gamma=1.9117e-3`, `m__alpha=1.4445` | `Ridge()` 默认 solver | `n_components∈{200,300,400}`，`gamma~loguniform(5e-4,5e-2)`，`alpha~loguniform(1e-2,1e3)` | 8 |

★ = 最终被选中的模型。全量核 SVM 为 O(n²)、核岭为 O(n³)，故用 `Nystroem(kernel="rbf")` 400 维随机特征近似。

### 各模型学到的 7 个切点（训练集 3 折 OOF 上学）

| 模型 | 切点 θ₁…θ₇ |
|---|---|
| LightGBM分类 | 2.6110, 3.5576, 4.3241, 4.9535, 5.6053, 6.2807, 6.9865 |
| LightGBM回归 | 2.5017, 3.5935, 4.2907, 4.9498, 5.5867, 6.1700, 6.8747 |
| 随机森林分类 | 3.0004, 3.8163, 4.4876, 5.0261, 5.5926, 6.1442, 6.6940 |
| 随机森林回归 | 2.8048, 3.7330, 4.4194, 5.0148, 5.5277, 6.1083, 6.7215 |
| 逻辑回归 | 2.6949, 3.5566, 4.2730, 4.8341, 5.5096, 6.1373, 6.7482 |
| K近邻分类 | 4.3808, 4.9953, 5.4625, 5.8432, 6.2168, 6.5807, 6.9518 |
| 单棵决策树 | 3.4471, 4.0001, 4.4780, 5.0314, 5.6286, 6.0167, 6.5122 |
| Ridge回归 | 3.1231, 4.0707, 4.6824, 5.1872, 5.6505, 6.0978, 6.5614 |
| 核岭回归 | 2.9646, 3.8668, 4.5318, 5.0678, 5.5822, 6.0795, 6.5616 |
| SVM(RBF核) | 3.7239, 4.4831, 5.0887, 5.6299, 6.1134, 6.5680, 7.0809 |
| 朴素贝叶斯 | 1.0469, 2.0468, 3.0469, 3.0479, 4.0000, 6.0674, 7.0018 |

朴素贝叶斯切点挤在整数附近，是概率期望分数高度离散的直接证据，也是它 QWK 只有 0.4290 的一部分原因。

## 4. 输出路线（所有模型通用两条）

| 线 | 路线 A（直接输出） | 路线 B（最终采用） |
|---|---|---|
| 分类 | `predict()` 硬标签 argmax | `proba @ [1..8]` 概率加权期望 → 7 切点 → 1-8 |
| 回归 | `clip(round(score), 1, 8)` | 连续分数 → 7 切点 → 1-8 |

## 5. 补充实验：模型、超参与数据归属

| 实验 | 模型/配置 | 超参 | 训练在哪 | 评分在哪 |
|---|---|---|---|---|
| sklearn 全景（19 个） | 逻辑回归 / 岭分类器 / SGD(hinge) / LDA / QDA(reg=0.1) / 高斯NB / KNN(k=50) / 最近质心 / SVC(rbf,C=1.0,gamma=scale,prob) / LinearSVC / 决策树 / ExtraTree / RF(300) / ExtraTrees(300) / Bagging(50树) / HistGB(max_iter=300) / GB(100,0.7,sqrt) / AdaBoost(100,0.5) / MLP(128,64,120轮,早停) | **全部默认或轻参数，不调参** | 训练集（`SVC(rbf)` 只用训练集内随机 8,000 子样本） | 选择集 |
| 软投票·3 | RF分类 + LGBM分类 + 逻辑回归 | 概率算术平均，无权重 | 训练集拟合，训练集 5 折 OOF 学切点 | 选择集 |
| 软投票·5 | 上者 + KNN + 单棵决策树 | 同上 | 同上 | 选择集 |
| Stacking | 元学习器 `LogisticRegression(C=1.0, max_iter=3000)` | 元特征 40 维（5 分类器 × 8 类 OOF 概率） | 元学习器在训练集 5 折 OOF 概率上训练 | 选择集 |
| 回归融合 | RF回归 + LGBM回归 分数平均 | 无 | 训练集 3 折 OOF 学切点 | 选择集 |
| 序数回归对照 | `mord.LogisticAT(alpha=1.0)` / `LogisticIT(alpha=1.0)` | 极大似然联合估 w 与 7 个阈值 θ | 训练集（预处理先 fit 训练集再 transform） | 选择集 |

## 6. 每个脚本「拿哪份数据做什么」

| 脚本 | 拟合/训练 | 调参 | 学切点 | 打分 |
|---|---|---|---|---|
| `train.py` | 训练集 | 训练集内 3 折 | 训练集 3 折 OOF | 选择集 → `results.csv` |
| `addendum_models.py` | 训练集 | 训练集内 3 折（NB 不调） | 训练集 3 折 OOF | 选择集 |
| `ensemble.py` | 训练集 | 沿用 results.csv 超参 | 训练集 5 折 OOF（元特征）/ 3 折（融合） | 选择集 |
| `sklearn_zoo.py` | 训练集（SVC 用 8k 子样本） | 不调参 | 训练集 3 折 OOF | 选择集 |
| `three_tier.py` | 训练集 | **不重新搜**，沿用 results.csv | 训练集 3 折 OOF | 选择集 + 测试集各一次 |
| `ablation_route.py` / `ablation_missing.py` / `cutpoint_source_ablation.py` / `class_weight_ablation.py` | 训练集 | 沿用 results.csv 超参 | 训练集 3 折 OOF | 选择集 |
| `predict_test.py` | **全量 59,381 行** | 沿用 LightGBM分类超参 | **全量 3 折 OOF** | `test.csv`（无标签，只出 `submission.csv`） |

## 7. 训练集归属的一句话总结

- **除最后一个脚本外，全部模型只吃过 41,566 行训练集**：拟合、3 折调参、3 折 OOF 学切点，三步都在这 70% 里闭环。
- 选择集 8,907 行**只被读、不被拟合**，职责是横向排名。
- 测试集 8,908 行**只在 `three_tier.py` 被读一次**，给出 0.6520。
- `predict_test.py` 是唯一用全量 59,381 行重训的地方，因为它已经不需要留出评估集——模型和超参都已定死，多喂 15% 数据只为了让提交分更好看。它产出的切点（2.5470 … 6.9172）与三层版的（2.6110 … 6.9865）不同，是样本量变化的正常结果。

## 8. 当前结果汇总

选择集排名（`three_tier.csv`）：

| 模型 | 训练集 QWK（拟合度） | 选择集 | 测试集 |
|---|---|---|---|
| LightGBM分类 ★ | 0.8376 | **0.6570** | **0.6520** |
| LightGBM回归 | 0.7649 | 0.6494 | 0.6518 |
| 随机森林回归 | 0.9395 | 0.6321 | 0.6394 |
| 随机森林分类 | 0.9437 | 0.6245 | 0.6243 |
| 核岭回归 | 0.6279 | 0.6142 | 0.6164 |
| 逻辑回归 | 0.6290 | 0.6140 | 0.6176 |
| Ridge回归 | 0.6256 | 0.6134 | 0.6181 |
| SVM(RBF核) | 0.6038 | 0.5902 | 0.5972 |
| K近邻分类 | 0.9269 | 0.5612 | 0.5559 |
| 单棵决策树 | 0.5513 | 0.5460 | 0.5324 |
| 朴素贝叶斯 | 0.4374 | 0.4290 | 0.4433 |

异质集成全部未超越单模型：Stacking 0.6510、软投票·3 0.6493、回归融合 0.6471、软投票·5 0.6402。

## 9. 三处需要说明的口径问题

1. **调参目标是 MAE，最终指标是 QWK**。`RandomizedSearchCV(scoring="neg_mean_absolute_error")` 选出的是 MAE 最小的参数，而排序、报告都用 QWK。两者不一定同序（`ablation_route.csv` 里回归+切点比硬分类高 0.09-0.12 QWK，正是这个错位的体现）。若直接改写 `scoring` 为 QWK，需要自定义 scorer 且在 3 折内反复调 `fit_cuts`，代价高 20 倍以上，本项目未做。
2. **选择集被反复看过**。11 个主模型 + 19 个 sklearn 全景 + 4 个融合 + 若干消融变量，累计 30+ 个候选都在 8,907 行上取过最大值。取 max 天生乐观，量级约 0.5-1 个标准误（QWK 在 n≈8,900 上的 SE 约 0.010），即 +0.005~0.010。观察到的 0.6570 → 0.6520 的落差正好落在这个区间。
3. **`SVC(rbf, 8k)` 与全量模型不可直接比较**。它只用训练集内 8,000 行，样本量为其他的 19%，0.6014 这个数不代表 RBF-SVM 的真实上限。

## 10. 这些数字的出处（可逐条追溯）

本文件不含任何手工填写或推测的数值。三类来源：

| 字段 | 来源文件 | 生成代码 |
|---|---|---|
| 每个模型的最终超参 | `outputs/results.csv` 的 `params` 列 | `train.py:119` `row["params"] = str(search.best_params_)`；`addendum_models.py:85` 同 |
| 搜索空间、搜索组数 | `src/train.py:58-93`（分类线/回归线）、`src/addendum_models.py:113-136`（SVM/KRR） | 硬编码的 `space` 字典与 `n_iter` |
| 每次搜索的逐组得分与参数 | `outputs/tuning_<模型名>.csv`（9 个） | `train.py:112-116` 把 `search.cv_results_` 落盘 |
| 7 个切点 | `outputs/cutpoints.json` | `fit_cuts()` 结果经 `dump_json` 写出 |
| 三层 QWK | `outputs/three_tier.csv` | `src/three_tier.py` |
| 消融数字 | `outputs/ablation_*.csv`、`route_ablation.csv`、`cutpoint_source_ablation.csv`、`class_weight_ablation.csv` | 对应脚本 |
| 融合数字 | `outputs/ensemble_results.csv` | `src/ensemble.py` |
| 19 个 sklearn 模型超参 | `src/sklearn_zoo.py:63-97` 的 `ZOO` 列表 | 硬编码构造器 |

**交叉核对**（逐模型比对 `results.csv` 的 `params` 与 `tuning_*.csv` 中 `rank_test_score=1` 的那一行，浮点按 1e-10 对齐）：

| 模型 | 核对结果 |
|---|---|
| 逻辑回归 / K近邻分类 / 单棵决策树 / 随机森林分类 / LightGBM分类 | ✓ 一致 |
| Ridge回归 / 随机森林回归 / LightGBM回归 / SVM(RBF核) | ✓ 一致 |
| 朴素贝叶斯 | 无调参、无 tuning 文件（如实标注） |
| 核岭回归 | **只有 `results.csv` 的最终参数，没有落盘的搜索明细** |

结论：10 个走随机搜索的模型中，**9 个有落盘记录、9/9 与 `results.csv` 完全一致、0 处不一致**；核岭回归缺落盘记录。核对可随时复跑：`python src/check_hyperparams.py`（只用标准库，不依赖 sklearn/lightgbm），输出 `outputs/check_hyperparams.md`。

两处需要如实标注的差异：

1. **核岭回归没有 `tuning_核岭回归.csv`**。`addendum_models.py` 的 `eval_tuned_reg()` 不写 tuning 文件（只有 `train.py` 的 `evaluate()` 写），所以它的 `alpha=1.4445` 只能从 `results.csv` 追溯，看不到 8 组搜索的逐组得分。要补需要重跑该脚本，会重刷 `results.csv` 中 3 行，不建议为归档而改动已封存的实验。
2. **SVM 与核岭回归的 `ny__gamma` 完全相同（1.9117e-3）**。两者在同一脚本、同一 `random_state=42`、同一 gamma 分布下搜索，随机采样序列重合，首个采样点同时被选为最优——这是可解释的巧合，不是复制粘贴。

**哪些是我读代码推的、文件里没直接写**：

- 「其余为 LightGBM 默认值（`subsample=1.0`、`reg_alpha=reg_lambda=0`）」——搜索空间未包含这些项，落地参数即库默认。
- 「SGDRegressor 的 learning_rate 默认 invscaling」——sklearn 库默认，脚本未覆写。
- 「随机森林 `n_estimators=300` 固定、bootstrap=True」——见 `train.py:67-71` 构造器，300 是写死的，未进搜索空间。

## 11. 超参到底在哪份数据上选的（拆到折）

`RandomizedSearchCV(cv=3)` 的调用位置：`train.py:102-105`、`addendum_models.py:73-75`。作用对象是 `X_tr, y_tr`。

| 环节 | 数据 | 行数 |
|---|---|---|
| 调参的搜索范围 | 训练集 | 41,566 |
| 每折拟合 | 训练集的 2/3 | 27,711 |
| 每折打分 | 训练集的 1/3 | 13,855 |
| 折数 | 3 折轮一遍（每份各当一次验证折） | — |
| 总拟合次数 | (6~10 组超参) × 3 折 = 18~30 次 | — |
| 打分指标 | `neg_mean_absolute_error` | — |
| 选出后 `refit=True` | 训练集全部 | 41,566 |
| 选择集参与吗 | **不参与超参选择**，只在 11 个模型调完后排名 | 8,907 |
| 测试集参与吗 | **完全不参与** | 8,908 |

### 折法细节（代码里没写明，由 `cv=3` 推得）

传整数 `cv=3` 时，sklearn 按估计器类型自动决定折法：

- 分类线（Pipeline 末步是 Classifier）→ `StratifiedKFold(n_splits=3)`，每折类别比例与训练集一致；
- 回归线（末步是 Regressor）→ `KFold(n_splits=3)`，不保证类别比例。

**两者都没有 `shuffle=True`**，折是按行序连续切的。这本来是个潜在风险——若 `train.csv` 按某列排过序，回归线的 3 折会系统性偏移。实测结果是否定的：

| 检查 | 结果 |
|---|---|
| Id 是否单调递增 | 是（2 ~ 79,146），即数据按 Id 排列 |
| 按行序 3 等分后的 Response 均值 | 5.633 / 5.638 / 5.640 |
| 三段等级占比与全量的最大偏差 | 0.421 / 0.322 / 0.383 个百分点 |
| 行号 vs Response 的 Spearman | r = −0.0013，p = 0.748 |
| 5,000 行滚动均值范围 | 5.573 ~ 5.738（无趋势） |

结论：行序相当于随机，不洗牌没有引入偏差；分类线另有 `stratify` 兜底。

### 一处已知的口径错位

调参按 MAE 排序，最终报告按 QWK 排序，两者不保证同序。现成反例在 `outputs/class_weight_ablation.csv`：

| 配置 | 硬标签 MAE | 硬标签 QWK |
|---|---|---|
| LightGBM分类 默认 | 1.149 | 0.5651 |
| LightGBM分类 balanced | 1.174（更差） | 0.5720（更高） |

MAE 更差的一组 QWK 反而更高。所以「调参选出的是 MAE 最优，不是 QWK 最优」这句要写进报告；它也能解释为什么调参 MAE 最优的 LightGBM分类与 LightGBM回归，最终 QWK 只差 0.0076。

## 12. 两个「验证」不是同一个东西

项目里同时存在两处验证数据，容易被混为一谈。代码只在其中一处留了名字（`valid`），这是命名缺陷。

| | ① CV 内部验证折 | ② 选择集（hold-out） |
|---|---|---|
| 数据来源 | 从训练集 41,566 里切出的 1/3 | 三层划分的第二层 |
| 行数 | 13,855（共 3 个不同切片轮流当） | 8,907（固定一份） |
| 代码里的名字 | **无**，sklearn 内部对象 | `X_va` / `y_va` / `qwk_valid` |
| 指标 | 只有 MAE（`scoring="neg_mean_absolute_error"`） | QWK（主）、MAE、Spearman |
| 用途 | 给 6-10 组超参排序，选一组 | 给 11 个模型排序，选一个 |
| 落盘位置 | `outputs/tuning_*.csv` 的 `mean_test_score` 列 | `outputs/results.csv` 全部指标列、`three_tier.csv` 的 `qwk_valid` |
| 有没有算过 QWK | **没有** | 是，这就是报告里的 QWK |

**所以报告里所有 `qwk_valid`、`qwk_cuts`、`mae`、`spearman` 数字，都出自 8,907 行的选择集，不是三折中的任何一折。**

`train.py:165` 是决定性证据：

```python
X_tr, X_va, y_tr, y_va = split_xy(X, y)   # 41,566 / 8,907
```

`split_xy()` 只返回两层，第三层测试集连函数都不给。`X_va` 就是 8,907。

### 如果要改名字

更准确的名字是 `X_sel`（selection set），把 CV 的折叫 `inner_fold`。改名会牵连 `train.py`、`addendum_models.py`、`ensemble.py`、`sklearn_zoo.py`、`three_tier.py`、四个消融脚本，以及已封存的 `results.csv` / `three_tier.csv` / `candidates.csv` 的列名。为一次术语澄清去动已封存的实验产物，风险大于收益，故不改，仅在此注明：**读代码时看到 `valid`，一律理解成选择集。**

## 13. 「调参」的具体含义：随机采样，不是网格，不是梯度

调参 = `RandomizedSearchCV` 在人工写死的 `space` 字典里**均匀随机抽 n_iter 组**，每组跑 3 折 CV、按平均 MAE 排名，取第一。没有梯度、没有贝叶斯代理模型、不做全组合穷举。

### 搜索空间的实际覆盖率（从 `tuning_*.csv` 数出来的）

| 模型 | 空间规模 | 采样组数 | 覆盖率 | 备注 |
|---|---|---|---|---|
| 单棵决策树 | 4 × 4 = 16 | 8 | 50.0% | 唯一接近穷举的 |
| 随机森林分类 / 回归 | 4 × 4 × 3 = 48 | 8 | 16.7% | `max_features` 只摸到 2 个值 |
| LightGBM分类 / 回归 | 2 × 3 × 3 × 3 × 3 = 162 | 10 | 6.2% | 但**每个维度都取满了**（见下） |
| K近邻分类 | 105 × 2 × 2 = 420 | 6 | **1.4%** | `n_neighbors` 只摸到 6 个值 |
| SVM / 核岭回归 | 3 个离散档 + 2 个连续维 | 8 | n/a | 连续维按 loguniform 抽 8 点 |
| 逻辑回归 / Ridge | 1 个连续维 | 8 | n/a | — |

### 两个值得写进报告的观察

**一是 LightGBM 的 10 个采样点其实覆盖得不错。** 5 个维度每一档都被摸到了：

| 维度 | 可选值 | 实际采到 |
|---|---|---|
| `n_estimators` | 400 / 700 | 2 / 2 |
| `learning_rate` | 0.03 / 0.05 / 0.1 | 3 / 3 |
| `num_leaves` | 31 / 63 / 127 | 3 / 3 |
| `min_child_samples` | 20 / 60 / 120 | 3 / 3 |
| `colsample_bytree` | 0.5 / 0.7 / 0.9 | 3 / 3 |

组合只覆盖 6.2%，但每个维度的边际效应都能看出来——这正是随机搜索在小预算下比网格搜索划算的原因（162 组全跑要 3 倍时间，收益未知）。

**二是 KNN 的空间下界可能把最优截掉了。** 6 个采样点的 `n_neighbors` 是 29 / 75 / 89 / 97 / 114 / 117，下界 15 到 28 完全空白。而按 `weights` 分组看，MAE 随 k 单调变差：

| 分组 | k=29 | k=75 | k=89 | k=97 | k=114 | k=117 |
|---|---|---|---|---|---|---|
| `weights=distance` | **1.6708** | — | — | — | 1.8335 | — |
| `weights=uniform` | — | 1.7824 | 1.8097 | 1.8155 | — | 1.8385 |

两组独立证据都指向「k 越小 MAE 越好」，而更小的 k 没被试过。所以 KNN 的 0.5612 不能当成「KNN 在本数据上的上限」来引用——它是「k ≥ 29 范围内最好的一组」。这条要如实标注，不能用来说明算法本身弱。

### 因此「最优超参」的准确说法

> 在**人工指定的离散空间**里、用**6-10 组随机采样**、以**3 折平均 MAE** 为目标，选出的最好一组。

三个限定词缺一不可。它不等于全局最优，也不等于 QWK 最优。要收紧这个口子，能做的是：把 `n_iter` 提到 40-60、把 KNN 的 `n_neighbors` 下界降到 5、把 `scoring` 换成自定义 QWK scorer（代价是每折都要跑一次 `fit_cuts`，整体慢 20 倍以上）。本项目没做，属于已知取舍。
