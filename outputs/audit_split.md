# 数据划分审计（三层 70 / 15 / 15）

生成脚本：`src/audit_split.py`　数据：`data/train.csv`　比例：70% / 15% / 15%

## 1. 划分的唯一性与可复现

- 原始表 59,381 行 × 128 列；特征矩阵 59,381 × 132
- `split_xy(X, y)` 第一刀切掉测试集（15%），第二刀从剩下的 85% 切出选择集（17.65%）
- 结果：训练 41,566 / 选择 8,907 / 测试 8,908，合计 59,381
- 建模脚本只拿到前两份（`make_split` 不返回测试集）；测试集只在 `three_tier.py` 与 `predict_test.py` 里出现
- 选择集标签指纹 `_y_valid.npy` = `cc2890f34f80`，本次重建 = `cc2890f34f80` → **逐元素一致**

| 等级 | 全量 | 训练集 | 选择集 | 测试集 |
|---|---|---|---|---|
| 1 | 10.45% | 10.45% | 10.45% | 10.45% |
| 2 | 11.03% | 11.03% | 11.04% | 11.04% |
| 3 | 1.71% | 1.71% | 1.71% | 1.71% |
| 4 | 2.40% | 2.41% | 2.40% | 2.40% |
| 5 | 9.15% | 9.15% | 9.15% | 9.15% |
| 6 | 18.92% | 18.92% | 18.92% | 18.92% |
| 7 | 13.52% | 13.52% | 13.52% | 13.52% |
| 8 | 32.82% | 32.82% | 32.82% | 32.82% |

两次切分都 `stratify=y`，每一级的占比在三份里都对齐到小数点后两位，所以 QWK 不会被类别比例漂移污染。

## 2. 静态扫描：还有谁自己切了一刀

划分必须只有一处定义。除了 `split.py` 内部（它本来就在做这件事）和本脚本的「选择集对半」自查，其它任何 `train_test_split` 调用都算绕过。

| 脚本 | 行 | 参数 | 判定 |
|---|---|---|---|
| `split.py` | 42 | `test_size=r_te, random_state=seed, stratify=y` | 划分定义处（允许） |
| `split.py` | 44 | `test_size=r_va / (r_tr + r_va), random_state=seed, stratify=` | 划分定义处（允许） |
| `split.py` | 70 | `test_size=r_te, random_state=seed, stratify=y` | 划分定义处（允许） |
| `split.py` | 72 | `test_size=r_va / (r_tr + r_va), random_state=seed, stratify=` | 划分定义处（允许） |

**0 处绕过**——所有建模脚本都通过 `split.split_xy()` 拿数据。

## 3. 预测缓存与选择集的对齐

| 文件 | 长度 | dtype | 与选择集等长 |
|---|---|---|---|
| `ENS_Stacking·LR元学习器.npy` | 8,907 | float64 | 是 |
| `ENS_回归融合·RF+LGB.npy` | 8,907 | float64 | 是 |
| `ENS_软投票·3模型.npy` | 8,907 | float64 | 是 |
| `ENS_软投票·5模型.npy` | 8,907 | float64 | 是 |
| `K近邻分类.npy` | 8,907 | float64 | 是 |
| `K近邻分类_proba.npy` | 8,907 | float64 | 是 |
| `LightGBM分类.npy` | 8,907 | float64 | 是 |
| `LightGBM分类_proba.npy` | 8,907 | float64 | 是 |
| `LightGBM回归.npy` | 8,907 | float64 | 是 |
| `Ridge回归.npy` | 8,907 | float64 | 是 |
| `SVMRBF核.npy` | 8,907 | float64 | 是 |
| `单棵决策树.npy` | 8,907 | float64 | 是 |
| `单棵决策树_proba.npy` | 8,907 | float64 | 是 |
| `朴素贝叶斯.npy` | 8,907 | float64 | 是 |
| `核岭回归.npy` | 8,907 | float64 | 是 |
| `逻辑回归.npy` | 8,907 | float64 | 是 |
| `逻辑回归_proba.npy` | 8,907 | float64 | 是 |
| `随机森林分类.npy` | 8,907 | float64 | 是 |
| `随机森林分类_proba.npy` | 8,907 | float64 | 是 |
| `随机森林回归.npy` | 8,907 | float64 | 是 |

## 4. 关键步骤的数据来源（静态检查）

| 步骤 | 允许的数据 | 实际传入 | 判定 |
|---|---|---|---|
| `ablation_missing.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `ablation_route.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `addendum_models.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `addendum_models.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `check_three_tier.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `class_weight_ablation.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `common.py` 学切点 | 仅训练集标签 | `y_true` | 正确 |
| `ensemble.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `ensemble.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `ordinal_sklearn.py` 学切点 | 仅训练集标签 | `y` | 正确 |
| `predict_test.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `predict_test.py` 学切点 | 仅训练集标签 | `ya` | 正确 |
| `repair_cls_preds.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `sklearn_zoo.py` 学切点 | 仅训练集标签 | `y_tr.iloc[fit_idx]` | 正确 |
| `three_tier.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `train.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `train.py` 学切点 | 仅训练集标签 | `y_tr` | 正确 |
| `train.py` 学切点 | 仅训练集标签 | `y_tr.iloc[idx]` | 正确 |

`ordinal_*.py` 里的 `y` 出现在 `OrdinalThresholdRegressor.fit()` 内部，是那一次拟合收到的标签，折外的验证标签不会流进去。

`cross_val_predict` 全部作用在训练集上（3 折），因此 OOF 分数里没有选择集、更没有测试集的信息。

## 5. 选择集与测试集怎么分工

三层里最容易搞混的是后两层。本项目的用法：

| | 选择集 | 本地测试集 |
|---|---|---|
| 规模 | 8,907 | 8,908 |
| 用来做什么 | 横向比较 11 个模型，挑一个 | 只评被挑中的那一个 |
| 读了会怎样 | 读多少次都行（这是它的职责） | 读一次就作废，之后的数字都不可信 |
| 谁在读 | `train.py`、`ensemble.py`、`sklearn_zoo.py`、`three_tier.py` | 只有 `three_tier.py` |

这一刀切掉的是「对一组数取最大值，结果必然乐观」这个陷阱：如果选择和报告用同一份数据，报出来的成绩天然偏高。三层方案下，选择集的最大值只用来**指认**一个模型，真实水平由测试集给出。