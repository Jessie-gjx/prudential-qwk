# Stage-1 验证协议与超参总账

生成脚本：`src/stage1_audit.py`（只读产物，不训练）。数字来源：`outputs/stage1_models.csv`、`outputs/stage1_tuning/*.csv`、`outputs/preds_s1/*.npy`。

## 1. 验证集是什么

「验证集」不是切出来的一份数据，而是**训练集内部的 5 折交叉验证**。

- 训练集 50,473 行 = `data/train.csv` 的 85%（没有选择集）
- 外层 CV：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- 内层 CV：`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`，只用来在该折训练部分学 7 个切点
- 每折验证 10,095 行，全训练集均值 5.6368，等级 3 占比 1.706%

| 折 | 训练行数 | 验证行数 | 验证集 Response 均值 | 验证集等级3占比% |
|---|---|---|---|---|
| 1 | 40,378 | 10,095 | 5.6368 | 1.704 |
| 2 | 40,378 | 10,095 | 5.6372 | 1.704 |
| 3 | 40,378 | 10,095 | 5.6368 | 1.714 |
| 4 | 40,379 | 10,094 | 5.6369 | 1.704 |
| 5 | 40,379 | 10,094 | 5.6363 | 1.704 |

两份数据，两个角色：

| 数据 | 用途 | 谁在读 |
|---|---|---|
| 训练集 50,473（`data/train.csv` 的 85%，有标签） | 搜索超参、比较模型、学切点、最终重训 | `stage1_models.py` / `stage1_ensemble.py` / `stage1_winner.py` / `stage2_dl.py` |
| 留出测试集 8,908（同一刀的 15%，有标签） | 模型锁定后评一次，不参与任何挑选 | `evaluate_test.py` |
| Kaggle 测试集 19,765（`data/test.csv`，无标签） | 只出 `submission.csv`，成绩由 Kaggle 提交给出 | `predict_kaggle.py` |

**模型之间的比较只看 5 折 CV。** 测试分只属于 CV 冠军一行；其余模型的测试列必须为空，否则它就成了第二个选择集。

## 2. 每个方法的验证集、待学超参、选择方法、学到的结果

统一说明：**loss func** 指模型本身优化的目标；**选择指标** 指在 CV 上挑超参用的数；两者不是一回事（本节末尾有量化）。

| 方法 | 线 | CV 验证集 | 待学超参（搜索空间） | 选择指标 | 搜索方法 | 学到的超参 | CV QWK | loss func |
|---|---|---|---|---|---|---|---|---|
| XGBoost分类 | 分类 | 5 折 × 10,095 行 | n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9] | neg_expected_MAE | RandomizedSearchCV, 6 组 × 5 折 | subsample=0.7, n_estimators=300, min_child_weight=10, max_depth=4, learning_rate=0.1, colsample_bytree=0.7 | 0.6547±0.0065 | 优化目标 softmax 交叉熵 + L2 叶子正则 |
| GBDT分类 | 分类 | 5 折 × 10,095 行 | learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈loguniform(1e-3, 10); max_bins∈[128, 255] | neg_expected_MAE | RandomizedSearchCV, 6 组 × 5 折 | l2_regularization=0.244, learning_rate=0.05, max_bins=128, max_leaf_nodes=63, min_samples_leaf=100 | 0.6542±0.0063 | 优化目标 多分类对数损失（每轮为 8 个类各拟合一棵树） |
| LightGBM分类 | 分类 | 5 折 × 10,095 行 | n_estimators∈[400, 600]; learning_rate∈[0.03, 0.05, 0.08]; num_leaves∈[31, 63, 127]; min_child_samples∈[20, 60, 120]; colsample_bytree∈[0.6, 0.8] | neg_expected_MAE | RandomizedSearchCV, 5 组 × 5 折 | num_leaves=127, n_estimators=600, min_child_samples=20, learning_rate=0.05, colsample_bytree=0.8 | 0.6439±0.0075 | 优化目标 多分类交叉熵（leaf-wise 生长） |
| 随机森林分类 | 分类 | 5 折 × 10,095 行 | max_depth∈[None, 14, 20, 28]; min_samples_leaf∈[1, 3, 6, 12]; max_features∈['sqrt', 0.25, 0.5] | neg_expected_MAE | RandomizedSearchCV, 6 组 × 5 折 | min_samples_leaf=1, max_features=0.25, max_depth=28 | 0.6289±0.0060 | 优化目标 Gini 不纯度（分类树的分裂准则） |
| 逻辑回归 | 分类 | 5 折 × 10,095 行 | C∈loguniform(1e-3, 20) | neg_expected_MAE | RandomizedSearchCV, 8 组 × 5 折 | C=12.28 | 0.6205±0.0083 | 优化目标 multinomial 交叉熵（对数损失） |
| XGBoost回归 | 回归 | 5 折 × 10,095 行 | n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9] | neg_MAE | RandomizedSearchCV, 6 组 × 5 折 | subsample=0.7, n_estimators=300, min_child_weight=10, max_depth=8, learning_rate=0.03, colsample_bytree=0.7 | 0.6582±0.0061 | 优化目标 平方损失 + L2 叶子正则 |
| LightGBM回归 | 回归 | 5 折 × 10,095 行 | n_estimators∈[400, 700]; learning_rate∈[0.03, 0.05, 0.1]; num_leaves∈[31, 63, 127]; min_child_samples∈[20, 60, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.8, 1.0] | neg_MAE | RandomizedSearchCV, 8 组 × 5 折 | subsample=1, num_leaves=127, n_estimators=400, min_child_samples=120, learning_rate=0.03, colsample_bytree=0.7 | 0.6575±0.0065 | 优化目标 L2 损失（leaf-wise 生长） |
| GBDT回归 | 回归 | 5 折 × 10,095 行 | learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈loguniform(1e-3, 10); max_bins∈[128, 255] | neg_MAE | RandomizedSearchCV, 6 组 × 5 折 | l2_regularization=0.244, learning_rate=0.05, max_bins=128, max_leaf_nodes=63, min_samples_leaf=100 | 0.6558±0.0052 | 优化目标 平方损失（每轮拟合残差） |
| 随机森林回归 | 回归 | 5 折 × 10,095 行 | max_depth∈[None, 14, 20, 28]; min_samples_leaf∈[1, 3, 6, 12]; max_features∈['sqrt', 0.25, 0.5] | neg_MAE | RandomizedSearchCV, 6 组 × 5 折 | min_samples_leaf=1, max_features=0.25, max_depth=28 | 0.6411±0.0058 | 优化目标 平方误差（回归树的分裂准则） |
| Ridge回归 | 回归 | 5 折 × 10,095 行 | alpha∈loguniform(1e-2, 1e3) | neg_MAE | RandomizedSearchCV, 8 组 × 5 折 | alpha=0.01952 | 0.6206±0.0078 | 优化目标 平方损失（L2 正则） |
| MLP回归 | 深度学习 | 5 折 × 10,095 行 | lr∈loguniform(3e-4, 5e-3); weight_decay∈loguniform(1e-6, 1e-2); dropout∈[0.0, 0.1, 0.2, 0.3, 0.4]; hidden∈[(256,128,64), (512,256), (256,128), (512,256,128), (128,64)]; batch_size∈[256, 512, 1024] | neg_MAE | 随机搜索（自实现，numpy RNG）, 12 组 × 5 折 | lr=0.0004631, weight_decay=0.0005398, dropout=0.4, hidden=[512, 256, 128], batch_size=512 | 0.6252±0.0040 | MSE（回归头） |
| 深度有序回归CORAL | 深度学习 | 5 折 × 10,095 行 | lr∈loguniform(3e-4, 5e-3); weight_decay∈loguniform(1e-6, 1e-2); dropout∈[0.0, 0.1, 0.2, 0.3, 0.4]; hidden∈[(256,128,64), (512,256), (256,128), (512,256,128), (128,64)]; batch_size∈[256, 512, 1024] | neg_MAE | 随机搜索（自实现，numpy RNG）, 12 组 × 5 折 | lr=0.0007503, weight_decay=3.033e-05, dropout=0.4, hidden=[256, 128, 64], batch_size=512 | 0.6336±0.0069 | 7 × 二分类 BCE（累积 logit，CORAL） |

### 2.1 选择指标为什么不再用 argmax 硬标签的 MAE

旧版分类线用 `neg_mean_absolute_error`（对 `predict()` 返回的硬标签算 MAE）调参，但最终输出走的是「概率期望 + 切点」这条路线。用一条自己都不用的路线去挑超参，等于让模型在错误的代理目标上最优。Stage-1 改成自定义 scorer：

```python
def expected_scorer(est, X, y):          # 分类线专用
    p = est.predict_proba(X)
    return -mean_absolute_error(y, p @ est.classes_)
```

回归线本来就输出连续分数，所以仍用 `neg_mean_absolute_error`。两条线的搜索目标因此对齐到**同一个物理量**：连续分数与 1-8 的绝对偏差。

## 3. 验证集之外学到的参数（不在 CV 里挑，但确实从数据里学）

这些参数不参与「选模型」，但它们同样是从训练数据里估计出来的，必须交代清楚，否则「只用训练集」这句话就成了空话。

| 参数 | 在哪学 | 学自多少数据 | 是否进 CV | 说明 |
|---|---|---|---|---|
| 缺失值填充值（131 个数值列的中位数 + 缺失指示变量） | `build_xy()` 的 `SimpleImputer` | 训练集 50,473 | 否（Pipeline 随模型一起 fit） | 每折内部重新拟合，测试集用训练集的值 |
| 标准化均值/方差（131 维） | `StandardScaler` | 训练集 50,473 | 否 | 同上 |
| `Product_Info_2` 独热编码词表（19 类） | `OneHotEncoder` | 训练集 | 否 | `handle_unknown='ignore'` |
| 7 个切点 θ₁…θ₇ | `fit_cuts()` 在 OOF 分数上做 Powell 搜索 | 训练集 OOF 分数 50,473 | 是（每折重学） | 测试集用全训练集 OOF 学的那一套 |
| 早停轮数 `n_iter_`（GBDT 两族） | `HistGradientBoosting` 内部按 10% 验证切分早停 | 每折训练部分的 90% | 部分（在折内） | 不是搜索空间里的超参，是拟合出来的 |
| 早停轮数（深度学习两网络） | `train_nn()` 内按 10% 早停集取值，patience=8 | 每折训练部分再切 10% | 部分（在折内） | 不是搜索空间里的超参，是拟合出来的；轮数记在行内 `note` |
| Stacking 元学习器权重（40 维 × 8 类 + 截距） | `LogisticRegression` on OOF 概率 | 训练集 OOF | 是（留一折重训） | 见 `stage1_ensemble_check.md` |
| 融合权重 | 固定 1/n（等权） | 不学 | 是 | 没有用测试集调权重 |

### 3.1 每个模型学到的 7 个切点（训练集 OOF）

| 模型 | θ₁ | θ₂ | θ₃ | θ₄ | θ₅ | θ₆ | θ₇ |
|---|---|---|---|---|---|---|---|
| XGBoost分类 | 2.687 | 3.731 | 4.448 | 5.069 | 5.658 | 6.273 | 6.797 |
| GBDT分类 | 2.628 | 3.641 | 4.468 | 5.124 | 5.620 | 6.230 | 6.882 |
| LightGBM分类 | 2.402 | 3.697 | 4.541 | 5.246 | 5.893 | 6.437 | 7.430 |
| 随机森林分类 | 2.926 | 3.825 | 4.544 | 5.074 | 5.476 | 6.236 | 6.744 |
| 逻辑回归 | 2.665 | 3.471 | 4.245 | 4.852 | 5.432 | 6.077 | 6.725 |
| XGBoost回归 | 2.729 | 3.615 | 4.320 | 5.025 | 5.597 | 6.247 | 6.873 |
| LightGBM回归 | 2.526 | 3.440 | 4.195 | 4.849 | 5.440 | 6.112 | 6.823 |
| GBDT回归 | 2.498 | 3.573 | 4.310 | 4.961 | 5.623 | 6.215 | 6.809 |
| 随机森林回归 | 2.754 | 3.676 | 4.334 | 4.926 | 5.490 | 6.200 | 6.742 |
| Ridge回归 | 3.072 | 4.016 | 4.606 | 5.158 | 5.600 | 6.099 | 6.596 |

## 4. 冠军怎么选

| 项 | 值 |
|---|---|
| 候选总数 | 15（注册表 10 + 榜单范式 + 深度） |
| 挑人依据 | 5 折 CV 上的 `cv_qwk_mean` 最大 |
| CV 冠军 | 有序二分类堆叠(7×XGB) |
| CV QWK | 0.6620±0.0056 |
| 与第二名差 | +0.0016（XGB泊松回归+切点） |

只有 CV 冠军被拿去重训并生成 `submission.csv`。榜单分数由 Kaggle 给，本地不产生任何「测试集成绩」——所以不存在把测试集当第二选择集的路径。

## 5. 静态检查：谁读了 data/test.csv

```
predict_kaggle.py:1: """最终 Kaggle 提交：用全量 59,381 行重训 CV 冠军，对 data/test.csv 出预测。
predict_kaggle.py:108: test_ids = pd.read_csv(DATA / "test.csv")["Id"]
predict_kaggle.py:162: te_raw = add_features(pd.read_csv(DATA / "test.csv"))
predict_kaggle.py:182: f"- 提交行数 {len(sub)}；Id 与 `data/test.csv` 同序；取值范围 "
stage1_audit.py:5: 总账里 test 列最多 1 行非空）。data/test.csv 19,765 行（无标签）只用于出 submission。
stage1_audit.py:52: test_csv = OUT / "stage1_test.csv"
stage1_audit.py:174: a("| Kaggle 测试集 19,765（`data/test.csv`，无标签） | 只出 `submission.csv`，成绩由 Kaggle 提交给出 | `predi
stage1_audit.py:269: a("## 5. 静态检查：谁读了 data/test.csv\n")
stage1_audit.py:273: a("`data/test.csv` 只允许被 `predict_kaggle.py` / `stage1_winner.py`（出 Kaggle 预测）读到；"
stage1_winner.py:11: （模型比较只看这里），留出测试集 8,908 行不参与任何选择；data/test.csv 19,765 行
stage1_winner.py:57: te = pd.read_csv(DATA / "test.csv")
stage1_winner.py:129: 本地没有留出测试集：这里只报 5 折 CV。kaggle_raw 是 data/test.csv 的连续分数，
stage1_winner.py:157: np.save(PRED_S1 / f"W_{name}_kaggle.npy", np.asarray(kaggle_raw, dtype=float))
```
`data/test.csv` 只允许被 `predict_kaggle.py` / `stage1_winner.py`（出 Kaggle 预测）读到；本地测试集（8,908 行）只允许被 `evaluate_test.py` 读到。任何评分代码读到它们都算越界。

