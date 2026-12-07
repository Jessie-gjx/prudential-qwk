# Stage-1 验证协议与超参总账

生成脚本：`src/stage1_audit.py`（只读产物，不训练）。数字来源：`outputs/stage1_models.csv`、`outputs/stage1_tuning/*.csv`、`outputs/preds_s1/*.npy`。

## 1. 验证集是什么

取消「选择集」之后，「验证集」不再是切出来的一份数据，而是**训练集内部的 5 折交叉验证**。

- 训练集 50,473 行（85%），测试集 8,908 行（15%，stratify, seed=42）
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

三个数据角色，只有两个数字：

| 数据 | 用途 | 谁在读 |
|---|---|---|
| 训练集 50,473 | 搜索超参、比较模型、学切点、最终重训 | `stage1_models.py` / `stage1_ensemble.py` / `stage2_dl.py` |
| 测试集 8,908 | 每个模型评一次，只作验收；不参与任何选择 | 同上，只调 `predict` |
| `data/test.csv` 19,765 | 最终 Kaggle 提交 | `predict_kaggle.py` |

## 2. 每个方法的验证集、待学超参、选择方法、学到的结果

统一说明：**loss func** 指模型本身优化的目标；**选择指标** 指在 CV 上挑超参用的数；两者不是一回事（本节末尾有量化）。

| 方法 | 线 | CV 验证集 | 待学超参（搜索空间） | 选择指标 | 搜索方法 | 学到的超参 | CV QWK | loss func |
|---|---|---|---|---|---|---|---|---|
| XGBoost分类 | 分类 | 5 折 × 10,095 行 | n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9] | neg_expected_MAE | RandomizedSearchCV, 3 组 × 5 折 | n_estimators=500, min_child_weight=10, max_depth=6, learning_rate=0.1, colsample_bytree=0.8 | 0.6559±0.0057 | 优化目标 softmax 交叉熵 + L2 叶子正则 |
| GBDT分类 | 分类 | 5 折 × 10,095 行 | learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈loguniform(1e-3, 10); max_bins∈[128, 255] | neg_expected_MAE | RandomizedSearchCV, 6 组 × 5 折 | l2_regularization=0.244, learning_rate=0.05, max_bins=128, max_leaf_nodes=63, min_samples_leaf=100 | 0.6542±0.0062 | 优化目标 多分类对数损失（每轮为 8 个类各拟合一棵树） |
| 逻辑回归 | 分类 | 5 折 × 10,095 行 | C∈loguniform(1e-3, 20) | neg_expected_MAE | RandomizedSearchCV, 8 组 × 5 折 | C=12.28 | 0.6205±0.0083 | 优化目标 multinomial 交叉熵（对数损失） |
| XGBoost回归 | 回归 | 5 折 × 10,095 行 | n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9] | neg_MAE | RandomizedSearchCV, 6 组 × 5 折 | subsample=0.7, n_estimators=300, min_child_weight=10, max_depth=8, learning_rate=0.03, colsample_bytree=0.7 | 0.6583±0.0062 | 优化目标 平方损失 + L2 叶子正则 |
| LightGBM回归 | 回归 | 5 折 × 10,095 行 | n_estimators∈[400, 700]; learning_rate∈[0.03, 0.05, 0.1]; num_leaves∈[31, 63, 127]; min_child_samples∈[20, 60, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.8, 1.0] | neg_MAE | RandomizedSearchCV, 8 组 × 5 折 | subsample=1, num_leaves=127, n_estimators=400, min_child_samples=120, learning_rate=0.03, colsample_bytree=0.7 | 0.6574±0.0064 | 优化目标 L2 损失（leaf-wise 生长） |
| GBDT回归 | 回归 | 5 折 × 10,095 行 | learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈loguniform(1e-3, 10); max_bins∈[128, 255] | neg_MAE | RandomizedSearchCV, 6 组 × 5 折 | l2_regularization=0.244, learning_rate=0.05, max_bins=128, max_leaf_nodes=63, min_samples_leaf=100 | 0.6559±0.0054 | 优化目标 平方损失（每轮拟合残差） |
| Ridge回归 | 回归 | 5 折 × 10,095 行 | alpha∈loguniform(1e-2, 1e3) | neg_MAE | RandomizedSearchCV, 8 组 × 5 折 | alpha=0.01952 | 0.6210±0.0075 | 优化目标 平方损失（L2 正则） |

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
| Stacking 元学习器权重（40 维 × 8 类 + 截距） | `LogisticRegression` on OOF 概率 | 训练集 OOF | 是（留一折重训） | 见 `stage1_ensemble_check.md` |
| 融合权重 | 固定 1/n（等权） | 不学 | 是 | 没有用测试集调权重 |

### 3.1 每个模型学到的 7 个切点（训练集 OOF）

| 模型 | θ₁ | θ₂ | θ₃ | θ₄ | θ₅ | θ₆ | θ₇ |
|---|---|---|---|---|---|---|---|
| XGBoost分类 | 2.542 | 3.657 | 4.285 | 4.919 | 5.669 | 6.294 | 6.867 |
| GBDT分类 | 2.628 | 3.641 | 4.468 | 5.124 | 5.620 | 6.206 | 6.877 |
| 逻辑回归 | 2.665 | 3.471 | 4.245 | 4.852 | 5.432 | 6.077 | 6.725 |
| XGBoost回归 | 2.729 | 3.615 | 4.320 | 5.025 | 5.597 | 6.247 | 6.874 |
| LightGBM回归 | 2.505 | 3.544 | 4.224 | 4.932 | 5.519 | 6.135 | 6.753 |
| GBDT回归 | 2.498 | 3.574 | 4.339 | 4.983 | 5.623 | 6.181 | 6.838 |
| Ridge回归 | 3.070 | 4.014 | 4.607 | 5.158 | 5.600 | 6.095 | 6.596 |

## 4. 测试集只被读一次

| 项 | 值 |
|---|---|
| CV 冠军（挑人依据） | 有序二分类堆叠(7×XGB) |
| CV QWK | 0.6612±0.0058 |
| 测试集 QWK（唯一一次验收） | 0.6571 |
| 差（CV − 测试） | +0.0041 |

其余模型的 `test_qwk` 留在 `outputs/stage1_models.csv` 里作诊断记录，**不进任何对比表**。18 个候选各评一次测试集，等于把测试集又当了一遍选择集——旧方案的 0.005 乐观偏差就是这么来的，所以这次只允许 CV 冠军读一次，并用它自己的差（CV − 测试）检查有没有系统性偏高。

## 5. 静态检查：谁读了测试集

```
predict_kaggle.py:1: """最终 Kaggle 提交：用全量 59,381 行重训 CV 冠军，对 data/test.csv 出预测。
predict_kaggle.py:107: test_ids = pd.read_csv(DATA / "test.csv")["Id"]
predict_kaggle.py:150: te_raw = add_features(pd.read_csv(DATA / "test.csv"))
predict_kaggle.py:151: X_te = te_raw[X.columns]
predict_kaggle.py:152: s_te = S.score_of(est, X_te, S.MODELS[name]["family"])
predict_kaggle.py:175: f"- 提交行数 {len(sub)}；Id 与 `data/test.csv` 同序；取值范围 "
stage1_audit.py:42: X_tr, X_te, y_tr, y_te, pre, info = make_split()
stage1_audit.py:49: return dict(n_train=len(X_tr), n_test=len(X_te), folds=pd.DataFrame(rows),
stage1_audit.py:53: test_ids_used=len(X_te),
stage1_audit.py:152: a("| `data/test.csv` 19,765 | 最终 Kaggle 提交 | `predict_kaggle.py` |")
stage1_ensemble.py:119: X_tr, X_te, y_tr, y_te, pre, info = make_split()
stage1_models.py:263: X_tr, X_te, y_tr, y_te, pre, info = make_split()
stage1_models.py:296: prob_te = est.predict_proba(X_te)
stage1_models.py:303: s_te = est.predict(X_te)
stage1_winner.py:55: te = pd.read_csv(DATA / "test.csv")
stage1_winner.py:182: test_raw = bst.predict(xgb.DMatrix(X_te))
stage1_winner.py:203: test_p = np.zeros((len(X_te), 7))
stage1_winner.py:215: fold_test.append(bst.predict(xgb.DMatrix(X_te)))
stage1_winner.py:241: X_te = X.iloc[idx_te].astype(np.float32)
stage1_winner.py:247: print(f"冠军特征维度 {X.shape}；训练 {len(X_tr)} / 测试 {len(X_te)}；Kaggle 待预测 {len(X_kaggle)}",
stage1_winner.py:250: "n_features": X.shape[1], "train": len(X_tr), "test": len(X_te),
stage1_winner.py:255: oof, test_raw, row = run_reg(X_tr, X_te, y_tr, y_te, fid, "reg:squarederror", 700,
stage1_winner.py:260: oof_p, test_p, row = run_reg(X_tr, X_te, y_tr, y_te, fid, "count:poisson", 800,
stage1_winner.py:265: row, prob_te, prob_oof = run_ordinal_binary(X_tr, X_te, y_tr, y_te, fid)
```
