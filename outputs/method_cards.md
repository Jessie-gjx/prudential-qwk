# 方法卡

共 12 个方法。CV 数字来自 `outputs/stage1_rows/*.json`，验证集口径由 `src/split.py` 固定。

| 模型 | 类型 | 损失函数 | 选择指标 | 学到的超参 | CV QWK | 搜索/嵌套耗时 |
|---|---|---|---|---|---|---|
| XGBoost回归 | 回归 | 平方损失 + L2 叶子正则 | neg_mean_absolute_error | subsample=0.7; n_estimators=300; min_child_weight=10; max_depth=8; learning_rate=0.03; colsample_bytree=0.7 | 0.6582±0.0061 | 190s / 266s |
| LightGBM回归 | 回归 | L2 损失（leaf-wise 生长） | neg_mean_absolute_error | subsample=1.0; num_leaves=127; n_estimators=400; min_child_samples=120; learning_rate=0.03; colsample_bytree=0.7 | 0.6575±0.0065 | 441s / 309s |
| GBDT回归 | 回归 | 平方损失（每轮拟合残差） | neg_mean_absolute_error | l2_regularization=0.24400607090817547; learning_rate=0.05; max_bins=128; max_leaf_nodes=63; min_samples_leaf=100 | 0.6558±0.0052 | 258s / 172s |
| XGBoost分类 | 分类 | softmax 交叉熵 + L2 叶子正则 | neg_expected_MAE（概率期望后算 MAE） | subsample=0.7; n_estimators=300; min_child_weight=10; max_depth=4; learning_rate=0.1; colsample_bytree=0.7 | 0.6547±0.0065 | 1535s / 943s |
| GBDT分类 | 分类 | 多分类对数损失（每轮为 8 个类各拟合一棵树） | neg_expected_MAE（概率期望后算 MAE） | l2_regularization=0.24400607090817547; learning_rate=0.05; max_bins=128; max_leaf_nodes=63; min_samples_leaf=100 | 0.6542±0.0063 | 3341s / 718s |
| LightGBM分类 | 分类 | 多分类交叉熵（leaf-wise 生长） | neg_expected_MAE（概率期望后算 MAE） | num_leaves=127; n_estimators=600; min_child_samples=20; learning_rate=0.05; colsample_bytree=0.8 | 0.6439±0.0075 | 3685s / 1190s |
| 随机森林回归 | 回归 | 平方误差（回归树的分裂准则） | neg_mean_absolute_error | min_samples_leaf=1; max_features=0.25; max_depth=28 | 0.6411±0.0058 | 946s / 1528s |
| 深度有序回归CORAL | 深度学习 | 7 × 二分类 BCE（累积 logit，CORAL） | neg_mean_absolute_error（连续分数） | lr=0.0007502924238709242; weight_decay=3.032765451962617e-05; dropout=0.4; hidden=[256, 128, 64]; batch_size=512 | 0.6336±0.0069 | 1435s / 182s |
| 随机森林分类 | 分类 | Gini 不纯度（分类树的分裂准则） | neg_expected_MAE（概率期望后算 MAE） | min_samples_leaf=1; max_features=0.25; max_depth=28 | 0.6289±0.0060 | 677s / 629s |
| MLP回归 | 深度学习 | MSE（回归头） | neg_mean_absolute_error（连续分数） | lr=0.0004630625698972648; weight_decay=0.0005397539297668069; dropout=0.4; hidden=[512, 256, 128]; batch_size=512 | 0.6252±0.0040 | 1012s / 350s |
| Ridge回归 | 回归 | 平方损失（L2 正则） | neg_mean_absolute_error | alpha=0.0195172246414495 | 0.6206±0.0078 | 49s / 55s |
| 逻辑回归 | 分类 | multinomial 交叉熵（对数损失） | neg_expected_MAE（概率期望后算 MAE） | C=12.275826710862336 | 0.6205±0.0083 | 876s / 363s |

## 逐方法明细

### XGBoost回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：平方损失 + L2 叶子正则
- **需学习的超参**：n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_mean_absolute_error
- **学到的超参**：subsample=0.7; n_estimators=300; min_child_weight=10; max_depth=8; learning_rate=0.03; colsample_bytree=0.7
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.729 3.615 4.320 5.025 5.597 6.247 6.873
- **CV QWK**：0.6582 ± 0.0061（逐折 0.6605   0.6546   0.6496   0.6587   0.6679）
- **CV MAE**：1.3421；**Spearman**：0.7179
- **耗时**：搜索 190s，嵌套 266s

### LightGBM回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：L2 损失（leaf-wise 生长）
- **需学习的超参**：n_estimators∈[400, 700]; learning_rate∈[0.03, 0.05, 0.1]; num_leaves∈[31, 63, 127]; min_child_samples∈[20, 60, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.8, 1.0]
- **搜索方法**：RandomizedSearchCV，8 组 × 5 折
- **选择指标**：neg_mean_absolute_error
- **学到的超参**：subsample=1.0; num_leaves=127; n_estimators=400; min_child_samples=120; learning_rate=0.03; colsample_bytree=0.7
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.526 3.440 4.195 4.849 5.440 6.112 6.823
- **CV QWK**：0.6575 ± 0.0065（逐折 0.6597   0.6548   0.6470   0.6592   0.6669）
- **CV MAE**：1.3271；**Spearman**：0.7139
- **耗时**：搜索 441s，嵌套 309s

### GBDT回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：平方损失（每轮拟合残差）
- **需学习的超参**：learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈<scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x000001E258CFA060>; max_bins∈[128, 255]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_mean_absolute_error
- **学到的超参**：l2_regularization=0.24400607090817547; learning_rate=0.05; max_bins=128; max_leaf_nodes=63; min_samples_leaf=100
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.498 3.573 4.310 4.961 5.623 6.215 6.809
- **CV QWK**：0.6558 ± 0.0052（逐折 0.6598   0.6531   0.6485   0.6541   0.6634）
- **CV MAE**：1.3324；**Spearman**：0.7145
- **耗时**：搜索 258s，嵌套 172s

### XGBoost分类

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：softmax 交叉熵 + L2 叶子正则
- **需学习的超参**：n_estimators∈[300, 500]; learning_rate∈[0.03, 0.05, 0.1]; max_depth∈[4, 6, 8]; min_child_weight∈[10, 50, 120]; colsample_bytree∈[0.5, 0.7, 0.9]; subsample∈[0.7, 0.9]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_expected_MAE（概率期望后算 MAE）
- **学到的超参**：subsample=0.7; n_estimators=300; min_child_weight=10; max_depth=4; learning_rate=0.1; colsample_bytree=0.7
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.687 3.731 4.448 5.069 5.658 6.273 6.797
- **CV QWK**：0.6547 ± 0.0065（逐折 0.6548   0.6507   0.6457   0.6571   0.6651）
- **CV MAE**：1.3394；**Spearman**：0.7210
- **耗时**：搜索 1535s，嵌套 943s

### GBDT分类

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：多分类对数损失（每轮为 8 个类各拟合一棵树）
- **需学习的超参**：learning_rate∈[0.03, 0.05, 0.08]; max_leaf_nodes∈[15, 31, 63]; min_samples_leaf∈[20, 50, 100]; l2_regularization∈<scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x000002193F9E5A90>; max_bins∈[128, 255]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_expected_MAE（概率期望后算 MAE）
- **学到的超参**：l2_regularization=0.24400607090817547; learning_rate=0.05; max_bins=128; max_leaf_nodes=63; min_samples_leaf=100
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.628 3.641 4.468 5.124 5.620 6.230 6.882
- **CV QWK**：0.6542 ± 0.0063（逐折 0.6533   0.6475   0.6478   0.6582   0.6639）
- **CV MAE**：1.3273；**Spearman**：0.7197
- **耗时**：搜索 3341s，嵌套 718s

### LightGBM分类

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：多分类交叉熵（leaf-wise 生长）
- **需学习的超参**：n_estimators∈[400, 600]; learning_rate∈[0.03, 0.05, 0.08]; num_leaves∈[31, 63, 127]; min_child_samples∈[20, 60, 120]; colsample_bytree∈[0.6, 0.8]
- **搜索方法**：RandomizedSearchCV，5 组 × 5 折
- **选择指标**：neg_expected_MAE（概率期望后算 MAE）
- **学到的超参**：num_leaves=127; n_estimators=600; min_child_samples=20; learning_rate=0.05; colsample_bytree=0.8
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.402 3.697 4.541 5.246 5.893 6.437 7.430
- **CV QWK**：0.6439 ± 0.0075（逐折 0.6382   0.6389   0.6372   0.6489   0.6562）
- **CV MAE**：1.1995；**Spearman**：0.7153
- **耗时**：搜索 3685s，嵌套 1190s

### 随机森林回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：平方误差（回归树的分裂准则）
- **需学习的超参**：max_depth∈[None, 14, 20, 28]; min_samples_leaf∈[1, 3, 6, 12]; max_features∈['sqrt', 0.25, 0.5]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_mean_absolute_error
- **学到的超参**：min_samples_leaf=1; max_features=0.25; max_depth=28
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.754 3.676 4.334 4.926 5.490 6.200 6.742
- **CV QWK**：0.6411 ± 0.0058（逐折 0.6440   0.6373   0.6331   0.6411   0.6500）
- **CV MAE**：1.3844；**Spearman**：0.7082
- **耗时**：搜索 946s，嵌套 1528s

### 深度有序回归CORAL

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：7 × 二分类 BCE（累积 logit，CORAL）
- **需学习的超参**：lr∈loguniform(3e-4, 5e-3); weight_decay∈loguniform(1e-6, 1e-2); dropout∈[0.0, 0.1, 0.2, 0.3, 0.4]; hidden∈[(256,128,64), (512,256), (256,128), (512,256,128), (128,64)]; batch_size∈[256, 512, 1024]
- **搜索方法**：随机搜索（自实现 numpy RNG），12 组 × 5 折
- **选择指标**：neg_mean_absolute_error（连续分数）
- **学到的超参**：lr=0.0007502924238709242; weight_decay=3.032765451962617e-05; dropout=0.4; hidden=[256, 128, 64]; batch_size=512
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.202 3.351 4.325 5.207 5.845 6.546 7.120
- **CV QWK**：0.6336 ± 0.0069（逐折 0.6359 0.6301 0.6229 0.6350 0.6439）
- **CV MAE**：1.3152；**Spearman**：0.6915
- **耗时**：搜索 1435s，嵌套 182s

### 随机森林分类

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：Gini 不纯度（分类树的分裂准则）
- **需学习的超参**：max_depth∈[None, 14, 20, 28]; min_samples_leaf∈[1, 3, 6, 12]; max_features∈['sqrt', 0.25, 0.5]
- **搜索方法**：RandomizedSearchCV，6 组 × 5 折
- **选择指标**：neg_expected_MAE（概率期望后算 MAE）
- **学到的超参**：min_samples_leaf=1; max_features=0.25; max_depth=28
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.926 3.825 4.544 5.074 5.476 6.236 6.744
- **CV QWK**：0.6289 ± 0.0060（逐折 0.6319   0.6233   0.6215   0.6300   0.6380）
- **CV MAE**：1.4014；**Spearman**：0.7052
- **耗时**：搜索 677s，嵌套 629s

### MLP回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：MSE（回归头）
- **需学习的超参**：lr∈loguniform(3e-4, 5e-3); weight_decay∈loguniform(1e-6, 1e-2); dropout∈[0.0, 0.1, 0.2, 0.3, 0.4]; hidden∈[(256,128,64), (512,256), (256,128), (512,256,128), (128,64)]; batch_size∈[256, 512, 1024]
- **搜索方法**：随机搜索（自实现 numpy RNG），12 组 × 5 折
- **选择指标**：neg_mean_absolute_error（连续分数）
- **学到的超参**：lr=0.0004630625698972648; weight_decay=0.0005397539297668069; dropout=0.4; hidden=[512, 256, 128]; batch_size=512
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.429 3.593 4.506 5.325 5.904 6.571 7.131
- **CV QWK**：0.6252 ± 0.0040（逐折 0.6273 0.6205 0.6219 0.6247 0.6317）
- **CV MAE**：1.3374；**Spearman**：0.6780
- **耗时**：搜索 1012s，嵌套 350s

### Ridge回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：平方损失（L2 正则）
- **需学习的超参**：alpha∈<scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x000001E9DAEA9BD0>
- **搜索方法**：RandomizedSearchCV，8 组 × 5 折
- **选择指标**：neg_mean_absolute_error
- **学到的超参**：alpha=0.0195172246414495
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：3.072 4.016 4.606 5.158 5.600 6.099 6.596
- **CV QWK**：0.6206 ± 0.0078（逐折 0.6236   0.6158   0.6092   0.6219   0.6325）
- **CV MAE**：1.4607；**Spearman**：0.6738
- **耗时**：搜索 49s，嵌套 55s

### 逻辑回归

- **验证集**：训练集 50,473 行内 StratifiedKFold(5, shuffle, seed=42)；每折训练 40,378 / 验证 ≈10,095
- **损失函数**：multinomial 交叉熵（对数损失）
- **需学习的超参**：C∈<scipy.stats._distn_infrastructure.rv_continuous_frozen object at 0x0000021DF6C82270>
- **搜索方法**：RandomizedSearchCV，8 组 × 5 折
- **选择指标**：neg_expected_MAE（概率期望后算 MAE）
- **学到的超参**：C=12.275826710862336
- **验证集外学的参数**：7 个切点：在该折训练部分的内层 3 折 OOF 分数上学，不碰外层验证折；全量重训时的切点在全训练集 OOF 上学
- **切点**：2.665 3.471 4.245 4.852 5.432 6.077 6.725
- **CV QWK**：0.6205 ± 0.0083（逐折 0.6232   0.6151   0.6106   0.6190   0.6348）
- **CV MAE**：1.4054；**Spearman**：0.6834
- **耗时**：搜索 876s，嵌套 363s
