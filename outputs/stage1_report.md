# Prudential 人寿保险风险评估 · Stage-1 / Stage-2

> 训练集 50,473 行（85%）+ 留出测试集 8,908 行（15%，只在锁定后评一次）；
> Kaggle 测试集 = `data/test.csv` 19,765 行（无标签，只出 submission，成绩由 Kaggle 给出）。
> 10 个传统模型 + 2 个深度模型 +
7 种集成 + 3 个榜单范式复现变体。
> 数字全部来自 `outputs/*.csv`，由 `src/build_report_stage1.py` 生成。

## 0. 一句话结论

CV 冠军 **有序二分类堆叠(7×XGB)**（榜单范式复现）：5 折 CV QWK **0.6620**
± 0.0056，领先第二名 +0.0016。
测试集对每个模型各评一次（`outputs/stage1_test.csv` 每行一个模型），但冠军由 CV 排名决定，测试列只作泛化读数，不回流到任何挑选。
注册表内最好的是 XGBoost回归（CV 0.6582）。

## 1. 主结果


<table class=""><thead><tr><th>方法</th><th>来源</th><th>线</th><th>输出路线</th><th>CV QWK</th><th>折间σ</th><th>测试 QWK</th><th>CV−测试</th><th>模型自身损失</th></tr></thead><tbody><tr><td>XGBoost回归</td><td>sklearn 注册表</td><td>回归</td><td>连续分数 + 切点</td><td>0.6582</td><td>0.0061</td><td>0.6525</td><td>+0.0057</td><td>优化目标 平方损失 + L2 叶子正则</td></tr><tr><td>LightGBM回归</td><td>sklearn 注册表</td><td>回归</td><td>连续分数 + 切点</td><td>0.6575</td><td>0.0065</td><td>0.6552</td><td>+0.0023</td><td>优化目标 L2 损失（leaf-wise 生长）</td></tr><tr><td>GBDT回归</td><td>sklearn 注册表</td><td>回归</td><td>连续分数 + 切点</td><td>0.6558</td><td>0.0052</td><td>0.6540</td><td>+0.0018</td><td>优化目标 平方损失（每轮拟合残差）</td></tr><tr><td>XGBoost分类</td><td>sklearn 注册表</td><td>分类</td><td>概率期望 + 切点</td><td>0.6547</td><td>0.0065</td><td>0.6473</td><td>+0.0074</td><td>优化目标 softmax 交叉熵 + L2 叶子正则</td></tr><tr><td>GBDT分类</td><td>sklearn 注册表</td><td>分类</td><td>概率期望 + 切点</td><td>0.6542</td><td>0.0063</td><td>0.6501</td><td>+0.0040</td><td>优化目标 多分类对数损失（每轮为 8 个类各拟合一棵树）</td></tr><tr><td>LightGBM分类</td><td>sklearn 注册表</td><td>分类</td><td>概率期望 + 切点</td><td>0.6439</td><td>0.0075</td><td>0.6491</td><td>-0.0052</td><td>优化目标 多分类交叉熵（leaf-wise 生长）</td></tr><tr><td>随机森林回归</td><td>sklearn 注册表</td><td>回归</td><td>连续分数 + 切点</td><td>0.6411</td><td>0.0058</td><td>0.6443</td><td>-0.0032</td><td>优化目标 平方误差（回归树的分裂准则）</td></tr><tr><td>深度有序回归CORAL</td><td>深度学习</td><td>深度学习</td><td>连续分数 + 切点</td><td>0.6336</td><td>0.0069</td><td>0.6353</td><td>-0.0017</td><td>7 × 二分类 BCE（累积 logit，CORAL）</td></tr><tr><td>随机森林分类</td><td>sklearn 注册表</td><td>分类</td><td>概率期望 + 切点</td><td>0.6289</td><td>0.0060</td><td>0.6255</td><td>+0.0035</td><td>优化目标 Gini 不纯度（分类树的分裂准则）</td></tr><tr><td>MLP回归</td><td>深度学习</td><td>深度学习</td><td>连续分数 + 切点</td><td>0.6252</td><td>0.0040</td><td>0.6273</td><td>-0.0021</td><td>MSE（回归头）</td></tr><tr><td>Ridge回归</td><td>sklearn 注册表</td><td>回归</td><td>连续分数 + 切点</td><td>0.6206</td><td>0.0078</td><td>0.6176</td><td>+0.0030</td><td>优化目标 平方损失（L2 正则）</td></tr><tr><td>逻辑回归</td><td>sklearn 注册表</td><td>分类</td><td>概率期望 + 切点</td><td>0.6205</td><td>0.0083</td><td>0.6168</td><td>+0.0038</td><td>优化目标 multinomial 交叉熵（对数损失）</td></tr></tbody></table>


## 2. 集成


<table class=""><thead><tr><th>集成</th><th>基模型</th><th>CV QWK</th><th>Δ vs 最强单</th><th>CI 下界</th><th>CI 上界</th><th>判定</th></tr></thead><tbody><tr><td>分数融合·全回归基模型·5个</td><td>Ridge回归 + 随机森林回归 + GBDT回归 + XGBoost回归 + LightGBM回归</td><td>0.6603</td><td>+0.0023</td><td>+0.0007</td><td>+0.0039</td><td>显著优于</td></tr><tr><td>分数融合·XGB+LGB·2个</td><td>XGBoost回归 + LightGBM回归</td><td>0.6603</td><td>+0.0030</td><td>+0.0017</td><td>+0.0043</td><td>显著优于</td></tr><tr><td>软投票·全分类器</td><td>逻辑回归 + 随机森林分类 + GBDT分类 + XGBoost分类 + LightGBM分类</td><td>0.6591</td><td>+0.0008</td><td>-0.0014</td><td>+0.0028</td><td>无显著差异</td></tr><tr><td>软投票·GBDT同族</td><td>随机森林分类 + GBDT分类 + XGBoost分类 + LightGBM分类</td><td>0.6578</td><td>-0.0003</td><td>-0.0023</td><td>+0.0018</td><td>无显著差异</td></tr><tr><td>软投票·3族(LR+RF+LGB)</td><td>逻辑回归 + 随机森林分类 + LightGBM分类</td><td>0.6548</td><td>-0.0019</td><td>-0.0042</td><td>+0.0004</td><td>无显著差异</td></tr><tr><td>Stacking·5分类器</td><td>逻辑回归 + 随机森林分类 + GBDT分类 + XGBoost分类 + LightGBM分类</td><td>0.6544</td><td>-0.0031</td><td>-0.0053</td><td>-0.0008</td><td>显著劣于</td></tr><tr><td>Stacking·树模型</td><td>随机森林分类 + GBDT分类 + XGBoost分类 + LightGBM分类</td><td>0.6542</td><td>-0.0037</td><td>-0.0059</td><td>-0.0014</td><td>显著劣于</td></tr></tbody></table>


## 3. 榜单范式复现


<table class=""><thead><tr><th>变体</th><th>CV QWK</th><th>折间σ</th></tr></thead><tbody><tr><td>有序二分类堆叠(7×XGB)</td><td>0.6620</td><td>0.0056</td></tr><tr><td>XGB泊松回归+切点</td><td>0.6604</td><td>0.0066</td></tr><tr><td>XGB回归+offset</td><td>0.6550</td><td>0.0064</td></tr></tbody></table>


## 4. 深度学习


调参与 Stage-1 同口径：同一个 `cv_splitter()`（StratifiedKFold 5, shuffle, seed=42）在 50,473 行训练集上随机采样 12 组配置，打分 = 折内 OOF 连续分数的 neg_MAE；搜索空间与逐组结果见 `outputs/stage2_tuning/*.csv`。

同口径调参后最好的是 深度有序回归CORAL（CV 0.6336），已超过随机森林分类与两个线性基线，与最强传统模型（0.6582）仍差 0.0247。


<table class=""><thead><tr><th>模型</th><th>CV QWK</th><th>折间σ</th><th>测试 QWK</th></tr></thead><tbody><tr><td>MLP回归</td><td>0.6252</td><td>0.0040</td><td>0.6273</td></tr><tr><td>深度有序回归CORAL</td><td>0.6336</td><td>0.0069</td><td>0.6353</td></tr></tbody></table>


**不平衡处理消融（S2-1c）**：按类别频率倒数给训练样本加权，其余全部不变（同网络、同种子、同折、同切点流程）。判定用配对差值的 se。

<table class="small"><thead><tr><th>模型</th><th>不加权 CV</th><th>加权 CV</th><th>Δ（加权−不加权）</th><th>配对 se</th><th>判定</th></tr></thead><tbody><tr><td>MLP回归</td><td>0.6252</td><td>0.6066</td><td>-0.0186</td><td>0.0019</td><td>显著劣于</td></tr><tr><td>深度有序回归CORAL</td><td>0.6336</td><td>0.6166</td><td>-0.0170</td><td>0.0014</td><td>显著劣于</td></tr></tbody></table>

结论：按类别频率倒数加权后两个网络都显著变差（配对差值均超 2 倍 se，5 折全部同号），最大降幅 -0.0186。注意判定用的是配对差值的 se，不是折间 σ —— 同模型同折的两种设置必须配对比。


加权的机制：QWK 的分档靠 7 个切点，切点在 OOF 分数上按分位学得；加权抬高少数类分数、压低中间档，分数分布变形导致切点漂移，而评价仍按原始类别频率算 QWK —— **损失加权与后处理切点不匹配**，继续调损失权重救不回来。


明细：`outputs/stage1_protocol.md`、`outputs/stage1_ensemble_check.md`、`outputs/kaggle_submission_check.md`。
