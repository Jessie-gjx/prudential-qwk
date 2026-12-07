# 超参可追溯性核对

数据源：`outputs/results.csv`（11 行）与 `outputs/tuning_*.csv`（9 个）。

| 模型 | results.csv 的 params | 与 tuning rank1 比对 |
|---|---|---|
| 逻辑回归 | `C=1.4071095169` | ✓ 一致 |
| K近邻分类 | `n_neighbors=29.0, p=1.0, weights=distance` | ✓ 一致 |
| 单棵决策树 | `min_samples_leaf=30.0, max_depth=6.0` | ✓ 一致 |
| 随机森林分类 | `min_samples_leaf=1.0, max_features=0.25, max_depth=28.0` | ✓ 一致 |
| LightGBM分类 | `num_leaves=63.0, n_estimators=400.0, min_child_samples=20.0, learning_rate=0.03, colsample_bytree=0.7` | ✓ 一致 |
| Ridge回归 | `alpha=9.8467388736` | ✓ 一致 |
| 随机森林回归 | `min_samples_leaf=1.0, max_features=0.25, max_depth=28.0` | ✓ 一致 |
| LightGBM回归 | `num_leaves=63.0, n_estimators=400.0, min_child_samples=20.0, learning_rate=0.03, colsample_bytree=0.9` | ✓ 一致 |
| 朴素贝叶斯 | 默认（var_smoothing=1e-9，无实质超参） | — 未调参，无搜索 |
| SVM(RBF核) | `alpha=0.0001256104, epsilon=0.0, ny_gamma=0.0019117376, ny_n_components=400.0` | ✓ 一致 |
| 核岭回归 | `{'m__alpha': np.float64(1.4445251022763053), 'ny__gamma': np.float64(0.0019117376123375925), 'ny__n_components': 400}` | **无 tuning 文件**，仅 results.csv 可追溯 |

**结论**：走随机搜索的模型中，9 个一致、0 个不一致（另有 2 个无搜索记录）。

- 无 tuning 文件的：核岭回归。原因是 `addendum_models.py` 的 `eval_tuned_reg()` 只把最终参数写进 results.csv，没落盘 `cv_results_`。
- 朴素贝叶斯无超参可调，`GaussianNB()` 全默认（`var_smoothing=1e-9`），如实标注。

搜索空间本身不是从产物反推的，是 `src/train.py:58-93` 与 `src/addendum_models.py:113-136` 里写死的 `space` 字典与 `n_iter`。

## 需要标注为「推断」而非「文件记录」的项

| 说法 | 依据 |
|---|---|
| LightGBM 其余为默认（`subsample=1.0`、`reg_alpha=reg_lambda=0`） | 搜索空间未含这些项，落地即库默认，非实测 |
| SGDRegressor 的 `learning_rate` 默认 invscaling | sklearn 库默认，脚本未覆写 |
| 随机森林 `n_estimators=300` 固定 | `train.py:67-71` 构造器写死，未进搜索空间 |
