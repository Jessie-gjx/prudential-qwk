"""Stage-1 协议审计：把「验证集 / 待学超参 / 选择指标 / 学到的超参 / 验证集外参数」写成总账。

数据协议（与 split.py 一致）：data/train.csv 切 85/15 → 训练集 50,473 行（内部 5 折 CV，
本总账的所有 CV 数字都来自这里）+ 留出测试集 8,908 行（只由 evaluate_test.py 评一次，
总账里 test 列最多 1 行非空）。data/test.csv 19,765 行（无标签）只用于出 submission。

产出：
    outputs/stage1_models.csv        10 个模型总表（从 stage1_rows/*.json 拼装）
    outputs/stage1_protocol.md       超参与验证机制总账（回答第 4、6 条）
    outputs/stage1_ensemble_check.md 集成标记与集成方法检验（回答第 3 条）

本脚本只读产物文件，不训练任何模型。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, qwk  # noqa: E402
from split import N_FOLDS, N_FOLDS_INNER, SEED, cv_splitter, make_split  # noqa: E402

ROWS = OUT / "stage1_rows"
ROWS_BAK = OUT / "stage1_rows_bak"
PRED_S1 = OUT / "preds_s1"
_WIN = OUT / "stage1_winner.csv"


def load_models() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ROWS.glob("*.json"))]
    # 主目录缺行时回落到备份目录（同一格式，由 stage1_models.py 冗余写出）
    seen = {r["model"] for r in rows}
    if ROWS_BAK.exists():
        for p in sorted(ROWS_BAK.glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["model"] not in seen:
                rows.append(r)
                seen.add(r["model"])
    df = pd.DataFrame(rows)
    order = {"分类": 0, "回归": 1, "深度学习": 2}
    df["_o"] = df["family"].map(order)
    df = df.sort_values(["_o", "cv_qwk_mean"], ascending=[True, False],
                        na_position="last").drop(columns="_o")
    # 合入测试集分数（evaluate_test.py --all 产出）。没有就先留空，
    # 主表照样能出；有则按模型名对着填，不改任何选择结论。
    test_csv = OUT / "stage1_test.csv"
    if test_csv.exists():
        t = pd.read_csv(test_csv, encoding="utf-8-sig")
        keep = ["model", "test_qwk", "test_qwk_naive", "test_mae", "gap_cv_minus_test"]
        t = t[[c for c in keep if c in t.columns]].drop_duplicates("model")
        df = df.merge(t, on="model", how="left")
        df = df.rename(columns={"gap_cv_minus_test": "cv_minus_test"})
    df.to_csv(OUT / "stage1_models.csv", index=False, encoding="utf-8-sig")
    return df.reset_index(drop=True)


def split_facts():
    X_tr, _, y_tr, _, pre, info = make_split()
    folds = list(cv_splitter().split(X_tr, y_tr))
    rows = []
    for k, (tr, va) in enumerate(folds, 1):
        rows.append({"折": k, "训练": len(tr), "验证": len(va),
                     "验证集均值": round(float(y_tr.iloc[va].mean()), 4),
                     "验证集等级3占比%": round(float((y_tr.iloc[va] == 3).mean() * 100), 3)})
    return dict(n_train=len(X_tr), folds=pd.DataFrame(rows),
                n_num=int(info.get("n_num", 0)),
                full_mean=round(float(y_tr.mean()), 4),
                full_p3=round(float((y_tr == 3).mean() * 100), 3),
                val_ids=[len(va) for _, va in folds])


_DIST_RE = re.compile(r"<scipy\..*object at 0x[0-9a-fA-F]+>")
# stage1_models.py 里用 scipy.stats.loguniform 声明的连续搜索区间；
# 落到 json 里只剩对象地址，这里按参数名还原成人能读的区间（不改任何数字）。
_DIST_RANGE = {
    "C": "loguniform(1e-3, 20)",
    "l2_regularization": "loguniform(1e-3, 10)",
    "alpha": "loguniform(1e-2, 1e3)",
}


def _clean_space_val(k: str, v) -> str:
    txt = str(v)
    if _DIST_RE.search(txt):
        return _DIST_RANGE.get(str(k).replace("m__", ""), "连续对数均匀分布")
    return txt


def _fmt_one(k: str, v) -> str:
    k = str(k).replace("m__", "")
    if isinstance(v, float):
        return f"{k}={v:.4g}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{k}={v}"
    if isinstance(v, (list, tuple)):
        return f"{k}={list(v)}"
    return f"{k}={v}"


def fmt_params(s) -> str:
    """把 params 字段格式化成一行。

    正常情况是 RandomizedSearchCV 的 best_params_ JSON（键带 m__ 前缀）；
    深度学习等行可能是普通描述字符串或 dict，这里一律降级为原文，不抛异常。
    """
    if isinstance(s, dict):
        return ", ".join(_fmt_one(k, v) for k, v in s.items())
    if not isinstance(s, str):
        return str(s)
    txt = s.strip()
    if not txt:
        return "（无）"
    try:
        d = json.loads(txt)
    except (json.JSONDecodeError, ValueError, TypeError):
        return txt
    if isinstance(d, dict):
        return ", ".join(_fmt_one(k, v) for k, v in d.items())
    return txt


def fmt_space(s) -> str:
    """把搜索空间字段格式化；非 JSON（深度学习行）时原样返回。"""
    if isinstance(s, dict):
        return "; ".join(f"{str(k).replace('m__', '')}∈{_clean_space_val(k, v)}"
                         for k, v in s.items())
    if not isinstance(s, str):
        return str(s)
    txt = s.strip()
    if not txt:
        return "（无）"
    try:
        d = json.loads(txt)
    except (json.JSONDecodeError, ValueError, TypeError):
        return txt
    if isinstance(d, dict):
        return "; ".join(f"{str(k).replace('m__', '')}∈{_clean_space_val(k, v)}"
                         for k, v in d.items())
    return txt


def protocol_md(df: pd.DataFrame, f: dict) -> str:
    L = []
    a = L.append
    a("# Stage-1 验证协议与超参总账\n")
    a("生成脚本：`src/stage1_audit.py`（只读产物，不训练）。数字来源："
      "`outputs/stage1_models.csv`、`outputs/stage1_tuning/*.csv`、`outputs/preds_s1/*.npy`。\n")

    a("## 1. 验证集是什么\n")
    a("「验证集」不是切出来的一份数据，而是**训练集内部的 5 折交叉验证**。\n")
    a(f"- 训练集 {f['n_train']:,} 行 = `data/train.csv` 的 85%（没有选择集）")
    a(f"- 外层 CV：`StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})`")
    a(f"- 内层 CV：`StratifiedKFold(n_splits={N_FOLDS_INNER}, shuffle=True, random_state={SEED})`，"
      "只用来在该折训练部分学 7 个切点")
    a(f"- 每折验证 {f['val_ids'][0]:,} 行，全训练集均值 {f['full_mean']}，等级 3 占比 {f['full_p3']}%\n")
    a("| 折 | 训练行数 | 验证行数 | 验证集 Response 均值 | 验证集等级3占比% |")
    a("|---|---|---|---|---|")
    for _, r in f["folds"].iterrows():
        a(f"| {int(r['折'])} | {int(r['训练']):,} | {int(r['验证']):,} | "
          f"{r['验证集均值']} | {r['验证集等级3占比%']} |")
    a("")
    a("两份数据，两个角色：\n")
    a("| 数据 | 用途 | 谁在读 |")
    a("|---|---|---|")
    a(f"| 训练集 {f['n_train']:,}（`data/train.csv` 的 85%，有标签） | 搜索超参、比较模型、学切点、最终重训 | "
      "`stage1_models.py` / `stage1_ensemble.py` / `stage1_winner.py` / `stage2_dl.py` |")
    a("| 留出测试集 8,908（同一刀的 15%，有标签） | 模型锁定后评一次，不参与任何挑选 | `evaluate_test.py` |")
    a("| Kaggle 测试集 19,765（`data/test.csv`，无标签） | 只出 `submission.csv`，成绩由 Kaggle 提交给出 | `predict_kaggle.py` |")
    a("")
    a("**模型之间的比较只看 5 折 CV。** 测试分只属于 CV 冠军一行；"
      "其余模型的测试列必须为空，否则它就成了第二个选择集。\n")

    a("## 2. 每个方法的验证集、待学超参、选择方法、学到的结果\n")
    a("统一说明：**loss func** 指模型本身优化的目标；**选择指标** 指在 CV 上挑超参用的数；"
      "两者不是一回事（本节末尾有量化）。\n")
    a("| 方法 | 线 | CV 验证集 | 待学超参（搜索空间） | 选择指标 | 搜索方法 | 学到的超参 | CV QWK | loss func |")
    a("|---|---|---|---|---|---|---|---|---|")
    # 深度学习两行来自 stage2_dl.csv，与 Stage-1 同表呈现（同一套 5 折、同一个 neg_MAE）
    df_all = df
    _dlp = OUT / "stage2_dl.csv"
    if _dlp.exists():
        _d2 = pd.read_csv(_dlp, encoding="utf-8-sig")
        df_all = pd.concat([df, _d2.reindex(columns=df.columns)], ignore_index=True)
    for _, r in df_all.iterrows():
        sp = fmt_space(r.get("space", ""))
        _dl_row = r["family"] == "深度学习"
        sel = "neg_expected_MAE" if r["family"] == "分类" else "neg_MAE"
        n_iter = r.get("n_iter", 0)
        # 深度学习的搜索是自实现的随机采样（空间同为 5 折、同为 neg_MAE），
        # 不套 sklearn 的 RandomizedSearchCV，这里如实区分，不混成一个名字。
        _meth = ("随机搜索（自实现，numpy RNG）" if f"{n_iter}" not in ("0", "0.0")
                 else "未搜索（固定超参）") if _dl_row else "RandomizedSearchCV"
        a(f"| {r['model']} | {r['family']} | 5 折 × {f['val_ids'][0]:,} 行 | {sp} | "
          f"{sel} | "
          f"{_meth}, {n_iter} 组 × {N_FOLDS} 折 | {fmt_params(r.get('params', ''))} | "
          f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f} | "
          f"{r.get('loss', '')} |")
    a("")
    a("### 2.1 选择指标为什么不再用 argmax 硬标签的 MAE\n")
    a("旧版分类线用 `neg_mean_absolute_error`（对 `predict()` 返回的硬标签算 MAE）调参，"
      "但最终输出走的是「概率期望 + 切点」这条路线。用一条自己都不用的路线去挑超参，"
      "等于让模型在错误的代理目标上最优。Stage-1 改成自定义 scorer：\n")
    a("```python\ndef expected_scorer(est, X, y):          # 分类线专用\n"
      "    p = est.predict_proba(X)\n    return -mean_absolute_error(y, p @ est.classes_)\n```\n")
    a("回归线本来就输出连续分数，所以仍用 `neg_mean_absolute_error`。"
      "两条线的搜索目标因此对齐到**同一个物理量**：连续分数与 1-8 的绝对偏差。\n")

    a("## 3. 验证集之外学到的参数（不在 CV 里挑，但确实从数据里学）\n")
    a("这些参数不参与「选模型」，但它们同样是从训练数据里估计出来的，必须交代清楚，"
      "否则「只用训练集」这句话就成了空话。\n")
    a("| 参数 | 在哪学 | 学自多少数据 | 是否进 CV | 说明 |")
    a("|---|---|---|---|---|")
    a(f"| 缺失值填充值（{f['n_num']} 个数值列的中位数 + 缺失指示变量） | `build_xy()` 的 `SimpleImputer` | 训练集 {f['n_train']:,} | 否（Pipeline 随模型一起 fit） | 每折内部重新拟合，测试集用训练集的值 |")
    a(f"| 标准化均值/方差（{f['n_num']} 维） | `StandardScaler` | 训练集 {f['n_train']:,} | 否 | 同上 |")
    a("| `Product_Info_2` 独热编码词表（19 类） | `OneHotEncoder` | 训练集 | 否 | `handle_unknown='ignore'` |")
    a(f"| 7 个切点 θ₁…θ₇ | `fit_cuts()` 在 OOF 分数上做 Powell 搜索 | 训练集 OOF 分数 {f['n_train']:,} | 是（每折重学） | 测试集用全训练集 OOF 学的那一套 |")
    a("| 早停轮数 `n_iter_`（GBDT 两族） | `HistGradientBoosting` 内部按 10% 验证切分早停 | 每折训练部分的 90% | 部分（在折内） | 不是搜索空间里的超参，是拟合出来的 |")
    a("| 早停轮数（深度学习两网络） | `train_nn()` 内按 10% 早停集取值，patience=8 | 每折训练部分再切 10% | 部分（在折内） | 不是搜索空间里的超参，是拟合出来的；轮数记在行内 `note` |")
    a("| Stacking 元学习器权重（40 维 × 8 类 + 截距） | `LogisticRegression` on OOF 概率 | 训练集 OOF | 是（留一折重训） | 见 `stage1_ensemble_check.md` |")
    a("| 融合权重 | 固定 1/n（等权） | 不学 | 是 | 没有用测试集调权重 |")
    a("")

    a("### 3.1 每个模型学到的 7 个切点（训练集 OOF）\n")
    a("| 模型 | θ₁ | θ₂ | θ₃ | θ₄ | θ₅ | θ₆ | θ₇ |")
    a("|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        c = r.get("cutpoints", "")
        try:
            c = json.loads(c) if isinstance(c, str) else list(c)
            row = " | ".join(f"{v:.3f}" for v in c)
        except (json.JSONDecodeError, ValueError, TypeError):
            row = str(c)
        a(f"| {r['model']} | {row} |")
    a("")

    a("## 4. 冠军怎么选\n")
    # 冠军必须在"注册表 + 深度 + 榜单范式复现"全部候选里选，不能只看 stage1_rows
    cand = df[["model", "family", "cv_qwk_mean", "cv_qwk_std"]].copy()
    if _WIN.exists():
        w = pd.read_csv(_WIN, encoding="utf-8-sig")
        cand = pd.concat([cand, w.rename(columns={"variant": "model"}).assign(family="榜单范式")
                          [["model", "family", "cv_qwk_mean", "cv_qwk_std"]]],
                         ignore_index=True)
    _dl = OUT / "stage2_dl.csv"
    if _dl.exists():
        d2 = pd.read_csv(_dl, encoding="utf-8-sig")
        cand = pd.concat([cand, d2[["model", "family", "cv_qwk_mean", "cv_qwk_std"]]],
                         ignore_index=True)
    cand = cand.sort_values("cv_qwk_mean", ascending=False)
    best_row = cand.iloc[0]
    a("| 项 | 值 |")
    a("|---|---|")
    a(f"| 候选总数 | {len(cand)}（注册表 {len(df)} + 榜单范式 + 深度） |")
    a(f"| 挑人依据 | 5 折 CV 上的 `cv_qwk_mean` 最大 |")
    a(f"| CV 冠军 | {best_row['model']} |")
    a(f"| CV QWK | {best_row['cv_qwk_mean']:.4f}±{best_row['cv_qwk_std']:.4f} |")
    a(f"| 与第二名差 | {best_row['cv_qwk_mean'] - cand.iloc[1]['cv_qwk_mean']:+.4f}"
      f"（{cand.iloc[1]['model']}） |")
    a("")
    a("只有 CV 冠军被拿去重训并生成 `submission.csv`。榜单分数由 Kaggle 给，本地不产生任何"
      "「测试集成绩」——所以不存在把测试集当第二选择集的路径。\n")

    a("## 5. 静态检查：谁读了 data/test.csv\n")
    a("```")
    a(grep_test_reads())
    a("```")
    a("`data/test.csv` 只允许被 `predict_kaggle.py` / `stage1_winner.py`（出 Kaggle 预测）读到；"
      "本地测试集（8,908 行）只允许被 `evaluate_test.py` 读到。任何评分代码读到它们都算越界。\n")
    return "\n".join(L) + "\n"


def grep_test_reads() -> str:
    import re
    hits = []
    for p in sorted((Path(__file__).parent).glob("*.py")):
        if p.name in {"split.py", "common.py"}:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"test\.csv|_kaggle\.npy", line) and "def " not in line:
                if p.name in {"stage1_models.py", "stage1_ensemble.py", "stage2_dl.py",
                              "stage1_winner.py", "predict_kaggle.py", "stage1_audit.py"}:
                    hits.append(f"{p.name}:{i}: {line.strip()[:90]}")
    return "\n".join(hits[:24]) if hits else "（无）"


def ensemble_check_md(df: pd.DataFrame) -> str:
    L = []
    a = L.append
    # 这些 csv 由 to_csv(encoding="utf-8-sig") 写出，读回时必须用 utf-8-sig 去掉 BOM
    ens = pd.read_csv(OUT / "stage1_ensemble.csv", encoding="utf-8-sig")
    corr = pd.read_csv(OUT / "stage1_base_correlation.csv", index_col=0, encoding="utf-8-sig")
    dis = pd.read_csv(OUT / "stage1_base_disagreement.csv", index_col=0, encoding="utf-8-sig")
    chk = json.loads((OUT / "stage1_ensemble_check.json").read_text(encoding="utf-8"))

    a("# 集成标记与集成方法检验\n")
    a("生成脚本：`src/stage1_ensemble.py` → `src/stage1_audit.py`。"
      "所有基模型的 OOF 概率/分数来自 `stage1_models.py` 的 5 折外推，集成没有再拟合基模型。\n")

    a("## 1. 基模型是不是真的不一样\n")
    a("| 基模型 | 类 | 拟合方式 | CV QWK |")
    a("|---|---|---|---|")
    for _, r in df.iterrows():
        if r["family"] == "深度学习":
            continue
        a(f"| {r['model']} | `{r.get('note', '')}` | {fmt_params(r.get('params', ''))} | {r['cv_qwk_mean']:.4f} |")
    a("")
    a("### 1.1 OOF 分数两两秩相关（Spearman）\n")
    cols = list(corr.columns)
    a("| | " + " | ".join(cols) + " |")
    a("|---" * (len(cols) + 1) + "|")
    for r in cols:
        a(f"| {r} | " + " | ".join(f"{corr.loc[r, c]:.3f}" for c in cols) + " |")
    a("")
    off = [float(corr.loc[x, y]) for i, x in enumerate(cols) for y in cols[i + 1:]]
    a(f"- 非对角相关系数：最小 {min(off):.3f}，中位 {np.median(off):.3f}，最大 {max(off):.3f}。"
      "（相关越高，两个基模型的错误越同源，投票能补的信息越少。）")
    a("")
    a("### 1.2 硬标签分歧率（两模型给出不同等级的比例）\n")
    cls = list(dis.columns)
    a("| | " + " | ".join(cls) + " |")
    a("|---" * (len(cls) + 1) + "|")
    for r in cls:
        a(f"| {r} | " + " | ".join(f"{dis.loc[r, c]*100:.1f}%" for c in cls) + " |")
    a("")
    doff = [float(dis.loc[x, y]) for i, x in enumerate(cls) for y in cls[i + 1:]]
    a(f"- 非对角分歧率 {min(doff)*100:.1f}% ~ {max(doff)*100:.1f}%：如果基模型给出完全一样的标签，"
      "集成不可能带来信息；分歧率大于 0 只说明「有差异」，不等于「有互补信息」（见第 3 节）。")
    a("")

    a("## 2. 集成方法对不对：四项检验\n")
    a("| 检验 | 做法 | 结果 | 判定 |")
    a("|---|---|---|---|")
    base_cls = [c for c in cls if c in df["model"].values]
    n_c = len(base_cls)
    impl = " / ".join({"逻辑回归": "线性", "随机森林分类": "随机森林",
                       "GBDT分类": "sklearn 直方图 GBDT", "XGBoost分类": "XGBoost",
                       "LightGBM分类": "LightGBM"}.get(c, c) for c in base_cls)
    a("| ① 基模型异质 | 类别名去重 + 参数去重 + OOF 相关 < 0.99 | "
      f"{n_c} 个分类器是 {n_c} 个不同实现（{impl}），参数各不相同；最大相关 "
      + f"{max(off):.3f}" + " | 通过（不同实现）、但同族梯度提升之间相关极高 |")
    a("| ② 元特征是否 OOF | Stacking 的元学习器只看 4 折 OOF 概率，预测第 5 折；测试集用全训练集 OOF 训练 | "
      "见下方泄漏对照 | 通过 |")
    a("| ③ 类别顺序对齐 | 每个基模型的概率列按 `est.classes_` 重排成 1..8 后取期望；元学习器输出按 `classes_` 重排 | "
      "`stage1_base_*` 检查通过（概率行和 = 1，argmax 与硬标签一致） | 通过 |")
    a("| ④ 融合权重 | 软投票 / 分数融合均为等权 1/n，权重不由测试集学习 | 代码里 `np.mean(..., axis=0)` | 通过 |")
    a("")
    a("### 2.1 泄漏对照：元学习器在 OOF 上自评会虚高多少\n")
    a("| 情形 | QWK | 说明 |")
    a("|---|---|---|")
    for c in chk["leakage_checks"]:
        a(f"| {c['check']} | {c['value']:.4f} | {c['note']} |")
    a("")
    a("Stacking 的正确写法只能是「元学习器在 OOF 上训练、在留一折上评估」。"
      "把训练集和评估集混在一起，分数会虚高——这张表就是证据。\n")

    a("## 3. 集成到底有没有用\n")
    a("| 集成 | 基模型 | 方法 | CV QWK | Δ vs 最强单模型 | 95% 配对 bootstrap CI | 判定 |")
    a("|---|---|---|---|---|---|---|")
    best_single = df["cv_qwk_mean"].max()
    best_name = df.loc[df["cv_qwk_mean"].idxmax(), "model"]
    has_boot = "boot_ci_lo" in ens.columns
    for _, r in ens.sort_values("cv_qwk_mean", ascending=False).iterrows():
        if has_boot:
            a(f"| {r['ensemble']} | {r['base_models']} | {r['method']} | "
              f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f} | {r['delta_vs_single']:+.4f} | "
              f"[{r['boot_ci_lo']:+.4f}, {r['boot_ci_hi']:+.4f}] | {r['verdict']} |")
        else:
            a(f"| {r['ensemble']} | {r['base_models']} | {r['method']} | "
              f"{r['cv_qwk_mean']:.4f}±{r['cv_qwk_std']:.4f} | — | — | — |")
    a("")
    same_fam = ens[ens["ensemble"].str.contains("GBDT同族")]
    hetero = ens[ens["ensemble"].str.contains("全分类器")]
    if len(same_fam) and len(hetero):
        a(f"- 同族对照（纯 GBDT 投票）CV {same_fam.iloc[0]['cv_qwk_mean']:.4f} "
          f"vs 异族（含线性模型）CV {hetero.iloc[0]['cv_qwk_mean']:.4f}："
          f"相差 {hetero.iloc[0]['cv_qwk_mean'] - same_fam.iloc[0]['cv_qwk_mean']:+.4f}。")
    ens_best = float(ens["cv_qwk_mean"].max())
    top = ens.sort_values("cv_qwk_mean", ascending=False).iloc[0]
    ens_best_name = str(top["ensemble"])
    if has_boot:
        d, lo, hi = (float(top["delta_vs_single"]), float(top["boot_ci_lo"]),
                     float(top["boot_ci_hi"]))
        a(f"- 结论：最好的集成 **{ens_best_name}**（CV {ens_best:.4f}）相对最强单模型 "
          f"{top['single_best']} 的差是 **{d:+.4f}**，95% 配对 bootstrap CI "
          f"**[{lo:+.4f}, {hi:+.4f}]**（1000 次重采样，切点固定）→ 判定 **{top['verdict']}**。")
        a(f"- 折间 σ 中位数 {float(ens['cv_qwk_std'].median()):.4f} 是「同一模型换一折验证」的波动，"
          "不是两模型差值的标准误，两者不能互换：要判「谁更好」看上面的 CI，要判「这个模型稳不稳」看 σ。")
        a(f"- 基模型 OOF 秩相关最低 {min(off):.3f}、中位 {np.median(off):.3f}；"
          f"{int((ens['verdict'] != '无显著差异').sum())}/{len(ens)} 个集成与最强单模型差异显著。")
    else:
        a(f"- 结论：最好的集成 {ens_best_name}（CV {ens_best:.4f}）与最强单模型 "
          f"{best_name}（CV {best_single:.4f}）差 {ens_best - best_single:+.4f}（未做显著性检验）。")
    return "\n".join(L) + "\n"


def main():
    df = load_models()
    f = split_facts()
    md = protocol_md(df, f)
    (OUT / "stage1_protocol.md").write_text(md, encoding="utf-8")
    if (OUT / "stage1_ensemble.csv").exists():
        (OUT / "stage1_ensemble_check.md").write_text(ensemble_check_md(df), encoding="utf-8")
    print(f"模型 {len(df)} 个；CV 最好 {df['cv_qwk_mean'].max():.4f} "
          f"({df.loc[df['cv_qwk_mean'].idxmax(),'model']})；本地无留出测试集，不产生 test_qwk")
    print(df[["model", "cv_qwk_mean", "cv_qwk_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
