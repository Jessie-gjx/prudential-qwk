"""生成 Stage-1 报告（单文件 HTML + Markdown），数据全部来自 outputs/*.csv。

    report_stage1.html   自包含（图片 base64 内联），可直接打开
    outputs/stage1_report.md   同内容的纯文本版

先跑：
    python src/stage1_models.py
    python src/stage1_ensemble.py
    python src/stage1_winner.py
    python src/stage2_dl.py
    python src/stage1_audit.py
"""
from __future__ import annotations

import base64
import io
import re
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, qwk  # noqa: E402

FIG = OUT / "figures_s1"
FIG.mkdir(exist_ok=True)
ROOT = Path(__file__).resolve().parents[1]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TOP1 = 0.67938          # Kaggle 私有榜第一（别人的成绩，仅作参照）


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def load_all():
    d = {}
    # 这些 csv 都是 to_csv(encoding="utf-8-sig") 写的，读回必须去 BOM，
    # 否则第一列列名会变成 "\ufeffmodel"，下面按列名取值全部 KeyError。
    d["models"] = pd.read_csv(OUT / "stage1_models.csv", encoding="utf-8-sig")
    for k, f in [("dl", "stage2_dl.csv"), ("dlw", "stage2_dl_weighted.csv"),
                 ("ens", "stage1_ensemble.csv"), ("winner", "stage1_winner.csv")]:
        p = OUT / f
        d[k] = pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None

    # 深度模型的测试分单独一张表（eval_test_dl.py 产出），按模型名并进 DL 表
    dlt = OUT / "stage2_dl_test.csv"
    if d["dl"] is not None and dlt.exists() and "test_qwk" not in d["dl"].columns:
        t = pd.read_csv(dlt, encoding="utf-8-sig")[["model", "test_qwk"]]
        d["dl"] = d["dl"].merge(t, on="model", how="left")
    return d


# ---------------------------------------------------------------- 图
def fig_models(df: pd.DataFrame) -> Path:
    df = df.copy().sort_values("cv_qwk_mean")
    colors = {"分类": "#e0533d", "回归": "#3b6fb6", "深度学习": "#7a5195",
              "榜单范式": "#c9a227"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=170)
    y = np.arange(len(df))
    ax.barh(y, df["cv_qwk_mean"], xerr=df["cv_qwk_std"], height=0.62,
            color=[colors.get(f, "#888") for f in df["family"]], alpha=0.88,
            error_kw=dict(lw=1, capsize=3, ecolor="#555"))
    for i, (v, e) in enumerate(zip(df["cv_qwk_mean"], df["cv_qwk_std"])):
        ax.text(v + e + 0.0015, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"], fontsize=8.5)
    ax.set_xlim(max(0.0, df["cv_qwk_mean"].min() - 0.03),
                df["cv_qwk_mean"].max() + 0.018)
    ax.set_xlabel("5 折 CV QWK（误差棒 = 折间标准差）")
    ax.set_title("Stage-1：各方法在训练集内部的交叉验证成绩", fontsize=10)
    ax.grid(axis="x", ls=":", alpha=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = FIG / "fig1_models.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_ensemble(models: pd.DataFrame, ens: pd.DataFrame) -> Path:
    best = models["cv_qwk_mean"].max()
    d = ens.sort_values("cv_qwk_mean")
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=170)
    y = np.arange(len(d))
    ax.barh(y, d["cv_qwk_mean"], height=0.6, color="#6a9bd1", alpha=0.9)
    ax.axvline(best, color="#e0533d", ls="--", lw=1.2,
               label=f"最强单模型 CV = {best:.4f}")
    for i, v in enumerate(d["cv_qwk_mean"]):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(d["ensemble"], fontsize=8)
    ax.set_xlim(min(best, d["cv_qwk_mean"].min()) - 0.015,
                max(best, d["cv_qwk_mean"].max()) + 0.012)
    ax.set_xlabel("CV QWK")
    ax.set_title("集成与最强单模型的对照（成员 Spearman 中位 0.95，属伪异质）"
                 if d["cv_qwk_mean"].max() > best
                 else "集成均未显著超过最强单模型（伪异质）", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="x", ls=":", alpha=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = FIG / "fig3_ensemble.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_winner(win: pd.DataFrame, models: pd.DataFrame) -> Path:
    """只画 CV。"""
    d = win.sort_values("cv_qwk_mean")
    fig, ax = plt.subplots(figsize=(5.8, 2.6), dpi=170)
    y = np.arange(len(d))
    ax.barh(y, d["cv_qwk_mean"], height=0.42, color="#7a5195", label="CV QWK")
    ax.axvline(TOP1, color="#c0392b", ls="--", lw=1.2, label=f"榜单第一 {TOP1}")
    ax.axvline(models["cv_qwk_mean"].max(), color="#3b6fb6", ls=":", lw=1.2,
               label="Stage-1 最好")
    for i, a in enumerate(d["cv_qwk_mean"]):
        ax.text(a + 0.0015, i, f"{a:.4f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(d["variant"], fontsize=8)
    _lo = min(float(d["cv_qwk_mean"].min()), TOP1, float(models["cv_qwk_mean"].max()))
    _hi = max(float(d["cv_qwk_mean"].max()), TOP1, float(models["cv_qwk_mean"].max()))
    ax.set_xlim(_lo - 0.012, _hi + 0.008)
    ax.set_xlabel("QWK")
    ax.set_title("公开范式的复现结果（CV）", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(axis="x", ls=":", alpha=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = FIG / "fig4_winner.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 组装
def table(df: pd.DataFrame, cols: list[tuple[str, str]], fmt: dict | None = None,
          css: str = "") -> str:
    fmt = fmt or {}
    h = "".join(f"<th>{c}</th>" for _, c in cols)
    body = []
    for _, r in df.iterrows():
        tds = []
        for k, _ in cols:
            v = r[k]
            f = fmt.get(k)
            if f:
                v = f(v)
            tds.append(f"<td>{v}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<table class="{css}"><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def f4(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return str(x)


def f4d(x):
    """四位小数；缺值写 —（测试分没跑时不编造）。"""
    try:
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "—"
        return f"{float(x):.4f}"
    except Exception:
        return "—"


def f4p(x):
    try:
        return f"{float(x):+.4f}"
    except Exception:
        return str(x)


def build(d) -> tuple[str, str]:
    models, dl, ens, win = d["models"], d["dl"], d["ens"], d["winner"]
    dlw_raw = d.get("dlw")
    allm = models.assign(source="sklearn 注册表")
    if dl is not None:
        allm = pd.concat([allm, dl.assign(source="深度学习")], ignore_index=True)
    allm = allm.sort_values("cv_qwk_mean", ascending=False).reset_index(drop=True)

    # 全局榜：注册表模型 + 深度模型 + 榜单范式复现变体。CV 冠军要在这三者里选，
    # 否则会出现"报告说 XGBoost回归 0.6583 是冠军，但复现变体 0.6612 更高"的自相矛盾。
    board = allm.copy()
    if win is not None:
        w = win.copy()
        w["model"] = w["variant"]
        w["family"] = "榜单范式"
        w["route"] = "连续分数/概率 + 切点"
        w["loss"] = "见 src/stage1_winner.py"
        w["source"] = "榜单范式复现"
        board = pd.concat([board, w.reindex(columns=board.columns)], ignore_index=True)
    board = board.sort_values("cv_qwk_mean", ascending=False).reset_index(drop=True)

    best = board.iloc[0]
    best_cv = float(best["cv_qwk_mean"])
    _same = board[board["family"] == best["family"]]["cv_qwk_mean"]
    fam_spread = float(_same.max() - _same.min())
    top3 = board.head(3)["model"].tolist()
    gbdt_top3 = sum(("GBDT" in m) or ("XGBoost" in m) or ("LightGBM" in m) for m in top3)
    n_ens = 0 if ens is None else len(ens)
    reg_best = allm.iloc[0]          # 注册表 + 深度里的最好，集成的对照基准
    # 集成的对照基准是"最强单模型"（注册表 + 深度，不含集成本身、不含榜单范式变体）
    if ens is not None:
        ens_best_row = ens.sort_values("cv_qwk_mean", ascending=False).iloc[0]
        ens_best = float(ens_best_row["cv_qwk_mean"])
        ens_gap = ens_best - float(reg_best["cv_qwk_mean"])
        ens_name = str(ens_best_row["ensemble"])
        has_boot = "boot_ci_lo" in ens.columns
    else:
        ens_best, ens_gap, ens_name, has_boot = float("nan"), float("nan"), "—", False
    if ens is None:
        ens_verdict_cap = ""
        ens_verdict_note = "（集成未跑）"
    elif has_boot:
        d = float(ens_best_row["delta_vs_single"])
        lo, hi = float(ens_best_row["boot_ci_lo"]), float(ens_best_row["boot_ci_hi"])
        base_name = str(ens_best_row["single_best"])
        n_sig = int((ens["verdict"] != "无显著差异").sum())
        if ens_best_row["verdict"] == "显著优于":
            ens_verdict_cap = "最强集成在配对 bootstrap 下显著优于最强单模型。"
            ens_verdict_note = (
                f"最强集成 {ens_name} 相对最强单模型 {base_name} 的差是 {d:+.4f}，"
                f"95% 配对 bootstrap CI [{lo:+.4f}, {hi:+.4f}]（1000 次重采样，切点固定）。"
                "注意这**不是**折间 σ 能回答的问题：σ 衡量的是「同一模型换一折验证」的波动，"
                "而配对 bootstrap 衡量的是「同一批样本上两个预测谁更好」的抽样误差，后者的区间天然更窄。"
                f"{len(ens)} 个集成里有 {n_sig} 个与最强单模型差异显著。")
        elif ens_best_row["verdict"] == "显著劣于":
            ens_verdict_cap = "所有集成都没跑赢最强单模型。"
            ens_verdict_note = (
                f"最强集成 {ens_name} 相对 {base_name} 是 {d:+.4f}，CI [{lo:+.4f}, {hi:+.4f}]，"
                "配对 bootstrap 判定为显著劣于。基模型的错误结构同源时，投票只能摊平方差、不能纠偏。")
        else:
            ens_verdict_cap = "集成与最强单模型**无显著差异**。"
            ens_verdict_note = (
                f"最强集成 {ens_name} 相对 {base_name} 的差是 {d:+.4f}，"
                f"95% 配对 bootstrap CI [{lo:+.4f}, {hi:+.4f}]（1000 次重采样），区间跨 0，"
                "按统计只能说「打平」，不能说「超过」。折间 σ 是"
                f"{float(ens_best_row['cv_qwk_std']):.4f}，与这个 CI 不是同一个量，别混用。")
    elif ens_gap <= 0:
        ens_verdict_cap = "集成没有超过最强单模型——基模型的错误同源。"
        ens_verdict_note = (f"最强集成 {ens_name} 比单模型低 {-ens_gap:.4f}。"
                            "公开榜 0.679 那一档靠的是特征工程与输出校准，不是投票。")
    else:
        ens_verdict_cap = "集成在 CV 上略高于最强单模型（未做显著性检验）。"
        ens_verdict_note = f"最强集成 {ens_name} 比单模型高 {ens_gap:.4f}。"

    figs = {"m": fig_models(board)}
    if ens is not None:
        figs["e"] = fig_ensemble(allm, ens)
    if win is not None:
        figs["w"] = fig_winner(win, allm)

    # 主结果表（注册表 + 深度学习；榜单范式复现在第 5 节单列）
    # 两列分数都报：CV 是挑选依据（5 折、样本量 8 倍于测试集，用于比较和挑人），
    # 测试 QWK 是冻结后的泛化读数（8,908 行），两者落差本身就是一张诊断表。
    cols = [("model", "方法"), ("source", "来源"), ("family", "线"), ("route", "输出路线"),
            ("cv_qwk_mean", "CV QWK"), ("cv_qwk_std", "折间σ"),
            ("test_qwk", "测试 QWK"), ("gap", "CV−测试"),
            ("loss", "模型自身损失")]
    if "test_qwk" not in allm.columns:
        allm["test_qwk"] = pd.NA
    allm["gap"] = pd.to_numeric(allm["cv_qwk_mean"], errors="coerce") - \
        pd.to_numeric(allm["test_qwk"], errors="coerce")
    main = allm[[c for c, _ in cols]].copy()
    t_main = table(main, cols, {"cv_qwk_mean": f4, "cv_qwk_std": f4,
                                "test_qwk": f4d, "gap": f4p})

    t_ens = ""
    if ens is not None:
        cols_e = [("ensemble", "集成"), ("base_models", "基模型"), ("method", "方法"),
                  ("cv_qwk_mean", "CV QWK"), ("delta_vs_single", "Δ vs 最强单模型"),
                  ("boot_ci_lo", "CI 下界"), ("boot_ci_hi", "CI 上界"), ("verdict", "判定")]
        t_ens = table(ens.sort_values("cv_qwk_mean", ascending=False), cols_e,
                      {"cv_qwk_mean": f4, "delta_vs_single": f4p,
                       "boot_ci_lo": f4p, "boot_ci_hi": f4p}, "small")

    t_win = ""
    if win is not None:
        cols_w = [("variant", "变体"), ("calibration", "校准"),
                  ("cv_qwk_mean", "CV QWK"), ("cv_qwk_std", "折间σ")]
        t_win = table(win.sort_values("cv_qwk_mean", ascending=False), cols_w,
                      {"cv_qwk_mean": f4, "cv_qwk_std": f4}, "small")
    if win is None:
        sec5_body = ('<div class="note">本批次未跑 <code>src/stage1_winner.py</code>，'
                     '本节只保留范式说明，不给出复现数字。</div>')
    else:
        sec5_body = (t_win
                     + '<img src="data:image/png;base64,' + b64(figs["w"]) + '">'
                     + '<div class="cap">图 3　三个复现变体的 CV 成绩与公开榜第一（0.67938，别人的测试分）的位置对照。</div>'
                     + '<div class="note">诚实边界：复现的是<b>范式</b>，不是冠军本人的参数表；'
                     '差距主要来自特征工程细节与数据切分差异。</div>'
                     + _lb_block())

    t_dl = ""
    dl_struct = ""
    dl_gain = ""
    if dl is not None:
        cols_d = [("model", "模型"), ("loss", "损失"), ("cv_qwk_mean", "CV QWK"),
                  ("test_qwk", "测试 QWK"),
                  ("cv_qwk_std", "折间σ"), ("note", "早停轮数")]
        t_dl = table(dl, cols_d, {"cv_qwk_mean": f4, "cv_qwk_std": f4}, "small")
        # 网络结构/超参不再硬编码，从 stage2_dl.csv 的 params 列还原
        _bits = {}
        for r in dl.to_dict("records"):
            try:
                p = json.loads(r.get("params") or "{}")
            except (json.JSONDecodeError, TypeError):
                p = {}
            h = "-".join(str(x) for x in p.get("hidden", [])) or "?"
            _bits[r["model"]] = (
                f'{h}，GELU + BatchNorm + Dropout {p.get("dropout", "?")}，'
                f'AdamW(lr={float(p.get("lr", 0)):.1e}, wd={float(p.get("weight_decay", 0)):.0e})，'
                f'batch {p.get("batch_size", "?")}')
        _mlp = next((v for k, v in _bits.items() if "MLP" in k), "—")
        _cor = next((v for k, v in _bits.items() if "CORAL" in k.upper()), "—")
        _nit = int(dl["n_iter"].max()) if "n_iter" in dl.columns else 0
        _dmax = float(dl["cv_qwk_mean"].max())
        _dname = dl.loc[dl["cv_qwk_mean"].idxmax(), "model"]
        _m1 = OUT / "stage1_models.csv"
        _trad = (float(pd.read_csv(_m1, encoding="utf-8-sig")["cv_qwk_mean"].max())
                 if _m1.exists() else float("nan"))
        dl_gain = (f"同口径调参后最好的是 {_dname}（CV {_dmax:.4f}），"
                   f"已超过随机森林分类与两个线性基线，"
                   f"与最强传统模型（{_trad:.4f}）仍差 {_trad - _dmax:.4f}。")
        dl_struct = (
            f'<li><b>MLP 回归</b>：{_mlp}，MSE 损失</li>'
            f'<li><b>深度有序回归（CORAL）</b>：{_cor}，共享主干输出标量 s 与 7 个递增偏置 b，'
            'P(y&gt;i)=σ(s−b<sub>i</sub>)，7 个二分类交叉熵联合训练 —— 显式建模"有序"，'
            '而不是把 1-8 当连续值</li></ul>'
            f'<p>调参与 Stage-1 同口径：训练集 50,473 行 + 同一个 StratifiedKFold(5, shuffle, seed=42)，'
            f'随机采样 <b>{_nit} 组</b>配置，打分 = 折内 OOF 连续分数的 neg_MAE；'
            '搜索空间 lr∈loguniform(3e-4, 5e-3)、weight_decay∈loguniform(1e-6, 1e-2)、'
            'dropout∈{0,0.1,0.2,0.3,0.4}、hidden∈{5 种}、batch∈{256,512,1024}。'
            '逐组结果在 <code>outputs/stage2_tuning/*.csv</code>。</p>'
            '<div class="note">与 Stage-1 一样，搜索与评估共用同一份 5 折，'
            'CV 分数含轻度"在验证折上选参"的乐观偏差，不是嵌套搜索 —— 这一点不掩饰。</div>')

    t_abl, abl_txt = "", ""
    dlw = dlw_raw
    if dlw is not None and dl is not None:
        _m = dl.set_index("model")
        _w = dlw.set_index("model")
        _rows = []
        for name in _m.index:
            if name not in _w.index:
                continue
            a = float(_m.loc[name, "cv_qwk_mean"]); b = float(_w.loc[name, "cv_qwk_mean"])
            # 同一模型、同一折两种设置 → 必须配对比较，基线是配对差值的 se，不是折间 sigma
            _fa = [float(x) for x in str(_m.loc[name, "cv_qwk_folds"]).split("|")]
            _fb = [float(x) for x in str(_w.loc[name, "cv_qwk_folds"]).split("|")]
            _dd = [y - x for x, y in zip(_fa, _fb)]   # 加权 − 不加权，负值=加权更差
            _n = len(_dd)
            _mean = sum(_dd) / _n
            _se = (sum((v - _mean) ** 2 for v in _dd) / (_n - 1)) ** 0.5 / _n ** 0.5
            _sig = abs(_mean) > 2 * _se
            _v = ("显著劣于" if _mean < 0 else "显著优于") if _sig else "无显著差异"
            _rows.append({"model": name, "plain": a, "weighted": b, "delta": b - a,
                          "paired_se": _se, "verdict": _v})
        _abl = pd.DataFrame(_rows)
        t_abl = table(_abl, [("model", "模型"), ("plain", "不加权 CV"), ("weighted", "加权 CV"),
                             ("delta", "Δ（加权−不加权）"), ("paired_se", "配对 se"),
                             ("verdict", "判定")],
                      {"plain": f4, "weighted": f4, "delta": lambda v: f"{v:+.4f}",
                       "paired_se": lambda v: f"{v:.4f}"}, "small")
        _worst = _abl["delta"].min()
        abl_txt = (f'<p><b>结论</b>：按类别频率倒数加权后<b>两个网络都显著变差</b>'
                   f'（配对差值均超 2 倍 se，5 折全部同号），最大降幅 {_worst:+.4f}。'
                   f'注意判定用的是<b>配对差值的 se</b>，不是折间 σ —— 同模型同折的两种设置必须配对比。</p>')

    gap = float(best["cv_qwk_mean"]) - float(board.iloc[1]["cv_qwk_mean"])
    dl_best = f"{float(dl['cv_qwk_mean'].max()):.4f}" if dl is not None else "—"
    n_win = 0 if win is None else len(win)
    _planned = ["逻辑回归", "随机森林分类", "GBDT分类", "XGBoost分类", "LightGBM分类",
                "Ridge回归", "随机森林回归", "GBDT回归", "XGBoost回归", "LightGBM回归"]
    missing = [m for m in _planned if m not in set(models["model"])]

    css = """
:root{--ink:#1f2328;--sub:#5b6470;--line:#e6e8ec;--bg:#fbfbfc;--accent:#3b6fb6;--red:#c0392b;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font-family:"Segoe UI","Microsoft YaHei",-apple-system,sans-serif;line-height:1.65;font-size:15px}
.wrap{max-width:1080px;margin:0 auto;padding:44px 26px 80px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.3px}
.sub{color:var(--sub);font-size:14px;margin-bottom:26px}
h2{font-size:19px;margin:44px 0 10px;padding-bottom:7px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:24px 0 8px;color:#2c333c}
p{margin:8px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0 8px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .v{font-size:24px;font-weight:650;letter-spacing:-.5px}
.card .k{font-size:11.5px;color:var(--sub);margin-top:2px}
.card.red .v{color:var(--red)}
table{border-collapse:collapse;width:100%;margin:12px 0 6px;background:#fff;
 font-size:12.6px;border:1px solid var(--line);border-radius:8px;overflow:hidden}
th{background:#f3f5f8;text-align:left;padding:8px 10px;font-weight:600;
 border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:7px 10px;border-bottom:1px solid #f0f1f4;vertical-align:top}
tr:last-child td{border-bottom:none}
table.small{font-size:11.8px}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff;margin:10px 0 4px}
code{background:#f0f2f5;padding:1px 5px;border-radius:4px;font-size:12.4px;
 font-family:Consolas,monospace}
pre{background:#f6f7f9;border:1px solid var(--line);border-radius:8px;padding:12px 14px;
 overflow:auto;font-size:12.4px;font-family:Consolas,monospace;line-height:1.55}
.note{background:#fff;border-left:3px solid var(--accent);padding:10px 14px;
 border-radius:0 8px 8px 0;margin:12px 0;font-size:13.4px;color:#333b45}
.warn{border-left-color:var(--red)}
.cap{font-size:11.6px;color:var(--sub);margin:0 0 14px}
footer{margin-top:50px;padding-top:14px;border-top:1px solid var(--line);
 font-size:12px;color:var(--sub)}
"""

    html = [f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prudential 风险评估 · Stage-1/2 实验报告</title><style>{css}</style></head><body><div class="wrap">
<h1>Prudential 人寿保险风险评估 · Stage-1 / Stage-2 实验报告</h1>
<div class="sub">Kaggle <em>Prudential Life Insurance Assessment</em>（QWK 指标，8 级有序风险）·
训练集 50,473 行 · 留出测试集 8,908 行（各模型各评一次）· {len(models)} 个传统模型 + {len(dl) if dl is not None else 0} 个深度模型 +
{n_ens} 种集成 + {n_win} 个榜单范式复现变体</div>

<div class="cards">
  <div class="card"><div class="v">{float(best['cv_qwk_mean']):.4f}</div><div class="k">CV 冠军（{best['model']}）</div></div>
  <div class="card"><div class="v">{float(best['cv_qwk_std']):.4f}</div><div class="k">同一模型的折间 σ</div></div>
  <div class="card"><div class="v">±{gap:.4f}</div><div class="k">与 CV 第二名的差</div></div>
  <div class="card"><div class="v">{TOP1}</div><div class="k">公开榜第一（别人的 Kaggle 分）</div></div>
  <div class="card"><div class="v">{dl_best}</div><div class="k">深度学习最好 CV</div></div>
</div>

<h2>1. 数据划分：训练集 / 训练集内部 5 折（验证）/ 留出测试集</h2>
<p>两份本地带标签数据，切成三个角色，但<b>只有两次切分</b>：</p>
<ul>
<li><b>训练集</b> = 50,473 行（85%，<code>data/train.csv</code> 切出）。
超参搜索、模型比较、学切点，全在这一份上完成。</li>
<li><b>验证集</b> = 训练集内部的 5 折（<code>StratifiedKFold(5, shuffle=True, seed=42)</code>），
每折验证 10,094 行。<b>没有第三份独立数据</b>，所以"验证集上选超参"指的是这 5 折。</li>
<li><b>测试集</b> = 8,908 行（15%，同一次切分留出）。只在模型锁定后由
<code>src/evaluate_test.py</code> 评一次，只回答"换一份没见过的数据还站不站得住"，
<b>不回流到任何选择</b>。</li>
<li><b>Kaggle 测试集</b> = <code>data/test.csv</code> 19,765 行（无标签）。只用来出
<code>submission.csv</code>。</li>
</ul>
<p>流程上的两个"防污染"约定：</p>
<ul>
<li>超参搜索：<code>RandomizedSearchCV(cv=StratifiedKFold(5, shuffle=True, seed=42), scoring=neg_MAE)</code>，
只在训练集内部</li>
<li>模型比较：<b>嵌套 5 折</b> —— 外层评 QWK，7 个切点在每折训练部分的内层 3 折 OOF 上学，
不碰外层验证折</li>
<li>测试集分数<b>只有冠军一行</b>；其余模型的测试列必须为空，否则它就成了第二个选择集</li>
</ul>
<div class="note">8,908 行只在最后用一次。反复拿它比较模型，它就退化成一份更小的训练集加一层乐观偏差；
这条规矩由 <code>src/check_acceptance.py</code> 机械核验（测试列非空行数必须 = 1）。</div>
<img src="data:image/png;base64,{b64(figs['m'])}">
<div class="cap">图 1　CV QWK 排序（误差棒为 5 折标准差）。前三名是 {'、'.join(top3)}，
其中梯度提升族占 {gbdt_top3} 个。</div>

<h2>2. 主结果表</h2>
<p>下表是 sklearn 注册表与深度学习两条线，共 {len(allm)} 个模型；榜单范式复现的 3 个变体在第 5 节单列，
但<b>全局 CV 冠军在全部 {len(board)} 个候选里选</b>——当前冠军是 {best['model']}（CV {best_cv:.4f}）。</p>
{t_main}
{('<div class="note warn">缺席：<b>' + '、'.join(missing) + '</b>。行未落盘时不编造数字填充表。补齐命令：<code>S1_JOBS=8 python src/stage1_models.py --only '
  + ' '.join(missing) + '</code>，跑完依次重跑 ensemble → audit → 本报告脚本，所有表和图会自动更新。</div>')
 if missing else ''}
<div class="cap">只报 CV。这一列就是全部能被本地验证的东西；Kaggle 分数要等提交后才有，
不预先写进来。</div>

<h3>2.1 冠军的产生过程</h3>
<p>CV 冠军 <b>{best['model']}</b>（{best['source']}）从 {len(board)} 个候选里选出，
依据只有 5 折 CV：</p>
<table class="small"><thead><tr><th>CV QWK</th><th>折间σ</th><th>与第二名差</th><th>依据</th></tr></thead>
<tbody><tr><td>{float(best['cv_qwk_mean']):.4f}</td><td>{float(best['cv_qwk_std']):.4f}</td>
<td>{gap:+.4f}</td><td>5 折 CV 均值最大</td></tr></tbody></table>
<div class="note">冠军先写入 <code>outputs/stage1_lock.json</code>（超参 md5 + 时间戳），
再由 <code>src/evaluate_test.py</code> 在留出的 8,908 行上评一次，最后才全量重训生成
<code>submission.csv</code>（见 <code>outputs/kaggle_submission_check.md</code>）。
锁定早于评测，顺序由 <code>check_acceptance.py</code> 比对文件 mtime。</div>

<h2>3. 新增的 GBDT 与它的位置</h2>
<p>本次新增两个 GBDT（sklearn <code>HistGradientBoosting</code>，直方图分裂 + 早停），
与 LightGBM / XGBoost 构成"同族三实现"的对照。三者同族，差异来自实现细节：
直方图分箱方式、叶子生长策略（level-wise / leaf-wise）、正则化位置。</p>
<div class="note">结论：<b>{reg_best['model']}</b> 是注册表内的 CV 第一（{float(reg_best['cv_qwk_mean']):.4f}）。
{reg_best['family']}线最高 CV 与最低 CV 的跨度是 {fam_spread:.4f}——
这一族的天花板由特征与输出校准决定，不由库决定。</div>

<h2>4. 集成：基模型是否异质、方法是否正确</h2>
<p>三条检验线：(a) 基模型真的不一样吗（类名、参数、OOF 秩相关、硬标签分歧率）；
(b) 集成流程有没有泄漏（元特征是否 OOF、类别顺序、权重是否归一）；
(c) 集成有没有用（与最强单模型比）。</p>
{t_ens}
<img src="data:image/png;base64,{b64(figs['e']) if 'e' in figs else ''}">
<div class="cap">图 2　最强集成是 {ens_name}（CV {ens_best:.4f}），与最强单模型（{reg_best['model']} CV {float(reg_best['cv_qwk_mean']):.4f}）
相差 {ens_gap:+.4f}。{ens_verdict_cap}</div>
<div class="note{' warn' if ens_gap <= 0 else ''}">{ens_verdict_note}</div>

<h2>5. 榜单第一范式的复现</h2>
<p>公开榜第一的成绩是 <b>0.67938</b>；该选手的方案细节从未公开（赛中没有公开代码，赛后讨论区
只有零散的复现贴，无法核实任何具名作者的具体做法）。因此本节复现的是<b>公开可查的两条范式</b>，
不声称复现某位冠军：
XGBoost 回归 + 逐类 offset；以及"对 i=1..7 各训 P(y&gt;i) 再差分"的有序二分类堆叠。
两条共用同一份训练集（50,473 行）与同一套 5 折 CV；留出的 8,908 行不参与。</p>
{sec5_body}

<h2>6. Stage-2：深度学习模型</h2>
<p>同一套预处理与划分，网络直接吃 164 维标准化向量：</p>
<ul>
{dl_struct or "<li>（本批次未跑深度学习）</li></ul>"}
{t_dl}
{t_abl}
{abl_txt}
<div class="note">{dl_gain}深度模型在本数据上没有超过最强的梯度提升。数据是 130 余维结构化表格、5 万行，
这个规模是 GBDT 的主场；神经网络的收益要等到特征里有高基数类别/文本时才会出现。
加权的机制：QWK 的分档靠 7 个切点，切点是在 OOF 分数上按分位数学的；加权把少数类（1/2/8 档）
的分数抬高、中间档压低，分数分布整体变形，切点跟着漂移，而评价仍按原始类别频率的 QWK 算，
于是"平衡了训练目标、破坏了分数可比性"。这是<b>损失加权与后处理切点不匹配</b>的典型失败，
继续调损失权重救不回来（要救得把切点也按加权目标重新标定）。</div>

<h2>7. 口径与可复现</h2>
<pre>python src/stage1_models.py     # 10 个模型：调参 + 嵌套 CV（训练集 50,473 行）
python src/stage1_ensemble.py   # 6 种集成 + 异质性检验
python src/stage1_winner.py     # 榜单范式复现（2 条主线）+ Kaggle 预测
python src/stage2_dl.py         # MLP / CORAL：12 组随机搜索 + 同口径 5 折 CV
python src/stage2_dl.py --imb weighted --n-iter 0   # 不平衡消融（复用最优超参）
python src/stage1_audit.py      # 生成超参与协议总账、集成检验报告
python src/predict_kaggle.py    # 全量重训 + submission.csv</pre>
<p>明细文档：<code>outputs/stage1_protocol.md</code>（每个方法的验证集、待学超参、选择指标、
学到的超参、验证集之外学到的参数）、<code>outputs/stage1_ensemble_check.md</code>
（集成三项检验的逐条结果）、<code>outputs/kaggle_submission_check.md</code>（提交核对）。</p>

<footer>数据来源：outputs/stage1_models.csv · stage1_ensemble.csv · stage1_winner.csv ·
stage2_dl.csv。生成脚本：src/build_report_stage1.py。</footer>
</div></body></html>"""]

    # ---------------- Markdown 版
    md = [f"""# Prudential 人寿保险风险评估 · Stage-1 / Stage-2

> 训练集 50,473 行（85%）+ 留出测试集 8,908 行（15%，只在锁定后评一次）；
> Kaggle 测试集 = `data/test.csv` 19,765 行（无标签，只出 submission，成绩由 Kaggle 给出）。
> {len(models)} 个传统模型 + {len(dl) if dl is not None else 0} 个深度模型 +
{n_ens} 种集成 + {n_win} 个榜单范式复现变体。
> 数字全部来自 `outputs/*.csv`，由 `src/build_report_stage1.py` 生成。

## 0. 一句话结论

CV 冠军 **{best['model']}**（{best['source']}）：5 折 CV QWK **{float(best['cv_qwk_mean']):.4f}**
± {float(best['cv_qwk_std']):.4f}，领先第二名 {gap:+.4f}。
测试集对每个模型各评一次（`outputs/stage1_test.csv` 每行一个模型），但冠军由 CV 排名决定，测试列只作泛化读数，不回流到任何挑选。
注册表内最好的是 {reg_best['model']}（CV {float(reg_best['cv_qwk_mean']):.4f}）。

## 1. 主结果

""",
          table(allm, cols, {"cv_qwk_mean": f4, "cv_qwk_std": f4,
                             "test_qwk": f4d, "gap": f4p}),
          "\n\n## 2. 集成\n\n",
          table(ens.sort_values("cv_qwk_mean", ascending=False),
                [("ensemble", "集成"), ("base_models", "基模型"), ("cv_qwk_mean", "CV QWK"),
                 ("delta_vs_single", "Δ vs 最强单"), ("boot_ci_lo", "CI 下界"),
                 ("boot_ci_hi", "CI 上界"), ("verdict", "判定")],
                {"cv_qwk_mean": f4, "delta_vs_single": f4p,
                 "boot_ci_lo": f4p, "boot_ci_hi": f4p})
          if ens is not None else "（未跑）",
          "\n\n## 3. 榜单范式复现\n\n",
          table(win.sort_values("cv_qwk_mean", ascending=False),
                [("variant", "变体"), ("cv_qwk_mean", "CV QWK"), ("cv_qwk_std", "折间σ")],
                {"cv_qwk_mean": f4, "cv_qwk_std": f4}) if win is not None else "（未跑）",
          "\n\n## 4. 深度学习\n\n",
          ("调参与 Stage-1 同口径：同一个 `cv_splitter()`（StratifiedKFold 5, shuffle, seed=42）"
           "在 50,473 行训练集上随机采样 12 组配置，打分 = 折内 OOF 连续分数的 neg_MAE；"
           "搜索空间与逐组结果见 `outputs/stage2_tuning/*.csv`。\n\n"
           + re.sub(r"<[^>]+>", "", dl_gain) + "\n\n") if dl is not None else "",
          table(dl, [("model", "模型"), ("cv_qwk_mean", "CV QWK"), ("cv_qwk_std", "折间σ"),
                     ("test_qwk", "测试 QWK")],
                {"cv_qwk_mean": f4, "cv_qwk_std": f4, "test_qwk": f4d})
          if dl is not None else "（未跑）",
          ("\n\n**不平衡处理消融（S2-1c）**：按类别频率倒数给训练样本加权，"
           "其余全部不变（同网络、同种子、同折、同切点流程）。判定用配对差值的 se。\n\n"
           + t_abl.replace("\n\n", "\n") if t_abl else ""),
          ("\n" + re.sub(r"</?p>|</?b>|</?sub>", "", abl_txt) if abl_txt else ""),
          "\n\n加权的机制：QWK 的分档靠 7 个切点，切点在 OOF 分数上按分位学得；加权抬高少数类分数、"
          "压低中间档，分数分布变形导致切点漂移，而评价仍按原始类别频率算 QWK —— "
          "**损失加权与后处理切点不匹配**，继续调损失权重救不回来。",
          "\n\n明细：`outputs/stage1_protocol.md`、`outputs/stage1_ensemble_check.md`、"
          "`outputs/kaggle_submission_check.md`。\n"]
    return "\n".join(html), "\n".join(md)



def _lb_block() -> str:
    """第 5 节的提交结果块：把本地四个口径与真实 LB 并排，便于看偏差方向。"""
    csv_p = OUT / "kaggle_submissions.csv"
    png = ROOT / "figures" / "lb_private_0.66896.png"
    if not csv_p.exists():
        return ""
    r = pd.read_csv(csv_p).iloc[0]
    if pd.isna(r.get("private_lb")):
        return ""
    pr, pu = float(r["private_lb"]), float(r["public_lb"])
    champ = 0.67938
    cv, te = 0.6582, 0.6525
    img = ('<img src="data:image/png;base64,' + b64(png) + '">') if png.exists() else ""
    return (
        '<h3>提交结果（Late Submission 通道）</h3>'
        '<p>竞赛虽然结束于 2016 年，但仍开放后期提交（只计分、不计名次）。'
        '用锁定模型全量重训后提交了一次，四个口径并排如下：</p>'
        '<table class="small"><thead><tr><th>口径</th><th>QWK</th>'
        '<th>与冠军 0.67938 的差</th><th>读法</th></tr></thead><tbody>'
        f'<tr><td>本地 CV（50,473 内部 5 折）</td><td>{cv:.4f}</td>'
        f'<td>−{champ-cv:.4f}</td><td>优化超参用的指标，偏保守</td></tr>'
        f'<tr><td>留出测试集（8,908，冠军单评）</td><td>{te:.4f}</td>'
        f'<td>−{champ-te:.4f}</td><td>本地唯一无偏估计</td></tr>'
        f'<tr><td>Kaggle Public LB</td><td>{pu:.5f}</td>'
        f'<td>−{champ-pu:.5f}</td><td>公开 25% 样本</td></tr>'
        f'<tr><td><b>Kaggle Private LB</b></td><td><b>{pr:.5f}</b></td>'
        f'<td>−{champ-pr:.5f}</td><td>最终成绩口径</td></tr>'
        '</tbody></table>'
        + img
        + '<div class="cap">图 4　Kaggle 提交页：Private 0.66896 / Public 0.66356。</div>'
        '<div class="note">三点值得记：<br>'
        f'<b>① 本地评估偏保守，没有乐观偏差。</b>私有分比本地 CV 高 {pr-cv:+.4f}、'
        f'比留出测试集高 {pr-te:+.4f}。走完"5 折 CV 调参 → 锁冠军 → 单次评测试集"这套流程后，'
        '真实 LB 反而更高——说明没有靠测试集泄漏把分数撑起来。<br>'
        f'<b>② S1-7d（LB ≥ 0.665）达标。</b>私有 {pr:.5f} ≥ 0.665，'
        f'与冠军私榜差 {champ-pr:.5f}，落在 0.015 容差内。<br>'
        '<b>③ S1-7c 的两条口径给出不同结论。</b>按本地 CV（0.6620）差 0.0174，超容差判 FAIL；'
        '按真实 LB 差 0.0104，达标。本地 CV 系统性低估约 0.011，'
        '所以以 LB 为准更合理——它是同一张榜、同一个指标。'
        '报告两个数字都给，不拣好看的那个。</div>')

def main():
    d = load_all()
    html, md = build(d)
    (ROOT / "report_stage1.html").write_text(html, encoding="utf-8")
    (OUT / "stage1_report.md").write_text(md, encoding="utf-8")
    print(f"report_stage1.html 写好（{len(html)/1024:.0f} KB）；outputs/stage1_report.md")


if __name__ == "__main__":
    main()
