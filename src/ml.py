"""第五阶段：机器学习 + 消融实验。

问题：已经知道两队实力（公式模型、Elo）的前提下，再加上赛程、打法、打法对位，预测会不会更准？

做法：
- 逐季滚动验证：预测 2021-22 只用 2016-17 ~ 2020-21 训练；预测 2022-23 时把 2021-22 也加进去……
  一直到 2025-26。一共 5 个赛季、约 6000 场比赛是模型没见过的，比只测一个赛季稳得多
- 模型：岭回归预测分差（线性、能看系数），胜率 = Φ(预测分差 / σ)，σ 用训练集上的交叉验证残差估计
        另外用梯度提升树跑一遍全部特征，看有没有线性模型漏掉的非线性和交叉关系
- 消融：A → A+B → A+B+C → A+B+C+D，每加一组，看对数损失、Brier、准确率、分差误差怎么变
- 显著性：逐场比较"加了这组特征"和"只用 A"的对数损失，算平均差和 95% 置信区间

用法：python src/ml.py（需要先跑 python src/features.py）
"""
import logging
import pickle

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import FINAL_MODEL_PATH, RESULTS_DIR, season_str
from evaluate import fmt, score
from features import PLAYTYPES, feature_groups, load_features
from sim_profiles import ZONE_NAMES
from style import load_styles

ML_RESULTS = RESULTS_DIR / "ml"
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]
SETS = {"A 实力": "A", "A+B 加赛程": "AB", "A+B+C 加打法": "ABC", "A+B+C+D 加打法对位": "ABCD",
        # 事后补做：只加第四阶段那个"打法对位得分"这一个特征（全特征模型里它的系数最大）
        "A+B+打法对位得分（补做）": ["A", "B", "style_match_pts"],
        # 伤病：加上"今晚上场阵容比平时强/弱几分"。旧版球员价值只用数据统计，新版再往 on-off 修正一点
        "A+B+L 加阵容（旧版价值：只用数据统计）": ["A", "B", "lineup_adj_box"],
        "A+B+L 加阵容（新版价值：+ on-off 修正）": ["A", "B", "L"],
        # 改进实力估计：对手调整 + 近期加权的评分（E）；今晚阵容的球员价值总和（R）
        "A+B+L+E 加对手调整评分": ["A", "B", "L", "E"],
        "A+B+L+R 加阵容实力": ["A", "B", "L", "R"],
        "A+B+L+E+R 两个都加": ["A", "B", "L", "E", "R"]}
FINAL_GROUPS = ["A", "B", "L", "E", "R"]   # 最终模型用哪几组（看完结果定的；E、R 提升很小但方向一致，赛季初最明显）
PT_NAMES = {"Isolation": "单打", "Transition": "快攻", "PRBallHandler": "挡拆持球", "PRRollMan": "挡拆顺下",
            "Postup": "背身", "Spotup": "定点投篮", "Handoff": "手递手", "Cut": "空切", "OffScreen": "无球掩护"}


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 25)))


def gbm():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.03, max_leaf_nodes=15,
                                         min_samples_leaf=80, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.15, random_state=0)


def rolling(df, cols, make_model):
    """逐季滚动：返回每场的 (预测分差, 主队胜率)。"""
    margin = pd.Series(np.nan, index=df.index)
    prob = pd.Series(np.nan, index=df.index)
    for s in TEST_SEASONS:
        tr, te = df.SEASON < s, df.SEASON == s
        X, y = df.loc[tr, cols], df.loc[tr, "MARGIN"]
        # σ 用训练集上按赛季分组的交叉验证残差，避免训练集上的过拟合让胜率太自信
        oof = cross_val_predict(make_model(), X, y, groups=df.loc[tr, "SEASON"], cv=GroupKFold(5))
        sigma = float(np.std(y - oof))
        model = make_model().fit(X, y)
        margin[te] = model.predict(df.loc[te, cols])
        prob[te] = norm.cdf(margin[te] / sigma)
    return margin, prob


def save_final_model(df, cols):
    """最终模型：用全部赛季训练"实力 + 赛程"，给 predict.py 用。"""
    oof = cross_val_predict(ridge(), df[cols], df.MARGIN, groups=df.SEASON, cv=GroupKFold(5))
    sigma = float(np.std(df.MARGIN - oof))
    model = ridge().fit(df[cols], df.MARGIN)
    FINAL_MODEL_PATH.write_bytes(pickle.dumps({"model": model, "cols": cols, "sigma": sigma, "groups": FINAL_GROUPS}))
    return sigma


def per_game_logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def label(col, names):
    zone = {k: v for k, v in ZONE_NAMES.items()}
    eff = {"ftrip": "罚球回合", "orb": "前场板", "tov": "失误"}
    fixed = {"formula_margin": "公式模型分差", "elo_diff": "Elo 差", "home": "主场",
             "rest_h": "主队休息天数", "rest_a": "客队休息天数", "b2b_h": "主队背靠背", "b2b_a": "客队背靠背",
             "style_match_pts": "打法对位得分（解析算出）", "adj_net": "对手调整评分差",
             "lineup_strength": "阵容实力差", "lineup_adj": "阵容调整（伤病）"}
    if col in fixed:
        return fixed[col]
    if col.startswith("d_off_share_") or col.startswith("d_def_share_"):
        side = "进攻" if "_off_" in col else "防守放出"
        return f"{side}{zone[col.split('_')[-1]]}出手占比"
    if col.startswith(("d_off_", "d_def_")):
        side = "进攻" if col.startswith("d_off_") else "防守逼出"
        return f"{side}{eff[col.split('_')[-1]]}"
    if col.startswith("ix_share_"):
        return f"对位：{zone[col.split('_')[-1]]}出手"
    if col.startswith("ix_"):
        return f"对位：{eff[col[3:]]}"
    if col.startswith("d_pt_"):
        return f"上季战术频率：{PT_NAMES[col[5:]]}"
    if col.startswith("type_"):
        return f"上季类型：{names[int(col[5:])]}"
    if col.startswith("pair_"):
        i, j = map(int, col[5:].split("_"))
        return f"类型对位：{names[i].replace('型', '')} vs {names[j].replace('型', '')}"
    return col


def main():
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    df = load_features()
    groups = feature_groups(df.columns)
    _, info = load_styles()
    names = [c["name"] for c in info["clusters"]]
    test = df.SEASON.isin(TEST_SEASONS)
    y, m = df.loc[test, "HOME_WIN"].to_numpy(), df.loc[test, "MARGIN"].to_numpy()
    print(f"{len(df)} 场比赛；滚动测试 {season_str(TEST_SEASONS[0])} ~ {season_str(TEST_SEASONS[-1])}，"
          f"共 {test.sum()} 场\n")

    runs = {}
    for name, keys in SETS.items():
        cols = sum((groups[k] if k in groups else [k] for k in keys), [])
        runs[f"{name}（岭回归，{len(cols)} 个特征）"] = rolling(df, cols, ridge)
        print(f"  跑完：{name}")
    all_cols = sum((groups[k] for k in "ABCD"), [])
    runs[f"A 实力（梯度提升树）"] = rolling(df, groups["A"], gbm)
    runs[f"A+B+C+D（梯度提升树，{len(all_cols)} 个特征）"] = rolling(df, all_cols, gbm)
    print("  跑完：梯度提升树\n")

    # ---- 总表 ----
    table = pd.DataFrame({k: score(p[test], y, mg[test], m) for k, (mg, p) in runs.items()}).T
    table = table.drop(columns="总分误差")
    base_name = next(iter(runs))
    base_ll = per_game_logloss(runs[base_name][1][test].to_numpy(), y)
    base_se = (runs[base_name][0][test].to_numpy() - m) ** 2
    deltas = {}
    for k, (mg, p) in runs.items():
        d = base_ll - per_game_logloss(p[test].to_numpy(), y)          # 正数 = 比 A 好
        e = base_se - (mg[test].to_numpy() - m) ** 2
        deltas[k] = {"对数损失下降×1000": 1000 * d.mean(), "±（95%）": 1000 * 1.96 * d.std() / np.sqrt(len(d)),
                     "分差平方误差下降": e.mean(), "± ": 1.96 * e.std() / np.sqrt(len(e))}
    deltas = pd.DataFrame(deltas).T

    # ---- 每个赛季 ----
    first, last = base_name, list(runs)[3]
    per_season = pd.DataFrame({
        season_str(s): {
            "A 准确率": score(runs[first][1][df.SEASON == s], df.HOME_WIN[df.SEASON == s])["准确率"],
            "A+B+C+D 准确率": score(runs[last][1][df.SEASON == s], df.HOME_WIN[df.SEASON == s])["准确率"],
            "对数损失下降×1000": 1000 * (per_game_logloss(runs[first][1][df.SEASON == s].to_numpy(),
                                                       df.HOME_WIN[df.SEASON == s].to_numpy())
                                      - per_game_logloss(runs[last][1][df.SEASON == s].to_numpy(),
                                                         df.HOME_WIN[df.SEASON == s].to_numpy())).mean(),
        } for s in TEST_SEASONS}).T

    # ---- 阵容变化大的比赛：加了阵容以后准了多少 ----
    ab_name = next(k for k in runs if k.startswith("A+B 加赛程"))
    abl_name = next(k for k in runs if k.startswith("A+B+L 加阵容（新版"))
    big = test & (df.lineup_adj.abs() >= 3)
    by_size = pd.DataFrame({
        name: {"场数": int(mask.sum()),
               "只用实力+赛程 准确率": score(runs[ab_name][1][mask], df.HOME_WIN[mask])["准确率"],
               "加阵容后 准确率": score(runs[abl_name][1][mask], df.HOME_WIN[mask])["准确率"],
               "分差误差（前）": np.abs(runs[ab_name][0][mask] - df.MARGIN[mask]).mean(),
               "分差误差（后）": np.abs(runs[abl_name][0][mask] - df.MARGIN[mask]).mean()}
        for name, mask in (("阵容差 < 3 分", test & ~big), ("阵容差 ≥ 3 分", big))}).T

    # ---- 改进实力估计：和现在的最终模型（A+B+L）逐场比 ----
    ll_abl = per_game_logloss(runs[abl_name][1][test].to_numpy(), y)
    se_abl = (runs[abl_name][0][test].to_numpy() - m) ** 2
    vs_abl = {}
    for k, (mg, p) in runs.items():
        if k.startswith("A+B+L+"):
            d = ll_abl - per_game_logloss(p[test].to_numpy(), y)
            e = se_abl - (mg[test].to_numpy() - m) ** 2
            vs_abl[k] = {"准确率": score(p[test], y)["准确率"],
                         "对数损失下降×1000": 1000 * d.mean(), "±（95%）": 1000 * 1.96 * d.std() / np.sqrt(len(d)),
                         "分差平方误差下降": e.mean(), "± ": 1.96 * e.std() / np.sqrt(len(e))}
    vs_abl = pd.DataFrame(vs_abl).T

    # ---- 系数：用全部赛季拟合，看每个特征"高一个标准差，分差变几分" ----
    final = ridge().fit(df[all_cols], df.MARGIN)
    coef = pd.Series(final[-1].coef_, index=all_cols)
    group_of = {c: k for k, cols in groups.items() for c in cols}
    coef_table = pd.DataFrame({"特征": [label(c, names) for c in coef.index], "组": [group_of[c] for c in coef.index],
                               "系数（分）": coef.values}, index=coef.index)
    top_style = coef_table[coef_table.组.isin(["C", "D"])].reindex(
        coef_table[coef_table.组.isin(["C", "D"])]["系数（分）"].abs().sort_values(ascending=False).index).head(12)
    other = coef_table[coef_table.组.isin(["A", "B"])]
    ab_cols = groups["A"] + groups["B"]
    ab = ridge().fit(df[ab_cols], df.MARGIN)
    raw = pd.Series(ab[-1].coef_ / ab[0].scale_, index=ab_cols)   # 换回原始单位：每 1 个单位变几分
    sched = pd.DataFrame({"特征": [label(c, names) for c in groups["B"]],
                          "影响（分）": raw[groups["B"]].values})

    # ---- 输出 ----
    print("===== 滚动测试总成绩（5 个赛季合计） =====")
    print(fmt(table, pct_cols=["准确率"]).to_string())
    print("\n===== 和只用 A 比：提升了多少（正数 = 更好；± 是 95% 置信区间） =====")
    print(deltas.round(3).to_string())
    print("\n===== 每个赛季 =====")
    print(fmt(per_season, pct_cols=["A 准确率", "A+B+C+D 准确率"], digits=2).to_string())
    print("\n===== 阵容（伤病）变化大的比赛 =====")
    print(fmt(by_size, pct_cols=["只用实力+赛程 准确率", "加阵容后 准确率"], digits=2).to_string())
    print("\n===== 改进实力估计：和 A+B+L 比（正数 = 更好） =====")
    print(fmt(vs_abl, pct_cols=["准确率"], digits=3).to_string())
    print("\n===== 实力和赛程特征的系数（高一个标准差，主队分差变几分） =====")
    print(other[["特征", "系数（分）"]].round(2).to_string(index=False))
    print("\n===== 赛程的影响（实力 + 赛程模型，原始单位：背靠背 = 是/否，休息 = 每多 1 天） =====")
    print(sched.round(2).to_string(index=False))
    print("\n===== 打法和对位特征里系数最大的 12 个 =====")
    print(top_style[["特征", "组", "系数（分）"]].round(2).to_string(index=False))

    ML_RESULTS.mkdir(parents=True, exist_ok=True)
    sigma = save_final_model(df, sum((groups[k] for k in FINAL_GROUPS), []))
    print(f"\n最终模型（{'+'.join(FINAL_GROUPS)}，全部赛季训练）已保存，σ = {sigma:.2f}：{FINAL_MODEL_PATH.relative_to(RESULTS_DIR.parent)}")
    path = draw(deltas)
    out = df.loc[test, ["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "MARGIN"]].copy()
    for k, (mg, p) in runs.items():
        out[f"{k}_胜率"] = p[test].round(3)
    out.to_csv(ML_RESULTS / "rolling_predictions.csv", index=False)
    md = [
        "# 机器学习 + 消融实验\n",
        f"逐季滚动验证：测试 {season_str(TEST_SEASONS[0])} ~ {season_str(TEST_SEASONS[-1])}（{test.sum()} 场），"
        "每个测试赛季只用它之前的赛季训练。所有特征都是赛前的。\n",
        "## 总成绩\n", fmt(table, pct_cols=["准确率"]).to_markdown(),
        "\n\n## 和只用 A 比（正数 = 更好，± 是 95% 置信区间）\n", deltas.round(3).to_markdown(),
        "\n\n## 每个赛季\n", fmt(per_season, pct_cols=["A 准确率", "A+B+C+D 准确率"], digits=2).to_markdown(),
        "\n\n## 阵容（伤病）变化大的比赛\n",
        fmt(by_size, pct_cols=["只用实力+赛程 准确率", "加阵容后 准确率"], digits=2).to_markdown(),
        "\n\n注意：回测里\"今晚谁上场\"用的是实际上场名单，相当于赛前完全知道伤病情况。"
        "真实预测时用的是赛前的官方伤病报告，会有临时变动（出战成疑、临场决定轮休）。\n",
        "\n\n## 改进实力估计：和 A+B+L 逐场比（正数 = 更好，± 是 95% 置信区间）\n",
        fmt(vs_abl, pct_cols=["准确率"], digits=3).to_markdown(),
        "\n\n## 系数（岭回归，全部赛季拟合；高一个标准差，主队分差变几分）\n",
        other[["特征", "系数（分）"]].round(2).to_markdown(index=False),
        "\n\n主场优势在截距里（几乎所有比赛都有主场，所以\"主场\"这个特征本身的系数很小）。\n",
        "\n赛程的影响（实力 + 赛程模型，原始单位）：\n\n", sched.round(2).to_markdown(index=False),
        "\n\n打法和对位特征里最大的 12 个：\n\n",
        top_style[["特征", "组", "系数（分）"]].round(2).to_markdown(index=False),
        f"\n\n![消融实验]({path.relative_to(RESULTS_DIR).as_posix()})\n",
    ]
    (RESULTS_DIR / "ml_report.md").write_text("\n".join(md))
    print(f"\n报告：results/ml_report.md，图：{path.relative_to(RESULTS_DIR.parent)}")


def draw(deltas):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from style_charts import INK, INK2, SERIES

    d = deltas.iloc[1:]   # 不画 A 自己
    labels = [k.replace("（", "\n（") for k in d.index]
    fig, ax = plt.subplots(figsize=(9.5, 0.9 * len(d) + 1.6))
    ypos = np.arange(len(d))[::-1]
    vals, err = d["对数损失下降×1000"].to_numpy(), d["±（95%）"].to_numpy()
    ax.barh(ypos, vals, height=0.42, color=SERIES[0], linewidth=0)
    ax.errorbar(vals, ypos, xerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
    pad = 0.015 * (max(vals + err) - min(min(vals - err), 0))
    for yv, v, e in zip(ypos, vals, err):
        ax.text(max(v + e, 0) + pad, yv, f"{v:+.2f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(ypos, labels, fontsize=9.5, color=INK)
    ax.set_xlabel("对数损失比只用 A（实力）时下降多少 ×1000（越大越好；线 = 95% 置信区间，跨过 0 = 不显著）",
                  fontsize=9.5)
    ax.grid(axis="x", color="#e7e7e7", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("在实力之外，每加一组特征，预测准了多少？", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.9, f"逐季滚动验证，{season_str(TEST_SEASONS[0])} ~ {season_str(TEST_SEASONS[-1])} 共 5 个赛季。"
             "补做那一行的提升全部来自赛程。\n阵容那一行用的是实际上场名单（相当于赛前已知伤病），"
             "实时预测靠伤病报告，效果会打点折扣",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = ML_RESULTS / "ablation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
