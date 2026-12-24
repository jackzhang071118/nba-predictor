"""初步检验：打法对位到底有没有影响？

思路：公式模型已经考虑了两队的整体实力（进攻效率、防守效率、节奏、主场）。
如果打法对位真的重要，那么"A 类球队打 B 类球队"时，A 应该系统性地
比模型预测的打得更好（或更差）。所以看的是残差：实际分差 − 预测分差。

检验三件事：
1. 对位矩阵：每一对打法类型之间，残差平均是多少，是不是明显不为 0
2. 整体检验：所有对位加起来，是否比"纯随机"更不均匀（卡方检验）
3. 三分和波动：两队三分投得越多，比分是不是越难预测（残差的标准差更大）

用法：python src/style_matchups.py（需要先跑 evaluate.py 和 style.py）
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2, levene

import model_formula as formula
from config import CURRENT_SEASON, PARAMS_PATH
from process import load_processed
from ratings import RatingParams, pregame_ratings
from style import STYLE_FIRST_SEASON, STYLE_RESULTS, load_styles


def game_residuals():
    _, games = load_processed()
    p = json.loads(PARAMS_PATH.read_text())
    rated = pregame_ratings(games, RatingParams(**p["ratings"]))
    pred = formula.predict(rated, formula.FormulaParams(**p["formula"]))
    g = rated.assign(RESID=rated.MARGIN - pred.pred_margin)
    g = g[(g.SEASON >= STYLE_FIRST_SEASON) & (g.SEASON < CURRENT_SEASON)]

    styles, info = load_styles()
    s = styles[["CLUSTER", "STYLE", "Z_FG3A_RATE"]]
    g = g.join(s.add_prefix("H_"), on=["SEASON", "HOME_ID"]).join(s.add_prefix("A_"), on=["SEASON", "AWAY_ID"])
    return g, info


def matchup_matrix(g, k):
    """M[x, y]：x 类球队打 y 类球队时，x 比预测多赢几分（从 x 的角度）。"""
    # 每场比赛从两边各看一次：主队角度 +残差，客队角度 −残差
    long = pd.concat([
        pd.DataFrame({"me": g.H_CLUSTER, "opp": g.A_CLUSTER, "r": g.RESID}),
        pd.DataFrame({"me": g.A_CLUSTER, "opp": g.H_CLUSTER, "r": -g.RESID}),
    ])
    stats = long.groupby(["me", "opp"]).r.agg(["mean", "std", "size"])
    mean = stats["mean"].unstack().reindex(index=range(k), columns=range(k))
    n = stats["size"].unstack().reindex(index=range(k), columns=range(k))
    se = (stats["std"] / np.sqrt(stats["size"])).unstack().reindex(index=range(k), columns=range(k))
    return mean, n, se


def main():
    g, info = game_residuals()
    k = info["k"]
    names = [c["name"] for c in info["clusters"]]
    print(f"{len(g)} 场比赛（2015-16 ~ 2025-26），残差标准差 {g.RESID.std():.2f} 分\n")

    # ---- 1. 对位矩阵 ----
    mean, n, se = matchup_matrix(g, k)
    z = mean / se
    show = mean.copy().astype(object)
    for i in range(k):
        for j in range(k):
            if i == j:
                show.iloc[i, j] = "—"
            else:
                mark = " *" if abs(z.iloc[i, j]) >= 1.96 else ""
                show.iloc[i, j] = f"{mean.iloc[i, j]:+.2f}{mark}"
    show.index = names
    show.columns = [nm.replace("型", "") for nm in names]
    print("===== 对位矩阵：行 = 我方类型，列 = 对手类型，数字 = 比预测多赢几分 =====")
    print(show.to_string())
    print("（* = 单看这一格，在 5% 水平上显著；同类对同类恒为 0，不算）")

    # ---- 2. 整体检验 ----
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    stat = sum(z.iloc[i, j] ** 2 for i, j in pairs)
    pval = chi2.sf(stat, df=len(pairs))
    n_sig = sum(abs(z.iloc[i, j]) >= 1.96 for i, j in pairs)
    biggest = max(pairs, key=lambda ij: abs(mean.iloc[ij]))
    i, j = biggest
    print(f"\n{len(pairs)} 组不同类型的对位里，{n_sig} 组单独看显著（纯随机时平均也会有 {0.05 * len(pairs):.2f} 组）")
    print(f"整体卡方检验：χ² = {stat:.1f}，自由度 {len(pairs)}，p = {pval:.3f}")
    print(f"最大的一组：{names[i]} 对 {names[j]}，{mean.iloc[i, j]:+.2f} 分（{int(n.iloc[i, j])} 场，"
          f"±{1.96 * se.iloc[i, j]:.2f}）")

    # 区分"类型本身被低估/高估"（对谁都一样）和"真正的对位效应"（只对某些对手）
    cross = g[g.H_CLUSTER != g.A_CLUSTER]
    long = pd.concat([pd.DataFrame({"c": cross.H_CLUSTER, "r": cross.RESID}),
                      pd.DataFrame({"c": cross.A_CLUSTER, "r": -cross.RESID})])
    main_eff = long.groupby("c").r.agg(["mean", "std", "size"])
    main_eff["±"] = 1.96 * main_eff["std"] / np.sqrt(main_eff["size"])
    main_eff.index = names
    print("\n===== 类型本身：对其他所有类型平均比预测多赢几分 =====")
    for nm, r in main_eff.iterrows():
        sig = " *" if abs(r["mean"]) > r["±"] else ""
        print(f"  {nm:<14} {r['mean']:+.2f} ± {r['±']:.2f}{sig}")

    # 去掉类型本身的效应后，剩下的才是纯对位效应
    eff = dict(zip(range(k), main_eff["mean"]))
    pure = sum(((mean.iloc[i, j] - (eff[i] - eff[j])) / se.iloc[i, j]) ** 2 for i, j in pairs)
    df_pure = len(pairs) - (k - 1)
    p_pure = chi2.sf(pure, df=df_pure)
    print(f"去掉类型本身的效应后，纯对位效应的卡方检验：χ² = {pure:.1f}，自由度 {df_pure}，p = {p_pure:.3f}")

    # ---- 3. 三分和波动 ----
    g["FG3_BOTH"] = g.H_Z_FG3A_RATE + g.A_Z_FG3A_RATE
    g["组"] = pd.qcut(g.FG3_BOTH, 3, labels=["两队三分都少", "中间", "两队三分都多"])
    var = g.groupby("组", observed=True).agg(场数=("RESID", "size"), 残差标准差=("RESID", "std"),
                                             平均总分=("TOTAL", "mean"))
    groups = [x.RESID.to_numpy() for _, x in g.groupby("组", observed=True)]
    lev = levene(*groups)
    print("\n===== 三分投得越多，比分越难预测吗？（按两队三分出手占比之和分三组） =====")
    print(var.round(2).to_string())
    print(f"方差齐性检验（Levene）：p = {lev.pvalue:.3f}")

    # ---- 保存 ----
    md = [
        "# 打法对位检验\n",
        f"{len(g)} 场比赛（2015-16 ~ 2025-26）。残差 = 实际分差 − 公式模型预测分差（已经考虑了两队实力和主场）。\n",
        "## 对位矩阵（行 = 我方，列 = 对手，比预测多赢几分；* = 单格显著）\n",
        show.to_markdown(),
        f"\n\n- {len(pairs)} 组对位里 {n_sig} 组单独显著（纯随机时平均 {0.05 * len(pairs):.2f} 组）",
        f"- 整体卡方检验：χ² = {stat:.1f}，自由度 {len(pairs)}，p = {pval:.3f}\n",
        "## 类型本身（对其他所有类型平均比预测多赢几分）\n",
        main_eff[["mean", "±", "size"]].rename(columns={"mean": "平均", "size": "场次"}).round(2).to_markdown(),
        f"\n\n去掉类型本身的效应后，纯对位效应：χ² = {pure:.1f}，自由度 {df_pure}，p = {p_pure:.3f}\n",
        "## 三分和波动\n", var.round(2).to_markdown(),
        f"\n\nLevene 检验 p = {lev.pvalue:.3f}\n",
        "## 注意\n",
        "打法类型用的是整季数据，包含了这场比赛之后的比赛。打法标签不直接包含输赢，"
        "所以影响不大，但严格的检验要用赛前数据（第五阶段做）。\n",
    ]
    (STYLE_RESULTS / "matchups.md").write_text("\n".join(md))
    (STYLE_RESULTS / "matchups.json").write_text(json.dumps({
        "names": names,
        "mean": mean.round(3).fillna(0).values.tolist(),
        "ci": (1.96 * se).round(3).fillna(0).values.tolist(),
        "n": n.fillna(0).astype(int).values.tolist(),
        "type_effect": main_eff["mean"].round(3).tolist(),
        "type_effect_ci": main_eff["±"].round(3).tolist(),
        "p_overall": pval, "p_pure_matchup": p_pure,
    }, ensure_ascii=False, indent=2))
    print(f"\n已保存 results/style/matchups.md")


if __name__ == "__main__":
    main()
