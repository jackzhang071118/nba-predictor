"""逐回合模拟的校准和回测。

校准（2024-25 赛季），按顺序：
1. pace_sd：每场回合数的随机波动（直接从数据算）
2. rho：效率类指标往联盟平均收缩的程度。目标：实际分差 ≈ 1.0 × 模拟的平均分差
   （检查模拟会不会放大强弱差距：十几项数据各带噪音，相乘可能放大）
3. gamma：整体得分水平（模拟没有单独建模 2+1、罚球篮板等，会偏低一点）
   delta：主场优势（主队命中率 logit +delta，客队 −delta）
4. kappa：比分往"应有的差距"回拉的力度，决定模拟的波动有多大。先看胜率的对数损失，
   对数损失差不多的几个里，再选"80% 区间实际覆盖 80%"最准的
   （加时比例只作参考：真实比赛最后几分钟追平的战术，模拟里没有）

测试（2025-26 赛季，校准时没碰过）：和公式模型、Elo 比，再检查：
- 区间覆盖：模拟说"80% 的可能落在这个范围"，实际是不是 80%
- 波动：模拟认为波动大的比赛，实际误差是不是也更大
- 新信息：模拟和公式模型的分歧（主要来自打法对位），能不能预测公式模型的误差

用法：python src/evaluate_sim.py（需要先跑 evaluate.py，并拉过按月快照：
      python src/fetch_style.py --snapshots 2024 2025）
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

import model_elo as elo
import model_formula as formula
from config import PARAMS_PATH, RESULTS_DIR, TEST_SEASON, season_str
from evaluate import fmt, log_loss, score
from process import load_processed
from ratings import RatingParams, pregame_ratings
from sim_profiles import ProfileBuilder, matchup
from simulator import simulate

VAL_SEASON = TEST_SEASON - 1
SIM_PARAMS_PATH = RESULTS_DIR / "sim_params.json"
KAPPAS = [0.0, 0.03, 0.05, 0.07, 0.1, 0.13]
LL_TIE = 0.002   # 对数损失差距小于这个，视为一样好（模拟次数有限带来的随机误差量级）
N_VAL, N_TEST = 400, 2000


def predicted_pace(df):
    return df.H_PACE * df.A_PACE / df.LG_PACE


def run_season(season, rated, tg, rp, *, kappa, rho, gamma, delta, pace_sd, n, seed=0):
    """模拟一个赛季的每一场（赛前数据）。返回 (分差矩阵 [场 × n], 每场平均总分, 每场加时比例)。"""
    pb = ProfileBuilder(season, tg, rp)
    rows = rated[rated.SEASON == season]
    margins = np.empty((len(rows), n))
    totals, ots = np.empty(len(rows)), np.empty(len(rows))
    for i, g in enumerate(rows.itertuples()):
        team, lg = pb.at(g.GAME_DATE)
        hd = 0.0 if g.NEUTRAL else delta
        home = matchup(team.loc[g.HOME_ID], team.loc[g.AWAY_ID], lg, gamma + hd, rho)
        away = matchup(team.loc[g.AWAY_ID], team.loc[g.HOME_ID], lg, gamma - hd, rho)
        pace = g.H_PACE * g.A_PACE / g.LG_PACE
        r = simulate(home, away, pace, pace_sd, n, kappa, np.random.default_rng(seed + i))  # 同一场用同一组随机数
        margins[i], totals[i], ots[i] = r.margin, (r.home + r.away).mean(), r.overtime.mean()
    return margins, totals, ots


def win_prob(margins):
    return (margins > 0).mean(axis=1)


def slope(pred, actual):
    """实际 ≈ slope × 预测（过原点的最小二乘）。"""
    return float((pred * actual).sum() / (pred * pred).sum())


def main():
    t0 = time.time()
    tg, games = load_processed()
    p = json.loads(PARAMS_PATH.read_text())
    rp, fp, ep = RatingParams(**p["ratings"]), formula.FormulaParams(**p["formula"]), elo.EloParams(**p["elo"])
    rated = pregame_ratings(games, rp)

    val = rated[rated.SEASON == VAL_SEASON]
    y_val, m_val = val.HOME_WIN.to_numpy(), val.MARGIN.to_numpy()
    home_games = (~val.NEUTRAL).to_numpy()
    real_ot = float((val.GAME_MIN > 48).mean())
    run = lambda **kw: run_season(VAL_SEASON, rated, tg, rp, pace_sd=pace_sd, n=N_VAL, **kw)  # noqa: E731
    log = lambda msg: print(f"{msg}  （{time.time() - t0:.0f}s）")  # noqa: E731

    # ---- 1. 回合数波动 ----
    pace_sd = float((val.PACE - predicted_pace(val)).std())
    print(f"校准赛季 {season_str(VAL_SEASON)}，{len(val)} 场。每场回合数波动 pace_sd = {pace_sd:.2f}")

    # ---- 2. rho：让 实际分差 ≈ 1.0 × 模拟分差 ----
    mA, _, _ = run(kappa=0.2, rho=1.0, gamma=0.0, delta=0.0)
    mB, _, _ = run(kappa=0.2, rho=0.8, gamma=0.0, delta=0.0)
    bA, bB = slope(mA.mean(1), m_val), slope(mB.mean(1), m_val)
    rho = 1.0 + (1.0 - bA) * (0.8 - 1.0) / (bB - bA)
    log(f"不收缩时 实际 ≈ {bA:.2f} × 模拟；rho = 0.8 时 {bB:.2f} × 模拟 → rho = {rho:.3f}")

    # ---- 3. 得分水平 gamma 和主场 delta：跑两次，线性插值 ----
    mC, totC, _ = run(kappa=0.2, rho=rho, gamma=0.0, delta=0.0)
    mD, totD, _ = run(kappa=0.2, rho=rho, gamma=0.1, delta=0.1)
    gamma = 0.1 * (val.TOTAL.mean() - totC.mean()) / (totD.mean() - totC.mean())
    marC, marD = mC.mean(1)[home_games].mean(), mD.mean(1)[home_games].mean()
    real_hca = val.MARGIN[~val.NEUTRAL].mean()
    delta = 0.1 * (real_hca - marC) / (marD - marC)
    log(f"未校准：模拟场均总分 {totC.mean():.1f}（实际 {val.TOTAL.mean():.1f}），"
        f"模拟主队净胜 {marC:+.2f}（实际 {real_hca:+.2f}）→ gamma = {gamma:.3f}，delta = {delta:.3f}")

    # ---- 4. kappa：先看对数损失，差不多的里面再挑区间最准的 ----
    grid = []
    for kappa in KAPPAS:
        m, tot, ot = run(kappa=kappa, rho=rho, gamma=gamma, delta=delta)
        lo, hi = np.quantile(m, [0.1, 0.9], axis=1)
        grid.append({"kappa": kappa, "对数损失": log_loss(win_prob(m), y_val),
                     "80%区间覆盖": float(((m_val >= lo) & (m_val <= hi)).mean()),
                     "同实力分差标准差": float(np.median(m.std(1))),
                     "模拟加时比例": ot.mean(), "真实加时比例": real_ot,
                     "实际≈?×模拟": slope(m.mean(1), m_val),
                     "总分偏差": val.TOTAL.mean() - tot.mean()})
        log(f"  kappa {kappa:.2f}：对数损失 {grid[-1]['对数损失']:.4f}，80% 区间覆盖 {grid[-1]['80%区间覆盖']:.1%}，"
            f"分差标准差 {grid[-1]['同实力分差标准差']:.1f}，加时 {ot.mean():.3f}（真实 {real_ot:.3f}）")
    grid = pd.DataFrame(grid)
    # 每场只模拟 N_VAL 次，对数损失本身有零点几个千分点的随机误差。
    # 差距在 LL_TIE 以内的都算"一样好"，在这些里面选 80% 区间覆盖最接近 80% 的
    near = grid[grid.对数损失 <= grid.对数损失.min() + LL_TIE]
    kappa = float(near.loc[(near["80%区间覆盖"] - 0.8).abs().idxmin(), "kappa"])
    print(f"对数损失差距在 {LL_TIE} 以内的 kappa：{', '.join(f'{k:g}' for k in near.kappa)}；"
          f"其中区间覆盖最准的是 kappa = {kappa}\n")

    sim_params = {"kappa": kappa, "rho": rho, "gamma": gamma, "delta": delta, "pace_sd": pace_sd}
    SIM_PARAMS_PATH.write_text(json.dumps(sim_params, indent=2))

    # ---- 5. 测试赛季 ----
    test = rated[rated.SEASON == TEST_SEASON]
    print(f"回测 {season_str(TEST_SEASON)}，{len(test)} 场，每场模拟 {N_TEST} 次 ...")
    m, tot, ot = run_season(TEST_SEASON, rated, tg, rp, kappa=kappa, rho=rho, gamma=gamma, delta=delta,
                            pace_sd=pace_sd, n=N_TEST, seed=10_000)
    y, margin, total = test.HOME_WIN.to_numpy(), test.MARGIN.to_numpy(), test.TOTAL.to_numpy()
    p_sim, sim_margin = win_prob(m), m.mean(1)
    f = formula.predict(test, fp)
    pre, _ = elo.run(games, ep)
    e = elo.predict(pre.loc[test.index], ep)

    table = pd.DataFrame({
        "公式模型": score(f.p_home, y, f.pred_margin, margin, f.pred_total, total),
        "Elo": score(e.p_home, y, e.pred_margin, margin),
        "逐回合模拟": score(p_sim, y, sim_margin, margin, tot, total),
        "模拟 + 公式 取平均": score((p_sim + f.p_home) / 2, y, (sim_margin + f.pred_margin) / 2, margin,
                              (tot + f.pred_total) / 2, total),
    }).T

    cover = {}
    for level in (0.5, 0.8, 0.95):
        lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2], axis=1)
        cover[f"{level:.0%} 区间"] = ((margin >= lo) & (margin <= hi)).mean()

    pred_sd = m.std(axis=1)
    resid = margin - sim_margin
    bucket = pd.qcut(pred_sd, 3, labels=["模拟认为波动小", "中间", "模拟认为波动大"])
    vol = pd.DataFrame({"sd": pred_sd, "r": resid}).groupby(bucket, observed=True).agg(
        场数=("r", "size"), 模拟的标准差=("sd", "mean"), 实际误差的标准差=("r", "std"))

    x = sim_margin - f.pred_margin.to_numpy()
    r_formula = margin - f.pred_margin.to_numpy()
    b = slope(x, r_formula)
    se = np.sqrt(((r_formula - b * x) ** 2).sum() / (len(x) - 1) / (x * x).sum())
    p_info = 2 * t_dist.sf(abs(b / se), len(x) - 1)
    test_ot = float((test.GAME_MIN > 48).mean())

    print(f"\n===== 测试赛季 {season_str(TEST_SEASON)} =====")
    print(fmt(table, pct_cols=["准确率"]).to_string())
    print(f"\n模拟加时比例 {ot.mean():.3f}，真实 {test_ot:.3f}")
    print("\n区间覆盖（应该和区间本身差不多）：" + "，".join(f"{k} 实际覆盖 {v:.1%}" for k, v in cover.items()))
    print("\n===== 模拟认为波动大的比赛，实际误差是不是也更大？ =====")
    print(vol.round(2).to_string())
    print("\n===== 模拟和公式模型的分歧有没有用？ =====")
    print(f"两者预测分差的平均分歧 {np.abs(x).mean():.2f} 分（标准差 {x.std():.2f}）")
    print(f"公式模型的误差 ≈ {b:.2f} × 分歧（±{1.96 * se:.2f}），p = {p_info:.3f}")
    print("  （系数 > 0 且显著 = 模拟里有公式模型没有的有用信息，比如打法对位；≈ 0 = 没有）")

    out = test[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS"]].copy()
    out["模拟_主队胜率"] = p_sim.round(3)
    out["模拟_分差"] = sim_margin.round(1)
    out["模拟_总分"] = tot.round(1)
    out["公式_主队胜率"] = f.p_home.round(3).to_numpy()
    out["公式_分差"] = f.pred_margin.round(1).to_numpy()
    out.to_csv(RESULTS_DIR / "sim_test_predictions.csv", index=False)

    md = [
        "# 逐回合模拟：校准和回测\n",
        f"校准赛季 {season_str(VAL_SEASON)}，测试赛季 {season_str(TEST_SEASON)}（校准时没碰过）。\n",
        "## 校准参数\n",
        f"- 回合数波动 pace_sd = {pace_sd:.2f}",
        f"- 效率收缩 rho = {rho:.3f}（不收缩时 实际 ≈ {bA:.2f} × 模拟分差）",
        f"- 得分水平 gamma = {gamma:.3f}，主场 delta = {delta:.3f}（命中率的 logit 修正）",
        f"- 比分往应有差距回拉 kappa = {kappa}（比应有的多领先 10 分，命中率 logit −kappa）\n",
        fmt(grid, pct_cols=["模拟加时比例", "真实加时比例"], digits=3).to_markdown(index=False),
        "\n\n## 测试赛季成绩\n", fmt(table, pct_cols=["准确率"]).to_markdown(),
        f"\n\n模拟加时比例 {ot.mean():.1%}，真实 {test_ot:.1%}\n",
        "## 区间覆盖\n", pd.Series(cover).map(lambda v: f"{v:.1%}").to_frame("实际覆盖").to_markdown(),
        "\n\n## 波动\n", vol.round(2).to_markdown(),
        "\n\n## 模拟和公式模型的分歧有没有用\n",
        f"公式模型的误差 ≈ {b:.2f} × (模拟分差 − 公式分差)，±{1.96 * se:.2f}，p = {p_info:.3f}\n",
    ]
    (RESULTS_DIR / "sim_report.md").write_text("\n".join(md))
    print(f"\n参数存到 {SIM_PARAMS_PATH.name}，报告存到 sim_report.md（总用时 {time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
