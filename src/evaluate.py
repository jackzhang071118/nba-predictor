"""训练 + 评估。

1. 只用训练赛季（2015-16 ~ 2024-25）调参数
2. 在测试赛季（2025-26，模型从没见过）上打分，和简单基准比
3. 参数存到 results/params.json，报告存到 results/report.md，给 predict.py 用

用法：python src/evaluate.py
"""
import itertools
import json

import numpy as np
import pandas as pd

import model_elo as elo
import model_formula as formula
from config import PARAMS_PATH, RESULTS_DIR, TEST_SEASON, TRAIN_SEASONS, season_str
from process import load_processed
from ratings import RatingParams, pregame_ratings


# ---------------- 评分指标 ----------------
def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score(p, y, pred_margin=None, margin=None, pred_total=None, total=None):
    """准确率：猜对胜负的比例。Brier：(预测概率 − 实际结果)² 的平均，越小越好，瞎猜 50% 是 0.25。"""
    p, y = np.asarray(p), np.asarray(y)
    d = {
        "准确率": ((p >= 0.5) == (y == 1)).mean(),
        "Brier": ((p - y) ** 2).mean(),
        "对数损失": log_loss(p, y),
    }
    d["分差误差"] = np.abs(np.asarray(pred_margin) - margin).mean() if pred_margin is not None else np.nan
    d["总分误差"] = np.abs(np.asarray(pred_total) - total).mean() if pred_total is not None else np.nan
    return d


# ---------------- 调参 ----------------
def tune_ratings(games, train_mask):
    """先验强度和收缩比例：选让训练赛季分差误差（平方）最小的组合。"""
    best = None
    for n_prior, shrink in itertools.product([5, 10, 15, 20, 30], [0.4, 0.5, 0.6, 0.7, 0.8]):
        rp = RatingParams(n_prior=n_prior, shrink=shrink)
        train = pregame_ratings(games, rp)[train_mask]
        fp = formula.fit(train)
        mse = ((train.MARGIN - formula.predict(train, fp).pred_margin) ** 2).mean()
        if best is None or mse < best[0]:
            best = (mse, rp)
    return best[1]


def tune_elo(games, train_mask):
    best = None
    for k, hca in itertools.product([8, 10, 12, 15, 20, 25], [25, 40, 50, 60, 75, 100]):
        ep = elo.EloParams(k=k, hca=hca)
        pre, _ = elo.run(games, ep)
        ll = log_loss(pre.p_home[train_mask], games.HOME_WIN[train_mask])
        if best is None or ll < best[0]:
            best = (ll, ep)
    return best[1]


# ---------------- 报告用的表 ----------------
def calibration(p, y, n_min=20):
    """预测 70% 的比赛，热门方是不是真的赢了大约 70%？按热门方的胜率分组。"""
    fav_p = np.maximum(p, 1 - p)
    fav_won = np.where(p >= 0.5, y, 1 - y)
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    labels = ["50–60%", "60–70%", "70–80%", "80–90%", "90%+"]
    df = pd.DataFrame({"组": pd.cut(fav_p, bins, labels=labels, include_lowest=True), "p": fav_p, "w": fav_won})
    t = df.groupby("组", observed=True).agg(场数=("p", "size"), 预测胜率=("p", "mean"), 实际胜率=("w", "mean"))
    return t[t.场数 >= n_min]


def fmt(df, pct_cols=(), digits=3):
    df = df.copy()
    for c in df.columns:
        if c in pct_cols:
            df[c] = df[c].map(lambda v: f"{v:.1%}")
        elif df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{v:.{digits}f}")
    return df


def main():
    tg, games = load_processed()
    train_mask = games.SEASON.isin(TRAIN_SEASONS)
    test_mask = games.SEASON == TEST_SEASON
    print(f"训练：{season_str(TRAIN_SEASONS[0])} ~ {season_str(TRAIN_SEASONS[-1])}，{train_mask.sum()} 场")
    print(f"测试：{season_str(TEST_SEASON)}，{test_mask.sum()} 场\n")

    print("调赛前评分的参数 ...")
    rp = tune_ratings(games, train_mask)
    rated = pregame_ratings(games, rp)
    fp = formula.fit(rated[train_mask])
    print(f"选定：先验 {rp.n_prior} 场，保留上季 {rp.shrink:.0%}")
    print(f"公式模型：slope {fp.slope:.3f}，主场优势 {fp.hca:.2f} 分，总分修正 {fp.total_bias:+.2f}，sigma {fp.sigma:.2f}\n")

    print("调 Elo 参数 ...")
    ep = tune_elo(games, train_mask)
    pre, _ = elo.run(games, ep)
    ep.elo_per_point = elo.fit_points(pre[train_mask], games.MARGIN[train_mask])
    print(f"选定：K={ep.k:g}，主场 {ep.hca:g} Elo 分，{ep.elo_per_point:.1f} Elo 分 ≈ 1 分\n")

    # ---- 所有模型的预测 ----
    f_pred = formula.predict(rated, fp)
    e_pred = elo.predict(pre, ep)
    home_rate = games.HOME_WIN[train_mask & ~games.NEUTRAL].mean()
    base_hca = games.MARGIN[train_mask & ~games.NEUTRAL].mean()
    lg_total = 2 * rated.LG_PACE * rated.LG_ORTG / 100 + fp.total_bias
    models = {
        "永远猜主队赢（基准）": (np.where(games.NEUTRAL, 0.5, home_rate),
                         np.where(games.NEUTRAL, 0.0, base_hca), lg_total),
        "Elo": (e_pred.p_home, e_pred.pred_margin, None),
        "公式模型（方法 A）": (f_pred.p_home, f_pred.pred_margin, f_pred.pred_total),
        "Elo + 公式 取平均": ((e_pred.p_home + f_pred.p_home) / 2,
                         (e_pred.pred_margin + f_pred.pred_margin) / 2, f_pred.pred_total),
    }

    def table(mask):
        y, m, t = games.HOME_WIN[mask], games.MARGIN[mask], games.TOTAL[mask]
        rows = {}
        for name, (p, pm, pt) in models.items():
            p = pd.Series(p, index=games.index)[mask]
            pm = pd.Series(pm, index=games.index)[mask]
            pt = None if pt is None else pd.Series(pt, index=games.index)[mask]
            rows[name] = score(p, y, pm, m, pt, t)
        return pd.DataFrame(rows).T

    test_table = table(test_mask)

    per_season = pd.DataFrame({
        season_str(s): {name: r["准确率"] for name, r in table(games.SEASON == s).iterrows()}
        for s in TRAIN_SEASONS + [TEST_SEASON]
    }).T
    per_season.insert(0, "主场胜率", [games.HOME_WIN[(games.SEASON == s) & ~games.NEUTRAL].mean()
                                  for s in TRAIN_SEASONS + [TEST_SEASON]])

    t = rated[test_mask]
    tp = f_pred.p_home[test_mask]
    calib = calibration(tp.to_numpy(), t.HOME_WIN.to_numpy())

    gp = np.minimum(t.H_GP, t.A_GP)
    phase = pd.cut(gp, [-1, 9, 29, 200], labels=["前 10 场", "第 11–30 场", "30 场以后"])
    by_phase = pd.DataFrame({
        "场数": t.groupby(phase, observed=True).size(),
        "公式准确率": ((tp >= 0.5) == (t.HOME_WIN == 1)).groupby(phase, observed=True).mean(),
        "分差误差": (t.MARGIN - f_pred.pred_margin[test_mask]).abs().groupby(phase, observed=True).mean(),
    })

    # ---- 输出 ----
    print(f"===== 测试赛季 {season_str(TEST_SEASON)} =====")
    print(fmt(test_table, pct_cols=["准确率"]).to_string())
    print("\n===== 每个赛季的猜胜负准确率 =====")
    print(fmt(per_season, pct_cols=list(per_season.columns)).to_string())
    print("\n===== 校准：公式模型说的胜率准不准（测试赛季） =====")
    print(fmt(calib, pct_cols=["预测胜率", "实际胜率"]).to_string())
    print("\n===== 赛季不同阶段（测试赛季，按两队中打得少的那队算） =====")
    print(fmt(by_phase, pct_cols=["公式准确率"], digits=2).to_string())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps({
        "ratings": vars(rp), "formula": formula.to_dict(fp), "elo": elo.to_dict(ep),
    }, indent=2, ensure_ascii=False))

    out = rated[test_mask][["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS"]].copy()
    out["预测主队得分"] = f_pred.pred_home_pts[test_mask].round(1)
    out["预测客队得分"] = f_pred.pred_away_pts[test_mask].round(1)
    out["公式_主队胜率"] = f_pred.p_home[test_mask].round(3)
    out["Elo_主队胜率"] = e_pred.p_home[test_mask].round(3)
    out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    report = [
        f"# 评估报告\n",
        f"- 训练赛季：{season_str(TRAIN_SEASONS[0])} ~ {season_str(TRAIN_SEASONS[-1])}（{train_mask.sum()} 场）",
        f"- 测试赛季：{season_str(TEST_SEASON)}（{test_mask.sum()} 场，调参时完全没用到）",
        f"- 赛前评分：先验 {rp.n_prior} 场，保留上季效率差 {rp.shrink:.0%}",
        f"- 公式模型：主场优势 {fp.hca:.2f} 分，slope {fp.slope:.3f}，sigma {fp.sigma:.2f}",
        f"- Elo：K={ep.k:g}，主场 {ep.hca:g} Elo 分，{ep.elo_per_point:.1f} Elo 分 ≈ 1 分\n",
        f"## 测试赛季成绩\n", fmt(test_table, pct_cols=["准确率"]).to_markdown(),
        "\n准确率越高越好；Brier、对数损失、分差误差、总分误差越低越好。\n",
        "## 每个赛季的猜胜负准确率\n", fmt(per_season, pct_cols=list(per_season.columns)).to_markdown(),
        "\n训练赛季的参数是在这些赛季上拟合的，数字会略偏乐观；最后一行是真正的测试。\n",
        "## 校准（公式模型，测试赛季）\n", fmt(calib, pct_cols=["预测胜率", "实际胜率"]).to_markdown(),
        "\n## 赛季不同阶段（测试赛季）\n", fmt(by_phase, pct_cols=["公式准确率"], digits=2).to_markdown(),
    ]
    (RESULTS_DIR / "report.md").write_text("\n".join(report) + "\n")
    print(f"\n参数、报告和测试赛季逐场预测已保存到 {RESULTS_DIR}")


if __name__ == "__main__":
    main()
