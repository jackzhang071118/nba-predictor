"""对手调整 + 近期加权的球队评分（每 100 回合净胜分）。

ratings.py 的效率是"简单平均"：连续打弱队的球队会被高估，而且赛季第 1 场和昨天那场一样重要。
这里换个算法：
- 对手调整：每场比赛的净胜分（每 100 回合）= 主队评分 − 客队评分 + 主场优势 + 随机波动，
  所有球队一起解（加权最小二乘），打了强队输一点不扣多少分，打弱队赢了也不加多少分
- 近期加权：权重 = 0.5 ^ (距今天数 / 半衰期)
- 赛季初：往"上赛季评分 × shrink"收缩，强度相当于 prior_games 场比赛（和 ratings.py 一个思路）

不偷看未来：算某一天的评分只用这一天之前打完的比赛。

用法：python src/adjusted.py --tune   # 用 2016-17 ~ 2020-21 选半衰期、先验强度、收缩（不碰测试赛季）
"""
import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from config import PARAMS_PATH, PROCESSED_DIR
from process import load_processed

ADJ_PATH = PROCESSED_DIR / "adjusted_ratings.csv"
HCA100 = 2.3          # 主场优势（每 100 回合），和公式模型的 2.26 分差不多


@dataclass
class AdjParams:
    half_life: float = 30.0    # 天；越小越看重最近的比赛
    prior_games: float = 10.0  # 先验相当于几场比赛
    shrink: float = 0.6        # 上赛季评分保留多少


def _solve(idx_h, idx_a, y, w, prior, lam, n):
    """加权最小二乘 + 往 prior 收缩：min Σw(y − r_h + r_a)² + lam Σ(r − prior)²。"""
    A = lam * np.eye(n)
    b = lam * prior.copy()
    np.add.at(A, (idx_h, idx_h), w)
    np.add.at(A, (idx_a, idx_a), w)
    np.add.at(A, (idx_h, idx_a), -w)
    np.add.at(A, (idx_a, idx_h), -w)
    np.add.at(b, idx_h, w * y)
    np.add.at(b, idx_a, -w * y)
    return np.linalg.solve(A, b)


def run(games: pd.DataFrame, params: AdjParams, asof=None):
    """返回 (H_ADJ, A_ADJ, final)：每场比赛两队的赛前评分；final = 最后一个赛季"截至 asof"每队的评分
    （asof 默认是最后一场比赛那天；预测时传今天，让比赛远近按今天算）。"""
    teams = np.sort(pd.unique(games[["HOME_ID", "AWAY_ID"]].to_numpy().ravel()))
    pos = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    prev = np.zeros(n)
    out_h = pd.Series(np.nan, index=games.index)
    out_a = pd.Series(np.nan, index=games.index)
    seasons = sorted(games.SEASON.unique())
    for season in seasons:
        sg = games[games.SEASON == season]
        prior = params.shrink * prev
        ih = sg.HOME_ID.map(pos).to_numpy()
        ia = sg.AWAY_ID.map(pos).to_numpy()
        y = (100 * sg.MARGIN / sg.POSS).to_numpy() - np.where(sg.NEUTRAL.to_numpy(), 0.0, HCA100)
        days = sg.GAME_DATE.to_numpy()
        r = prior.copy()
        for d in np.unique(days):
            done = days < d
            if done.any():
                w = 0.5 ** ((d - days[done]) / np.timedelta64(1, "D") / params.half_life)
                r = _solve(ih[done], ia[done], y[done], w, prior, params.prior_games, n)
            today = days == d
            out_h[sg.index[today]] = r[ih[today]]
            out_a[sg.index[today]] = r[ia[today]]
        # 赛季结束（最后一个赛季：截至 asof）的评分，所有比赛都算进去
        end = pd.Timestamp(asof).to_datetime64() if (asof is not None and season == seasons[-1]) else days.max()
        w = 0.5 ** ((end - days) / np.timedelta64(1, "D") / params.half_life)
        prev = _solve(ih, ia, y, w, prior, params.prior_games, n)
    return out_h, out_a, dict(zip(teams, prev))


def current_ratings(games: pd.DataFrame, params: AdjParams, date) -> dict:
    """预测用：date 这天开打前，每队的评分。"""
    return run(games, params, asof=date)[2]


def load_params() -> AdjParams:
    p = json.loads(PARAMS_PATH.read_text())
    return AdjParams(**p["adjusted"]) if "adjusted" in p else AdjParams()


def build(games=None, params=None) -> pd.DataFrame:
    if games is None:
        _, games = load_processed()
    h, a, _ = run(games, params or load_params())
    df = pd.DataFrame({"GAME_ID": games.GAME_ID, "H_ADJ": h, "A_ADJ": a})
    df.to_csv(ADJ_PATH, index=False)
    return df


def tune():
    """用 2016-17 ~ 2020-21：在"实力 + 赛程 + 阵容"之外加上这个评分，哪组参数让分差预测最准。"""
    from features import load_features
    _, games = load_processed()
    games = games[games.SEASON <= 2020]
    f = load_features()
    f = f[f.SEASON <= 2020].merge(games[["GAME_ID"]].reset_index(), on="GAME_ID")
    base = ["formula_margin", "elo_diff", "home", "rest_h", "rest_a", "b2b_h", "b2b_a", "lineup_adj"]
    y = f.MARGIN.to_numpy()

    def rmse(extra):
        X = np.column_stack([np.ones(len(f)), f[base].to_numpy()] + ([extra] if extra is not None else []))
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.sqrt(np.mean((y - X @ coef) ** 2)))

    print(f"  不加：分差 RMSE {rmse(None):.4f}")
    results = []
    for hl in (10, 20, 40, 80, 1e6):
        for pg in (5, 10, 20):
            for sh in (0.4, 0.6, 0.8):
                p = AdjParams(hl, pg, sh)
                h, a, _ = run(games, p)
                x = (h - a).reindex(f["index"]).to_numpy()
                results.append((rmse(x), p))
        best = min(r for r in results if r[1].half_life == hl)
        print(f"  半衰期 {'不衰减' if hl > 1e5 else f'{hl:.0f} 天'}：最好 {best[0]:.4f}"
              f"（先验 {best[1].prior_games:.0f} 场，收缩 {best[1].shrink}）")
    best = min(results, key=lambda r: r[0])
    p = json.loads(PARAMS_PATH.read_text())
    p["adjusted"] = asdict(best[1])
    PARAMS_PATH.write_text(json.dumps(p, indent=2))
    print(f"选定：{best[1]}，RMSE {best[0]:.4f}（存到 params.json）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    if args.tune:
        tune()
    df = build()
    print(f"{len(df)} 场比赛的赛前对手调整评分已保存：{ADJ_PATH.name}")
