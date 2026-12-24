"""Elo 评分（参考 FiveThirtyEight 的 NBA Elo 做法）。

- 每队起始 1500 分
- 赛前胜率：P(主队赢) = 1 / (1 + 10^(−(主队Elo + 主场加成 − 客队Elo) / 400))
- 赛后更新：变化量 = K × 胜负系数 × (实际结果 − 赛前胜率)
  赢得越多，变化越大；但强队大胜弱队打个折扣（避免强队分数越滚越高）
- 新赛季开始时，每队往 1505 回归 25%（球队会变）
- 预测分差 = Elo 差 / elo_per_point（用训练数据拟合，大约 28 Elo 分 ≈ 1 分）
"""
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class EloParams:
    k: float = 20.0
    hca: float = 100.0         # 主场加成（Elo 分）
    carryover: float = 0.75    # 新赛季保留多少
    mean: float = 1505.0
    elo_per_point: float = 28.0


def run(games: pd.DataFrame, p: EloParams):
    """按时间顺序跑一遍所有比赛。返回 (每场赛前数据, 跑完后每队的 Elo)。"""
    elo: dict = {}
    season = None
    rows = []
    for g in games.sort_values(["GAME_DATE", "GAME_ID"]).itertuples():
        if g.SEASON != season:
            season = g.SEASON
            elo = {t: p.carryover * r + (1 - p.carryover) * p.mean for t, r in elo.items()}
        eh, ea = elo.get(g.HOME_ID, 1500.0), elo.get(g.AWAY_ID, 1500.0)
        diff = eh - ea + (0.0 if g.NEUTRAL else p.hca)
        prob = 1 / (1 + 10 ** (-diff / 400))
        rows.append((g.Index, eh, ea, diff, prob))

        # 赛后更新
        home_won = g.MARGIN > 0
        winner_diff = diff if home_won else -diff
        mov_mult = (abs(g.MARGIN) + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
        delta = p.k * mov_mult * (float(home_won) - prob)
        elo[g.HOME_ID] = eh + delta
        elo[g.AWAY_ID] = ea - delta

    out = pd.DataFrame(rows, columns=["idx", "H_ELO", "A_ELO", "ELO_DIFF", "p_home"]).set_index("idx")
    return out.reindex(games.index), elo


def fit_points(pre: pd.DataFrame, margin: pd.Series) -> float:
    """拟合 Elo 差和分差的换算比例（过原点的最小二乘）。"""
    x = pre.ELO_DIFF.to_numpy()
    slope = float((x * margin.to_numpy()).sum() / (x * x).sum())  # 每 1 Elo 分 ≈ slope 分
    return 1 / slope


def predict(pre: pd.DataFrame, p: EloParams) -> pd.DataFrame:
    return pd.DataFrame({
        "pred_margin": pre.ELO_DIFF / p.elo_per_point,
        "p_home": pre.p_home,
    }, index=pre.index)


def to_dict(p: EloParams) -> dict:
    return asdict(p)
