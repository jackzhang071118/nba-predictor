"""方法 A：回合数 × 每回合得分。

    预计回合数 = 主队节奏 × 客队节奏 / 联盟节奏
    主队效率   = 主队进攻效率 × 客队防守效率 / 联盟效率
    客队效率   = 客队进攻效率 × 主队防守效率 / 联盟效率
    原始比分   = 预计回合数 × 效率 / 100

然后用训练赛季的数据拟合几个修正参数：
    预测分差 = slope × 原始分差 + 主场优势       （中立场不加主场优势）
    预测总分 = 原始总分 + total_bias            （加时赛会让总分偏高一点）
    胜率     = Φ(预测分差 / sigma)              （sigma = 历史上"实际 − 预测"分差的标准差）
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class FormulaParams:
    slope: float = 1.0
    hca: float = 2.0
    total_bias: float = 0.0
    sigma: float = 12.0


def raw_scores(df: pd.DataFrame):
    pace = df.H_PACE * df.A_PACE / df.LG_PACE
    h_eff = df.H_ORTG * df.A_DRTG / df.LG_ORTG
    a_eff = df.A_ORTG * df.H_DRTG / df.LG_ORTG
    return pace, pace * h_eff / 100, pace * a_eff / 100


def fit(train: pd.DataFrame) -> FormulaParams:
    _, h, a = raw_scores(train)
    raw_margin = (h - a).to_numpy()
    home = (~train.NEUTRAL).to_numpy().astype(float)
    # 最小二乘：实际分差 ≈ slope × 原始分差 + hca × 是否有主场
    X = np.column_stack([raw_margin, home])
    (slope, hca), *_ = np.linalg.lstsq(X, train.MARGIN.to_numpy(), rcond=None)
    resid = train.MARGIN.to_numpy() - X @ np.array([slope, hca])
    total_bias = float((train.TOTAL - (h + a)).mean())
    return FormulaParams(float(slope), float(hca), total_bias, float(resid.std()))


def predict(df: pd.DataFrame, p: FormulaParams) -> pd.DataFrame:
    pace, h, a = raw_scores(df)
    hca = np.where(df.NEUTRAL, 0.0, p.hca)
    margin = p.slope * (h - a) + hca
    total = h + a + p.total_bias
    return pd.DataFrame({
        "pred_pace": pace,
        "pred_home_pts": (total + margin) / 2,
        "pred_away_pts": (total - margin) / 2,
        "pred_margin": margin,
        "pred_total": total,
        "p_home": norm.cdf(margin / p.sigma),
    }, index=df.index)


def to_dict(p: FormulaParams) -> dict:
    return asdict(p)
