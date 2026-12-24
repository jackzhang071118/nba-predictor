"""逐回合模拟引擎。

一个回合的流程：
1. 失误了吗？失误 → 这个回合 0 分，结束
2. 没失误 → 一次"进攻机会"：
   - 以罚球结束（被犯规）：罚 2 或 3 球，平均 2.27 球（= 1/0.44，把 2+1、技术犯规等都摊进去了）
   - 投篮：按出手分布选区域（篮下 / 油漆区 / 中投 / 底角三分 / 弧顶三分），按该区域命中率决定进没进
3. 投丢了 → 抢到前场板就再来一次进攻机会（还是同一个回合），否则回合结束

两队轮流进攻。每队的回合数 = 预计节奏 + 随机波动；常规时间打平就打加时。

比分自我修正（kappa）：
如果每个回合都完全独立，模拟出来的比分波动会比真实比赛大很多（加时也太少）。
真实比赛里，领先方会放松、换替补，落后方会拼命、改打法，比分有往回拉的趋势。
往哪儿拉？不是往 0 拉，而是往"按实力应有的差距"拉：强队本该领先 8 分，领先 8 分时不修正；
领先 20 分（打得比应有的好 12 分）才往回拉。往 0 拉会把强队的优势也压扁，
而球队效率本来就是从真实比赛（含垃圾时间）算出来的，等于压了两次。
所以：比"应有的差距"每多 10 分，这一方的投篮命中率在 logit 上减 kappa，另一方加 kappa。
kappa 用历史数据拟合（evaluate_sim.py）。

N 场一起算（numpy 向量化），1 万场零点几秒。
"""
from dataclasses import dataclass

import numpy as np

from sim_profiles import FT_EXTRA, ZONE_POINTS, Side, expected_ppp


@dataclass
class SimResult:
    home: np.ndarray
    away: np.ndarray
    overtime: np.ndarray

    @property
    def margin(self):
        return self.home - self.away

    @property
    def p_home(self):
        return float((self.home > self.away).mean())


def _logit(p):
    return np.log(p / (1 - p))


def _possession(side: Side, logit_pct: np.ndarray, active: np.ndarray, shift: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    """所有模拟同时打一个回合。active：哪些模拟里这一方还有这个回合；shift：命中率的 logit 修正。"""
    n = active.size
    pts = np.zeros(n)
    idx = np.nonzero(active & (rng.random(n) >= side.tov))[0]   # 没失误
    cum = np.cumsum(side.share)
    for _ in range(10):                                        # 第一次进攻 + 前场板二次进攻
        k = idx.size
        if k == 0:
            break
        ft = rng.random(k) < side.ftrip
        ft_pts = rng.binomial(2 + (rng.random(k) < FT_EXTRA), side.ftp)
        zone = np.minimum(np.searchsorted(cum, rng.random(k)), len(cum) - 1)
        p = 1 / (1 + np.exp(-(logit_pct[zone] + shift[idx])))
        made = rng.random(k) < p
        pts[idx] += np.where(ft, ft_pts, made * ZONE_POINTS[zone])
        idx = idx[~ft & ~made & (rng.random(k) < side.orb)]
    return pts


def _play_period(home, away, s, n_poss, kappa, rng):
    """s：比分状态 dict（h, a = 实际得分；eh, ea = 按实力"应有"的得分），原地更新。"""
    lh, la = _logit(home.pct), _logit(away.pct)
    ppp_h, ppp_a = expected_ppp(home), expected_ppp(away)
    for j in range(int(n_poss.max())):
        active = n_poss > j
        over = (s["h"] - s["eh"]) - (s["a"] - s["ea"])     # 主队比应有的多领先几分
        s["h"] += _possession(home, lh, active, -kappa * over / 10, rng)
        s["eh"] += active * ppp_h
        over = (s["h"] - s["eh"]) - (s["a"] - s["ea"])
        s["a"] += _possession(away, la, active, kappa * over / 10, rng)
        s["ea"] += active * ppp_a


def simulate(home: Side, away: Side, pace: float, pace_sd: float, n: int = 10_000,
             kappa: float = 0.0, rng: np.random.Generator | None = None) -> SimResult:
    rng = rng or np.random.default_rng()
    s = {k: np.zeros(n) for k in ("h", "a", "eh", "ea")}
    poss = np.clip(np.round(rng.normal(pace, pace_sd, n)), 70, 130).astype(int)
    _play_period(home, away, s, poss, kappa, rng)
    h, a = s["h"], s["a"]

    overtime = np.zeros(n, bool)
    ot_poss = max(1, round(pace * 5 / 48))
    for _ in range(6):
        tied = h == a
        if not tied.any():
            break
        overtime |= tied
        _play_period(home, away, s, np.where(tied, ot_poss, 0), kappa, rng)
    tied = h == a                     # 打了 6 个加时还平（几乎不会发生）：随机给一方 1 分
    coin = rng.random(n) < 0.5
    h[tied & coin] += 1
    a[tied & ~coin] += 1
    return SimResult(h, a, overtime)
