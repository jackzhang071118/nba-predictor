"""逐回合模拟用的球队档案：每队进攻端和防守端的各项比率。

进攻端（自己打）和防守端（对手打这队时）各有：
- 失误率（每回合）
- 罚球回合占比：多少次"进攻机会"以罚球结束（0.44 × 罚球数 ≈ 罚球回合数）
- 前场板率
- 5 个区域的出手分布：篮下 / 油漆区 / 中投 / 底角三分 / 弧顶三分
- 5 个区域的命中率
进攻端还有罚球命中率（防守管不了这个）。

不偷看未来：
- 失误、罚球、篮板来自比赛记录，只用这一天之前的比赛
- 区域数据来自按月快照，只用这一天之前最近的一次快照
- 赛季初样本少：上赛季的数据（往联盟平均收缩一些）当先验，和 ratings.py 同样的做法

两队一碰面怎么算（matchup）：
- 概率类（失误、命中率……）用 log5：两队都比联盟好，结果就更好
    odds(结果) = odds(进攻方) × odds(防守方) / odds(联盟)
- 出手分布：进攻方的分布 × 防守方"放出来"的分布 / 联盟分布，再归一化
  例如三分队碰上放三分的防守，三分出手会更多——打法对位就体现在这里
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import RAW_DIR, season_str
from ratings import RatingParams

STYLE_RAW = RAW_DIR / "style"
SNAPSHOT_DIR = STYLE_RAW / "snapshots"

ZONES = ["RA", "PAINT", "MID", "C3", "ATB3"]
ZONE_NAMES = {"RA": "篮下", "PAINT": "油漆区", "MID": "中投", "C3": "底角三分", "ATB3": "弧顶三分"}
ZONE_POINTS = np.array([2, 2, 2, 3, 3])
FT_EXTRA = 1 / 0.44 - 2   # 罚球回合里"多罚一球"的概率，让平均每次罚 2.27 球
BOX_COLS = ["POSS", "TOV", "FGA", "FTA", "FTM", "OREB", "DREB", "OPP_TOV", "OPP_FGA", "OPP_FTA",
            "OPP_OREB", "OPP_DREB"]


@dataclass
class Side:
    """一方进攻时（已经考虑了对手防守）的各项概率。"""
    tov: float
    ftrip: float
    ftp: float
    orb: float
    share: np.ndarray   # 5 个区域的出手分布
    pct: np.ndarray     # 5 个区域的命中率


# ---------------- 比率 = 分子 / 分母 ----------------
def _box_terms(c: pd.DataFrame) -> dict:
    return {
        "off_tov": (c.TOV, c.POSS),
        "off_ftrip": (0.44 * c.FTA, c.FGA + 0.44 * c.FTA),
        "off_ftp": (c.FTM, c.FTA),
        "off_orb": (c.OREB, c.OREB + c.OPP_DREB),
        "def_tov": (c.OPP_TOV, c.POSS),
        "def_ftrip": (0.44 * c.OPP_FTA, c.OPP_FGA + 0.44 * c.OPP_FTA),
        "def_orb": (c.OPP_OREB, c.OPP_OREB + c.DREB),
    }


def _zone_terms(s: pd.DataFrame) -> dict:
    out = {}
    for side, pre in (("off", ""), ("def", "OPP_")):
        fga = {z: s[f"{pre}{z}_FGA"].astype(float) for z in ZONES}
        fgm = {z: s[f"{pre}{z}_FGM"].astype(float) for z in ZONES}
        fga["ATB3"] = fga["ATB3"] + s[f"{pre}BACK_FGA"]   # 后场超远出手并进弧顶三分
        fgm["ATB3"] = fgm["ATB3"] + s[f"{pre}BACK_FGM"]
        total = sum(fga.values())
        for z in ZONES:
            out[f"{side}_share_{z}"] = (fga[z], total)
            out[f"{side}_pct_{z}"] = (fgm[z], fga[z])
    return out


def _terms_to_frames(terms: dict):
    num = pd.DataFrame({k: v[0] for k, v in terms.items()})
    den = pd.DataFrame({k: v[1] for k, v in terms.items()})
    return num, den


def _read_shots(path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("TEAM_ID").drop(columns="TEAM_NAME")


class ProfileBuilder:
    """给定一个赛季，算出任意一天开打前每队的档案。"""

    def __init__(self, season: int, team_games: pd.DataFrame, rp: RatingParams, live: bool = False):
        """live=True：进行中的赛季，用最新的整季文件当作"截至现在"的快照（预测接下来的比赛用）。
        live=False：回测，只用按月快照。"""
        self.season, self.rp = season, rp
        prev = season - 1
        tg_prev = team_games[team_games.SEASON == prev]
        self.tg = team_games[team_games.SEASON == season]

        # ---- 先验：上赛季整季 ----
        box_prev = tg_prev.groupby("TEAM_ID")[BOX_COLS].sum()
        shots_prev = _read_shots(STYLE_RAW / f"shots_{season_str(prev)}.csv")
        num, den = self._counts(box_prev, shots_prev)
        lg_rate = num.sum() / den.sum()
        team_rate = num / den
        # 往联盟平均收缩；出手分布是线性组合，收缩后加起来仍然是 1
        self.prior = lg_rate + rp.shrink * (team_rate - lg_rate)
        self.prior_lg = lg_rate
        self.den_per_game = den.sum() / len(tg_prev)   # 每队每场大约多少"分母"

        # ---- 本赛季的区域快照 ----
        self.snapshots = []
        for path in sorted(SNAPSHOT_DIR.glob(f"shots_{season_str(season)}_*.csv")):
            snap = _read_shots(path)
            if len(snap):   # 2020-21 赛季 12 月才开打，之前的快照是空的
                self.snapshots.append((pd.Timestamp(path.stem.split("_")[-1]), snap))
        if live:
            last = self.tg.GAME_DATE.max()
            self.snapshots.append((last, _read_shots(STYLE_RAW / f"shots_{season_str(season)}.csv")))
        self._cache = {}

    def _counts(self, box: pd.DataFrame, shots: pd.DataFrame):
        num_b, den_b = _terms_to_frames(_box_terms(box))
        num_z, den_z = _terms_to_frames(_zone_terms(shots))
        return num_b.join(num_z, how="outer").fillna(0), den_b.join(den_z, how="outer").fillna(0)

    def at(self, date) -> tuple[pd.DataFrame, pd.Series]:
        """date 这一天开打前的 (每队档案, 联盟平均)。"""
        date = pd.Timestamp(date)
        if date in self._cache:
            return self._cache[date]
        box = self.tg[self.tg.GAME_DATE < date].groupby("TEAM_ID")[BOX_COLS].sum()
        snap = [s for d, s in self.snapshots if d < date]
        shots = snap[-1] if snap else None
        teams = self.prior.index
        box = box.reindex(teams, fill_value=0)
        if shots is None:
            shots = pd.DataFrame(0, index=teams, columns=self._shot_cols())
        num, den = self._counts(box, shots.reindex(teams, fill_value=0))
        num, den = num[self.prior.columns], den[self.prior.columns]

        k = self.rp.n_prior * self.den_per_game
        team = (num + self.prior * k) / (den + k)
        K = self.rp.lg_prior_games * 2 * self.den_per_game
        lg = (num.sum() + self.prior_lg * K) / (den.sum() + K)
        # 出手分布各自混合后，加起来可能不严格等于 1，重新归一化
        for side in ("off", "def"):
            cols = [f"{side}_share_{z}" for z in ZONES]
            team[cols] = team[cols].div(team[cols].sum(axis=1), axis=0)
            lg[cols] = lg[cols] / lg[cols].sum()
        self._cache[date] = (team, lg)
        return team, lg

    @staticmethod
    def _shot_cols():
        return [f"{pre}{z}_{s}" for pre in ("", "OPP_") for z in ZONES + ["BACK"] for s in ("FGM", "FGA")]


# ---------------- 两队碰面 ----------------
def _logit(p):
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def log5(p_off, p_def, p_lg, rho=1.0):
    """rho < 1：两队各自偏离联盟平均的部分只算 rho 倍（每项数据都带噪音，相乘会放大差距）。"""
    lg = _logit(p_lg)
    return _sigmoid(lg + rho * (_logit(p_off) - lg) + rho * (_logit(p_def) - lg))


def matchup(off: pd.Series, deff: pd.Series, lg: pd.Series, shot_shift: float = 0.0, rho: float = 1.0) -> Side:
    """off：进攻方档案；deff：防守方档案；
    shot_shift：命中率在 logit 上的整体偏移（得分水平校准 + 主场）；
    rho：效率类指标（命中率、失误、篮板、罚球）往联盟平均收缩的程度。出手分布（打法）不收缩。"""
    share = np.array([off[f"off_share_{z}"] * deff[f"def_share_{z}"] / lg[f"off_share_{z}"] for z in ZONES])
    pct = np.array([log5(off[f"off_pct_{z}"], deff[f"def_pct_{z}"], lg[f"off_pct_{z}"], rho) for z in ZONES])
    return Side(
        tov=float(log5(off.off_tov, deff.def_tov, lg.off_tov, rho)),
        ftrip=float(log5(off.off_ftrip, deff.def_ftrip, lg.off_ftrip, rho)),
        ftp=float(_sigmoid(_logit(lg.off_ftp) + rho * (_logit(off.off_ftp) - _logit(lg.off_ftp)))),
        orb=float(log5(off.off_orb, deff.def_orb, lg.off_orb, rho)),
        share=share / share.sum(),
        pct=_sigmoid(_logit(pct) + shot_shift),
    )


def expected_ppp(s: Side) -> float:
    """一方进攻时，平均每回合得几分（不算比分自我修正）。"""
    ft_pts = (2 + FT_EXTRA) * s.ftp
    fg_pts = float((s.share * s.pct * ZONE_POINTS).sum())
    fg_make = float((s.share * s.pct).sum())
    per_chance = s.ftrip * ft_pts + (1 - s.ftrip) * fg_pts
    again = (1 - s.ftrip) * (1 - fg_make) * s.orb          # 投丢后抢到前场板，再来一次
    return (1 - s.tov) * per_chance / (1 - again)
