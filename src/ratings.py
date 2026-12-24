"""赛前评分：在每场比赛开打之前，每支球队的进攻效率、防守效率、节奏是多少。

关键规则——不偷看未来：
算某一天比赛的评分时，只用这一天之前已经打完的比赛。
同一天的比赛全部算完评分后，才把它们的结果加进去。

赛季初怎么办（样本太少，打 3 场的数据不可信）：
把上赛季的表现当作"先验"，相当于给每队预先塞进 n_prior 场"虚拟比赛"。
上赛季的表现还要往联盟平均方向收缩一点（shrink），因为球队会换人、会变。
本赛季打得越多，真实数据的权重越大，先验的影响就越小。
"""
from dataclasses import dataclass, field

import pandas as pd

POSS_PER_GAME = 100  # 一场"虚拟比赛"折算成多少回合


@dataclass
class RatingParams:
    n_prior: float = 10      # 上赛季的表现值多少场本赛季的比赛
    shrink: float = 0.6      # 上赛季的效率差保留多少（其余回归到联盟平均）
    pace_shrink: float = 0.8  # 节奏比效率稳定得多，保留得多一些
    lg_prior_games: float = 100  # 联盟平均值的先验强度（按场算）


@dataclass
class _Team:
    pts_for: float = 0.0
    pts_against: float = 0.0
    poss: float = 0.0
    units: float = 0.0   # 打了多少个"48 分钟"
    gp: int = 0
    wins: int = 0


@dataclass
class RatingTracker:
    params: RatingParams = field(default_factory=RatingParams)
    prev_rel: dict = field(default_factory=dict)   # team_id -> (进攻差, 防守差, 节奏差)，相对联盟平均
    prev_lg: tuple | None = None                   # 上赛季联盟 (效率, 节奏)
    teams: dict = field(default_factory=dict)
    lg_pts: float = 0.0
    lg_poss: float = 0.0       # 两队回合加起来
    lg_game_poss: float = 0.0  # 每场只算一次
    lg_units: float = 0.0

    # ---------- 赛季切换 ----------
    def start_season(self, fallback_lg: tuple):
        """fallback_lg：没有上赛季数据时用的联盟平均 (效率, 节奏)。"""
        if self.prev_lg is None:
            self.prev_lg = fallback_lg
        self.teams = {}
        self.lg_pts = self.lg_poss = self.lg_game_poss = self.lg_units = 0.0

    def end_season(self):
        lg_ortg, lg_pace = self.league()
        self.prev_rel = {}
        for tid, t in self.teams.items():
            if t.poss == 0:
                continue
            self.prev_rel[tid] = (
                100 * t.pts_for / t.poss - lg_ortg,
                100 * t.pts_against / t.poss - lg_ortg,
                t.poss / t.units - lg_pace,
            )
        self.prev_lg = (lg_ortg, lg_pace)

    # ---------- 查询 ----------
    def league(self):
        """联盟平均 (进攻效率, 节奏)，用本赛季已打的比赛 + 上赛季做先验。"""
        p = self.params
        prior_ortg, prior_pace = self.prev_lg
        k_poss = p.lg_prior_games * 2 * POSS_PER_GAME
        ortg = 100 * (self.lg_pts + prior_ortg / 100 * k_poss) / (self.lg_poss + k_poss)
        pace = (self.lg_game_poss + prior_pace * p.lg_prior_games) / (self.lg_units + p.lg_prior_games)
        return ortg, pace

    def team(self, tid):
        """球队 (进攻效率, 防守效率, 节奏, 已赛场数, 胜场)。"""
        p = self.params
        lg_ortg, lg_pace = self.league()
        rel_off, rel_def, rel_pace = self.prev_rel.get(tid, (0.0, 0.0, 0.0))
        t = self.teams.get(tid, _Team())

        k = p.n_prior * POSS_PER_GAME
        prior_ortg = lg_ortg + p.shrink * rel_off
        prior_drtg = lg_ortg + p.shrink * rel_def
        prior_pace = lg_pace + p.pace_shrink * rel_pace

        ortg = 100 * (t.pts_for + prior_ortg / 100 * k) / (t.poss + k)
        drtg = 100 * (t.pts_against + prior_drtg / 100 * k) / (t.poss + k)
        pace = (t.poss + prior_pace * p.n_prior) / (t.units + p.n_prior)
        return ortg, drtg, pace, t.gp, t.wins

    # ---------- 更新 ----------
    def add_game(self, g):
        """g 需要有 HOME_ID, AWAY_ID, HOME_PTS, AWAY_PTS, POSS, GAME_MIN。"""
        units = g.GAME_MIN / 48
        for tid, pf, pa in ((g.HOME_ID, g.HOME_PTS, g.AWAY_PTS), (g.AWAY_ID, g.AWAY_PTS, g.HOME_PTS)):
            t = self.teams.setdefault(tid, _Team())
            t.pts_for += pf
            t.pts_against += pa
            t.poss += g.POSS
            t.units += units
            t.gp += 1
            t.wins += int(pf > pa)
        self.lg_pts += g.HOME_PTS + g.AWAY_PTS
        self.lg_poss += 2 * g.POSS
        self.lg_game_poss += g.POSS
        self.lg_units += units


def _season_lg(season_games: pd.DataFrame):
    return (100 * season_games.TOTAL.sum() / (2 * season_games.POSS.sum()),
            season_games.POSS.sum() / (season_games.GAME_MIN.sum() / 48))


def pregame_ratings(games: pd.DataFrame, params: RatingParams | None = None):
    """给每场比赛加上两队赛前评分。返回的列：
    H_ORTG H_DRTG H_PACE H_GP / A_ORTG A_DRTG A_PACE A_GP / LG_ORTG LG_PACE
    """
    tracker = RatingTracker(params or RatingParams())
    rows = []
    for season, sg in games.groupby("SEASON", sort=True):
        # 第一个赛季没有"上赛季"，只能用它自己的全季平均当联盟先验（这个赛季只做热身，不参与评估）
        tracker.start_season(fallback_lg=_season_lg(sg))
        for _, day in sg.groupby("GAME_DATE", sort=True):
            lg_ortg, lg_pace = tracker.league()
            for g in day.itertuples():
                h = tracker.team(g.HOME_ID)
                a = tracker.team(g.AWAY_ID)
                rows.append((g.Index, *h[:4], *a[:4], lg_ortg, lg_pace))
            for g in day.itertuples():   # 当天的比赛全部算完评分，再更新
                tracker.add_game(g)
        tracker.end_season()

    cols = ["H_ORTG", "H_DRTG", "H_PACE", "H_GP", "A_ORTG", "A_DRTG", "A_PACE", "A_GP", "LG_ORTG", "LG_PACE"]
    r = pd.DataFrame([x[1:] for x in rows], index=[x[0] for x in rows], columns=cols)
    return games.join(r)


def current_ratings(games: pd.DataFrame, season: int, params: RatingParams | None = None):
    """跑完所有比赛后，返回 season 这个赛季每队"截至现在"的评分（用来预测下一场）。"""
    tracker = RatingTracker(params or RatingParams())
    for s, sg in games[games.SEASON <= season].groupby("SEASON", sort=True):
        tracker.start_season(fallback_lg=_season_lg(sg))
        for g in sg.itertuples():
            tracker.add_game(g)
        if s < season:
            tracker.end_season()
    return tracker
