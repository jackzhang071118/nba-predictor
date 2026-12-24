"""阵容调整：今晚上场的人，和球队"平时"的阵容比，强了还是弱了几分。

球队评分（ratings.py）反映的是球队过去比赛的平均阵容，包括明星缺阵的那些场次。所以：
    调整 = Σ 球员价值 × (今晚预计分钟 − 平时场均分钟) / 48
- 平时场均分钟：本赛季为这队打的分钟 / 球队场数（和 ratings.py 一样，用上赛季当 15 场先验）
- 今晚预计分钟：今晚上场的人，按各自"上场时的场均分钟"分配，总和 = 240
- 球员价值 = 数据统计部分 + 比赛结果修正，单位是"每场分"（每 48 分钟）
  · 数据统计部分：players.py 的 BPM-lite，用比赛当天之前的数据（本季 + 半个上季 + 替补水平先验），
    再乘球队层面的校准系数。每天更新
  · 防守版再加防守数据部分：上赛季的防守数据（干扰、破坏传球、少让对手进的球……，往联盟平均收缩）× 权重
  · on-off 修正：数据统计看不到防守、跑位、掩护，而"他在场 − 他不在场"球队每 48 分钟净胜分（on-off）能看到。
    但 on-off 很吵，所以按样本量收缩：
        价值 = 数据统计部分 + (on-off − 数据统计部分) × W / (W + K)
    W = 1 / (1/在场分钟 + 1/不在场分钟)，在场和不在场都打得多，W 才大；K 用 --tune 选
  · 试过但没用的：只用整场比赛分差的岭回归（"比赛结果修正"）。同队球员总是一起上场，
    整场分差又有 13 分的随机波动，分不清功劳，加上以后预测反而变差（见 README）

回测时"今晚谁上场"用实际上场名单（相当于赛前已经知道伤病情况）；
预测时用官方伤病报告（injury.py）。

用法：
    python src/lineup.py          # 算出 2015-16 起每场的阵容调整（新版和只用数据统计的旧版各一份）
    python src/lineup.py --tune   # 用 2016-17 ~ 2020-21 比较：旧版 / 加 on-off / 加防守 / 都加（不碰测试赛季）
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from config import PARAMS_PATH, PROCESSED_DIR
from players import BOX, DEF, VALUE_PATH, load_defense, load_player_logs

LINEUP_PATH = PROCESSED_DIR / "lineup_adj.csv"
LINEUP_BOX_PATH = PROCESSED_DIR / "lineup_adj_box.csv"   # 旧版：只用数据统计，用来对比
ONOFF = 4              # on-off 累计量：在场正负值、在场分钟、不在场正负值、不在场分钟
PRIOR_DEF_MIN = 500    # 防守数据往联盟平均收缩的强度（分钟）
OLD = {"use_def": False, "onoff_k": None}   # 旧版：只用数据统计
PRIOR_MIN = 400      # 球员价值往"替补水平"收缩的强度（分钟）
PREV_WEIGHT = 0.5    # 上赛季数据打几折
DEFAULT_MPG = 12.0   # 完全没有历史的新人，预计每场上场分钟
TEAM_MIN = 240.0
COLS = BOX + ["MIN"]


class LineupTracker:
    def __init__(self, config=None):
        """config = {"use_def": 是否加防守数据, "onoff_k": on-off 收缩强度或 None}；默认用 --tune 选出来的。"""
        p = json.loads(VALUE_PATH.read_text())
        config = config or p.get("value_config", OLD)
        self.use_def, self.onoff_k = config["use_def"], config["onoff_k"]
        m = p["def_model"] if self.use_def else p
        self.intercept, self.beta, self.scale = m["intercept"], m["beta"], m["team_scale"]
        self.beta_vec = np.array([self.beta[c] for c in BOX])
        self.beta_def = np.array([m["beta_def"][c] for c in DEF]) if self.use_def else None
        self.n_prior = json.loads(PARAMS_PATH.read_text())["ratings"]["n_prior"]

    # ---------- 赛季切换 ----------
    def start_season(self, prev_logs: pd.DataFrame, prev_defense: pd.DataFrame | None = None):
        """prev_defense：上赛季的防守数据总数（PLAYER_ID 为索引），没有就当所有人是联盟平均。"""
        prev = prev_logs.groupby("PLAYER_ID")[COLS].sum()
        self.prev_sum = {pid: row.to_numpy(float) for pid, row in prev.iterrows()}
        gp = prev_logs.groupby("PLAYER_ID").size()
        self.prev_mpg = (prev.MIN / gp).to_dict()
        # 替补水平：上季场均 < 15 分钟的球员，按分钟加权的每 48 分钟数据
        bench = prev[(prev.MIN / gp) < 15].sum()
        self.lg48 = 48 * prev[BOX].sum().to_numpy(float) / prev.MIN.sum()
        self.bench48 = 48 * bench[BOX].to_numpy(float) / bench.MIN
        team_gp = prev_logs.groupby("TEAM_ID").GAME_ID.nunique()
        tm = prev_logs.groupby(["TEAM_ID", "PLAYER_ID"]).MIN.sum()
        self.team_prev_mpg = {k: v / team_gp[k[0]] for k, v in tm.items()}
        oo = prev_logs.assign(OFF_PM=prev_logs.TEAM_MARGIN - prev_logs.PLUS_MINUS,
                              OFF_MIN=prev_logs.GAME_MIN - prev_logs.MIN).groupby("PLAYER_ID")[
            ["PLUS_MINUS", "MIN", "OFF_PM", "OFF_MIN"]].sum()
        self.prev_onoff = {pid: row.to_numpy(float) for pid, row in oo.iterrows()}
        self.cur_onoff = defaultdict(lambda: np.zeros(ONOFF))
        # 防守数据：上赛季每 48 分钟，往联盟平均收缩；存"比联盟平均高多少"
        self.def_dev = {}
        if self.use_def and prev_defense is not None and len(prev_defense):
            d = prev_defense[DEF].join(prev.MIN, how="inner")
            ok = d[DEF].notna()
            lg = pd.Series({c: 48 * d.loc[ok[c], c].sum() / d.loc[ok[c], "MIN"].sum() if ok[c].any() else np.nan
                            for c in DEF})
            rates = (48 * d[DEF] + lg * PRIOR_DEF_MIN).div(d.MIN + PRIOR_DEF_MIN, axis=0)
            dev = (rates - lg).fillna(0.0)
            self.def_dev = {pid: row.to_numpy(float) for pid, row in dev.iterrows()}
        self.cur_sum = defaultdict(lambda: np.zeros(len(COLS)))
        self.cur_gp = defaultdict(int)
        self.team_min = defaultdict(float)    # (球队, 球员) -> 本季分钟
        self.team_gp = defaultdict(int)
        self.last_team = {}                   # 球员最近一场为哪队打
        self.value_cache = {}

    # ---------- 查询 ----------
    def value(self, pid) -> float:
        """球员价值（每 48 分钟，单位≈每场分）= 数据统计部分，再按样本量往 on-off 修正一部分。"""
        v = self.box_value(pid)
        if self.onoff_k is None:
            return v
        on_pm, on_min, off_pm, off_min = self.cur_onoff[pid] + PREV_WEIGHT * self.prev_onoff.get(pid, np.zeros(ONOFF))
        if on_min < 1 or off_min < 1:
            return v
        onoff = self.scale * 48 * (on_pm / on_min - off_pm / off_min)   # 和数据统计部分同一个单位
        w = 1 / (1 / on_min + 1 / off_min)
        return v + (onoff - v) * w / (w + self.onoff_k)

    def box_value(self, pid) -> float:
        """数据统计部分（BPM-lite，防守版再加上赛季防守数据，已乘校准系数）。"""
        if pid in self.value_cache:
            return self.value_cache[pid]
        s = self.cur_sum[pid] + PREV_WEIGHT * self.prev_sum.get(pid, np.zeros(len(COLS)))
        rates = (48 * s[:-1] + self.bench48 * PRIOR_MIN) / (s[-1] + PRIOR_MIN)
        raw = self.intercept + float(self.beta_vec @ (rates - self.lg48))
        if self.use_def and pid in self.def_dev:
            raw += float(self.beta_def @ self.def_dev[pid])
        v = self.scale * raw
        self.value_cache[pid] = v
        return v

    def usual_minutes(self, pid) -> float:
        """上场时的场均分钟：本季为主，上季当 3 场先验。"""
        prev = self.prev_mpg.get(pid)
        if self.cur_gp[pid] == 0:
            return prev if prev is not None else DEFAULT_MPG
        cur_min = self.cur_sum[pid][-1]
        if prev is None:
            return cur_min / self.cur_gp[pid]
        return (cur_min + 3 * prev) / (self.cur_gp[pid] + 3)

    def baseline(self, tid) -> dict:
        """球队平时的场均分钟分配（总和 240）。"""
        k, gp = self.n_prior, self.team_gp[tid]
        m = {}
        for (t, pid), v in self.team_prev_mpg.items():
            if t == tid:
                m[pid] = k * v
        for (t, pid), v in self.team_min.items():
            if t == tid:
                m[pid] = m.get(pid, 0.0) + v
        total = sum(m.values())
        return {pid: TEAM_MIN * x / total for pid, x in m.items()} if total else {}

    def tonight(self, play_prob: dict) -> dict:
        """play_prob：球员 -> 上场概率。按"上场时的场均分钟 × 上场概率"分配 240 分钟。"""
        m = {pid: self.usual_minutes(pid) * p for pid, p in play_prob.items() if p > 0}
        total = sum(m.values())
        return {pid: TEAM_MIN * x / total for pid, x in m.items()} if total else {}

    def live_minutes(self, tid, listed: dict) -> dict:
        """预测用：今晚每人预计分钟（还没归一化到 240）。
        最近 10 场打了 ≥ 5 场的轮换球员：按上场时的场均分钟；其余边缘球员：按最近 10 场的平均（没上场记 0）。
        listed：伤病报告上的球员 -> 上场概率，乘在预计分钟上。"""
        games = self._recent.get(tid, [])
        n = max(len(games), 1)
        out = {}
        for pid in self.roster(tid):
            played = sum(pid in g for g in games)
            out[pid] = self.usual_minutes(pid) if played >= 5 else sum(g.get(pid, 0) for g in games) / n
        for pid, prob in listed.items():
            out[pid] = out.get(pid, self.usual_minutes(pid)) * prob   # 不在最近名单里的（比如伤愈复出）按平时分钟
        return out

    def adjustment(self, tid, play_prob: dict | None = None, minutes: dict | None = None):
        """返回 (调整分, 明细表)。明细：每个球员的价值、平时分钟、今晚分钟、贡献。
        play_prob：球员 -> 上场概率（回测用实际上场名单，全是 1）；minutes：直接给预计分钟（预测用）。"""
        base = self.baseline(tid)
        if minutes is not None:
            total = sum(minutes.values())
            now = {pid: TEAM_MIN * m / total for pid, m in minutes.items() if m > 0} if total else {}
        else:
            now = self.tonight(play_prob)
        rows = []
        for pid in set(base) | set(now):
            v = self.value(pid)
            b, t = base.get(pid, 0.0), now.get(pid, 0.0)
            rows.append((pid, v, b, t, v * (t - b) / 48))
        detail = pd.DataFrame(rows, columns=["PLAYER_ID", "价值", "平时分钟", "今晚分钟", "影响"])
        return float(detail["影响"].sum()), detail

    def roster(self, tid) -> list:
        """预测用：最近 10 场为这队上过场、而且之后没有转去别队的球员。"""
        recent = set().union(*self._recent.get(tid, [{}]))
        return [pid for pid, t in self.last_team.items() if t == tid and pid in recent]

    # ---------- 更新 ----------
    def add_day(self, day_logs: pd.DataFrame):
        for r in day_logs.itertuples():
            self.cur_sum[r.PLAYER_ID] += np.array([getattr(r, c) for c in COLS], float)
            self.cur_gp[r.PLAYER_ID] += 1
            self.cur_onoff[r.PLAYER_ID] += (r.PLUS_MINUS, r.MIN, r.TEAM_MARGIN - r.PLUS_MINUS, r.GAME_MIN - r.MIN)
            self.team_min[(r.TEAM_ID, r.PLAYER_ID)] += r.MIN
            self.last_team[r.PLAYER_ID] = r.TEAM_ID
            self.value_cache.pop(r.PLAYER_ID, None)
        for tid, n in day_logs.groupby("TEAM_ID").GAME_ID.nunique().items():
            self.team_gp[tid] += n


def run(logs: pd.DataFrame, seasons, on_game=None, config=None) -> LineupTracker:
    """按时间顺序跑每个赛季。on_game(tracker, game_id, team_id, players) 在每场开打前被调用。
    config：见 LineupTracker；None = 用 --tune 选出来的。"""
    tr = LineupTracker(config)
    defense = load_defense() if tr.use_def else None
    for season in seasons:
        prev_def = None
        if defense is not None and (season - 1) in defense.index.get_level_values("SEASON"):
            prev_def = defense.loc[season - 1]
        tr.start_season(logs[logs.SEASON == season - 1], prev_def)
        cur = logs[logs.SEASON == season]
        recent = defaultdict(list)            # 球队 -> 最近 10 场的 {球员: 分钟}
        tr._recent = recent                   # 赛季中途也能用 roster() / live_minutes()
        for _, day in cur.groupby("GAME_DATE", sort=True):
            if on_game:
                for (gid, tid), g in day.groupby(["GAME_ID", "TEAM_ID"]):
                    on_game(tr, gid, tid, list(g.PLAYER_ID))
            tr.add_day(day)
            for (gid, tid), g in day.groupby(["GAME_ID", "TEAM_ID"]):
                recent[tid] = (recent[tid] + [dict(zip(g.PLAYER_ID, g.MIN))])[-10:]
        tr._recent = dict(recent)
    return tr


def adjustments(logs, seasons, config) -> pd.DataFrame:
    """回测用：每个球队场次的阵容调整（今晚上场 = 实际上场名单）。"""
    out = []

    def record(tr, gid, tid, players):
        adj, detail = tr.adjustment(tid, {pid: 1.0 for pid in players})
        missing = detail[detail.今晚分钟 == 0].sort_values("影响")
        # 阵容实力：今晚上场的人按价值 × 预计分钟加起来（每场分，相对联盟平均球员），不看球队过去的比赛
        strength = float((detail.价值 * detail.今晚分钟).sum() / 48)
        out.append({"GAME_ID": gid, "TEAM_ID": tid, "ADJ": adj, "STRENGTH": strength,
                    "MISSING_TOP": missing.PLAYER_ID.iloc[0] if len(missing) else None,
                    "MISSING_TOP_IMPACT": missing.影响.iloc[0] if len(missing) else 0.0})

    run(logs, seasons, record, config)
    return pd.DataFrame(out)


def tune(logs):
    """用 2016-17 ~ 2020-21 比较几种球员价值：哪个让"实力 + 赛程 + 阵容"的分差预测最准。"""
    from features import load_features
    f = load_features()
    f = f[f.SEASON <= 2020]
    base_cols = ["formula_margin", "elo_diff", "home", "rest_h", "rest_a", "b2b_h", "b2b_a"]
    g = f[["GAME_ID", "MARGIN"] + base_cols].copy()
    from process import load_processed
    _, games = load_processed()
    g = g.merge(games[["GAME_ID", "HOME_ID", "AWAY_ID"]], on="GAME_ID")
    results = []
    configs = {"旧版（只用数据统计）": OLD,
               "+ on-off（K=8000）": {"use_def": False, "onoff_k": 8000},
               "+ 防守数据": {"use_def": True, "onoff_k": None},
               "+ 防守数据 + on-off（K=8000）": {"use_def": True, "onoff_k": 8000}}
    for name, cfg in configs.items():
        adj = adjustments(logs, list(range(2015, 2021)), cfg).set_index(["GAME_ID", "TEAM_ID"]).ADJ
        la = (adj.reindex(pd.MultiIndex.from_arrays([g.GAME_ID, g.HOME_ID])).to_numpy()
              - adj.reindex(pd.MultiIndex.from_arrays([g.GAME_ID, g.AWAY_ID])).to_numpy())
        X = np.column_stack([np.ones(len(g)), g[base_cols].to_numpy(), la])
        coef, *_ = np.linalg.lstsq(X, g.MARGIN.to_numpy(), rcond=None)
        rmse = float(np.sqrt(np.mean((g.MARGIN.to_numpy() - X @ coef) ** 2)))
        results.append({"name": name, "config": cfg, "rmse": rmse})
        print(f"  {name}：分差 RMSE {rmse:.4f}，阵容系数 {coef[-1]:.2f}")
    best = min(results, key=lambda r: r["rmse"])
    p = json.loads(VALUE_PATH.read_text())
    p.pop("onoff_k", None)
    p["value_config"] = best["config"]
    VALUE_PATH.write_text(json.dumps(p, indent=2))
    print(f"选定：{best['name']}（存到 {VALUE_PATH.name}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="用 2016-17 ~ 2020-21 选 on-off 收缩强度")
    args = ap.parse_args()
    logs = load_player_logs()
    if args.tune:
        tune(logs)
        return
    seasons = sorted(s for s in logs.SEASON.unique() if s > logs.SEASON.min())
    adjustments(logs, seasons, OLD).to_csv(LINEUP_BOX_PATH, index=False)
    df = adjustments(logs, seasons, None)
    df.to_csv(LINEUP_PATH, index=False)
    names = logs.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID").PLAYER_NAME
    print(f"{len(df)} 个球队场次的阵容调整，标准差 {df.ADJ.std():.2f} 分，"
          f"绝对值 > 3 分的占 {(df.ADJ.abs() > 3).mean():.1%}")
    big = df.sort_values("MISSING_TOP_IMPACT").head(8)
    print("缺阵影响最大的几个例子：")
    for r in big.itertuples():
        print(f"  {r.GAME_ID}  {names.get(r.MISSING_TOP, '?'):<26} 缺阵 {r.MISSING_TOP_IMPACT:+.1f} 分，全队调整 {r.ADJ:+.1f}")


if __name__ == "__main__":
    main()
