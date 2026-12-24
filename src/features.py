"""第五阶段：每场比赛一行的赛前特征表，存到 data/processed/ml_features.csv。
所有特征都只用比赛当天之前的信息。

四组特征（做消融实验用，一组一组往上加）：
A 实力：公式模型的原始预测分差、Elo 差、是否有主场
B 赛程：两队休息天数、是否背靠背
C 打法（各自）：两队赛前的出手分布、罚球、前场板、失误（进攻和防守），
               上赛季的战术频率和打法类型
L 阵容（伤病）：今晚上场的人和球队平时阵容比，两队各强了/弱了几分（lineup.py），主 − 客
E 对手调整评分：扣除对手强弱的每 100 回合净胜分（adjusted.py），主 − 客
R 阵容实力：今晚上场的人按"价值 × 预计分钟"直接加起来，不看球队过去的比赛（lineup.py），主 − 客
D 打法对位：进攻方出手分布 × 防守方放出来的分布的交叉项；
            打法对位让每回合得分变化多少（解析算出来）；上赛季打法类型的两两组合

除了 B，特征都做成"主队 − 客队"（net），这样主客场对调时特征自动反号，主场优势单独用 home 表示。

数据范围：2016-17 ~ 2025-26（打法数据从 2015-16 开始，每季要用上一季做先验）。
用法：python src/features.py（需要先拉按月快照：python src/fetch_style.py --snapshots 2016 ... 2025）
"""
import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd

import model_elo as elo
import model_formula as formula
from config import PARAMS_PATH, PROCESSED_DIR, TEST_SEASON
from process import load_processed
from ratings import RatingParams, pregame_ratings
from sim_profiles import ZONES, ProfileBuilder, expected_ppp, matchup
from style import load_styles

FEATURES_PATH = PROCESSED_DIR / "ml_features.csv"
FIRST_SEASON = 2016
PLAYTYPES = ["Isolation", "Transition", "PRBallHandler", "PRRollMan", "Postup",
             "Spotup", "Handoff", "Cut", "OffScreen"]
SHARE_ZONES = ZONES[:-1]   # 5 个区域加起来是 1，用前 4 个就够了
EFF = ["ftrip", "orb", "tov"]


def strength_features(games, rp, ep):
    rated = pregame_ratings(games, rp)
    pace, h, a = formula.raw_scores(rated)
    pre, _ = elo.run(games, ep)
    return pd.DataFrame({
        "formula_margin": h - a,                 # 公式模型的原始分差（没加主场）
        "elo_diff": pre.H_ELO - pre.A_ELO,       # Elo 差（没加主场）
        "home": (~games.NEUTRAL).astype(float),
        "pace_pred": pace,
    }, index=games.index)


def schedule_features(games):
    long = pd.concat([
        games[["SEASON", "GAME_DATE"]].assign(TID=games.HOME_ID, side="h"),
        games[["SEASON", "GAME_DATE"]].assign(TID=games.AWAY_ID, side="a"),
    ]).rename_axis("idx").reset_index().sort_values(["GAME_DATE", "idx"])
    prev = long.groupby(["SEASON", "TID"]).GAME_DATE.shift()
    long["rest"] = (long.GAME_DATE - prev).dt.days.clip(upper=4).fillna(4)   # 赛季第一场算休息充足
    w = long.pivot(index="idx", columns="side", values="rest")
    return pd.DataFrame({
        "rest_h": w.h, "rest_a": w.a,
        "b2b_h": (w.h == 1).astype(float), "b2b_a": (w.a == 1).astype(float),
    }).reindex(games.index)


def _profile_vals(team, lg, tid):
    t = team.loc[tid]
    out = {}
    for side in ("off", "def"):
        for z in SHARE_ZONES:
            out[f"{side}_share_{z}"] = t[f"{side}_share_{z}"] - lg[f"off_share_{z}"]
        for e in EFF:
            out[f"{side}_{e}"] = t[f"{side}_{e}"] - lg[f"off_{e}"]
    return out


def _style_match(off, deff, lg):
    """打法对位让每回合得分变化多少：用"对位后的出手分布"和"进攻方自己的出手分布"各算一次，相减。"""
    side = matchup(off, deff, lg)
    own = np.array([off[f"off_share_{z}"] for z in ZONES])
    return expected_ppp(side) - expected_ppp(replace(side, share=own / own.sum()))


def profile_features(games, tg, rp):
    """C、D 两组里来自赛前档案的部分（按季、按日期算）。"""
    rows = {}
    for season in sorted(games.SEASON.unique()):
        pb = ProfileBuilder(season, tg, rp)
        for date, day in games[games.SEASON == season].groupby("GAME_DATE"):
            team, lg = pb.at(date)
            for g in day.itertuples():
                h = _profile_vals(team, lg, g.HOME_ID)
                a = _profile_vals(team, lg, g.AWAY_ID)
                r = {f"d_{k}": h[k] - a[k] for k in h}               # C：各自的打法（主 − 客）
                for z in ZONES:                                      # D：出手分布的交叉项
                    hz = team.loc[g.HOME_ID, f"off_share_{z}"] - lg[f"off_share_{z}"]
                    az_def = team.loc[g.AWAY_ID, f"def_share_{z}"] - lg[f"off_share_{z}"]
                    az = team.loc[g.AWAY_ID, f"off_share_{z}"] - lg[f"off_share_{z}"]
                    hz_def = team.loc[g.HOME_ID, f"def_share_{z}"] - lg[f"off_share_{z}"]
                    r[f"ix_share_{z}"] = 1e4 * (hz * az_def - az * hz_def)
                for e in EFF:
                    r[f"ix_{e}"] = 1e4 * (h[f"off_{e}"] * a[f"def_{e}"] - a[f"off_{e}"] * h[f"def_{e}"])
                hm = _style_match(team.loc[g.HOME_ID], team.loc[g.AWAY_ID], lg)
                am = _style_match(team.loc[g.AWAY_ID], team.loc[g.HOME_ID], lg)
                r["style_match_pts"] = 100 * (hm - am)              # 每 100 回合，主队因为打法对位多得几分
                rows[g.Index] = r
    return pd.DataFrame.from_dict(rows, orient="index").reindex(games.index)


def last_season_style(games):
    """上赛季的战术频率（同季标准化）和打法类型。"""
    styles, info = load_styles()
    k = info["k"]
    s = styles.reset_index().copy()
    s["NEXT"] = s.SEASON + 1
    cols = [f"Z_PT_{p}" for p in PLAYTYPES] + ["CLUSTER"]
    key = s.set_index(["NEXT", "TEAM_ID"])[cols]
    h = key.reindex(pd.MultiIndex.from_arrays([games.SEASON, games.HOME_ID])).set_axis(games.index)
    a = key.reindex(pd.MultiIndex.from_arrays([games.SEASON, games.AWAY_ID])).set_axis(games.index)

    out = pd.DataFrame(index=games.index)
    for p in PLAYTYPES:                                               # C：上季战术频率（主 − 客）
        out[f"d_pt_{p}"] = h[f"Z_PT_{p}"] - a[f"Z_PT_{p}"]
    for c in range(k):                                                # C：打法类型（主 +1，客 −1）
        out[f"type_{c}"] = (h.CLUSTER == c).astype(float) - (a.CLUSTER == c).astype(float)
    for i, j in combinations(range(k), 2):                            # D：类型两两对位（反对称）
        out[f"pair_{i}_{j}"] = (((h.CLUSTER == i) & (a.CLUSTER == j)).astype(float)
                                - ((h.CLUSTER == j) & (a.CLUSTER == i)).astype(float))
    return out


def adjusted_features(games):
    from adjusted import ADJ_PATH
    a = pd.read_csv(ADJ_PATH, dtype={"GAME_ID": str}).set_index("GAME_ID")
    a = a.reindex(games.GAME_ID)
    return pd.DataFrame({"adj_net": (a.H_ADJ - a.A_ADJ).to_numpy()}, index=games.index)


def lineup_features(games):
    """阵容调整（主 − 客）。回测里用的是实际上场名单，相当于赛前已经知道伤病情况。
    lineup_adj 用 --tune 选出来的球员价值，lineup_adj_box 用旧版（只用数据统计），用来对比。"""
    from lineup import LINEUP_BOX_PATH, LINEUP_PATH
    out = pd.DataFrame(index=games.index)
    for col, path in (("lineup_adj", LINEUP_PATH), ("lineup_adj_box", LINEUP_BOX_PATH)):
        lu = pd.read_csv(path, dtype={"GAME_ID": str}).set_index(["GAME_ID", "TEAM_ID"]).ADJ
        h = lu.reindex(pd.MultiIndex.from_arrays([games.GAME_ID, games.HOME_ID])).to_numpy()
        a = lu.reindex(pd.MultiIndex.from_arrays([games.GAME_ID, games.AWAY_ID])).to_numpy()
        out[col] = h - a
    st = pd.read_csv(LINEUP_PATH, dtype={"GAME_ID": str}).set_index(["GAME_ID", "TEAM_ID"]).STRENGTH
    out["lineup_strength"] = (st.reindex(pd.MultiIndex.from_arrays([games.GAME_ID, games.HOME_ID])).to_numpy()
                              - st.reindex(pd.MultiIndex.from_arrays([games.GAME_ID, games.AWAY_ID])).to_numpy())
    return out


def feature_groups(columns):
    A = ["formula_margin", "elo_diff", "home"]
    B = ["rest_h", "rest_a", "b2b_h", "b2b_a"]
    C = [c for c in columns if c.startswith(("d_", "type_"))]
    D = [c for c in columns if c.startswith(("ix_", "pair_", "style_match"))]
    L = ["lineup_adj"] if "lineup_adj" in columns else []
    E = ["adj_net"] if "adj_net" in columns else []
    R = ["lineup_strength"] if "lineup_strength" in columns else []
    return {"A": A, "B": B, "C": C, "D": D, "L": L, "E": E, "R": R}


def build():
    tg, games = load_processed()
    p = json.loads(PARAMS_PATH.read_text())
    rp, ep = RatingParams(**p["ratings"]), elo.EloParams(**p["elo"])

    strength = strength_features(games, rp, ep)
    schedule = schedule_features(games)
    g = games[(games.SEASON >= FIRST_SEASON) & (games.SEASON <= TEST_SEASON)]
    df = (g[["GAME_ID", "SEASON", "GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "MARGIN", "HOME_WIN", "TOTAL"]]
          .join(strength).join(schedule)
          .join(profile_features(g, tg, rp))
          .join(last_season_style(g))
          .join(lineup_features(g))
          .join(adjusted_features(g)))
    df.to_csv(FEATURES_PATH, index=False)
    return df


def load_features():
    return pd.read_csv(FEATURES_PATH, parse_dates=["GAME_DATE"], dtype={"GAME_ID": str})


if __name__ == "__main__":
    df = build()
    groups = feature_groups(df.columns)
    print(f"{len(df)} 场比赛（{df.SEASON.min()}-{df.SEASON.max() + 1 - 2000:02d}），"
          + "，".join(f"{k} 组 {len(v)} 个特征" for k, v in groups.items()))
    missing = df[sum(groups.values(), [])].isna().sum()
    print("有缺失的特征：", missing[missing > 0].to_dict() or "无")
