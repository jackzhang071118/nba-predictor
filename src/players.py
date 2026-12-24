"""球员价值：这名球员在场，比联盟平均球员每 48 分钟能让球队多赢几分。

思路（类似 Box Plus-Minus）：
1. 每个球员每季都能算"在场 − 不在场"的正负值差（on-off）：他在场时球队每 48 分钟净胜几分，
   减去他在场下时（同一批比赛里）球队每 48 分钟净胜几分。这个数直接反映价值，但非常吵
2. 拿 on-off 当目标，用球员的数据统计（每 48 分钟的得分、出手、罚球、三分出手、助攻、失误、
   前后场篮板、抢断、盖帽、犯规）做加权回归，得到一组权重
3. 之后任何球员都能用"数据统计 × 权重"算出一个稳定的价值，叫它 BPM-lite
4. 最后在球队层面校准单位：球队净效率 ≈ a × 全队按出场时间加权的价值

两个版本：
- 旧版：只用上面的数据统计（2014-15 ~ 2019-20 拟合）
- 防守版：再加 7 项防守数据（每 48 分钟）：干扰投篮、破坏传球、制造进攻犯规、抢地板球、防守卡位、
  被他防守的出手数、少让对手进的球（按对手平时命中率算，比实际少进几个）。
  防守数据从 2015-16 才有，所以用 2015-16 ~ 2019-20 拟合。预测时只用上赛季的防守数据（不偷看未来）
都不碰后面的测试赛季。

用法：python src/players.py（打印权重、校准结果和价值排行榜）
"""
import json

import numpy as np
import pandas as pd

from config import RAW_DIR, RESULTS_DIR, season_str
from process import load_processed

PLAYERS_DIR = RAW_DIR / "players"
VALUE_PATH = RESULTS_DIR / "player_value.json"
FIT_SEASONS = list(range(2014, 2020))
BOX = ["PTS", "FGA", "FTA", "FG3A", "AST", "TOV", "OREB", "DREB", "STL", "BLK", "PF"]
DEF = ["CONTESTED", "DEFL", "CHARGES", "LOOSE", "BOXOUT", "DFGA", "PREVENT"]
DEF_NAMES = {"CONTESTED": "干扰投篮", "DEFL": "破坏传球", "CHARGES": "制造进攻犯规", "LOOSE": "抢地板球",
             "BOXOUT": "防守卡位", "DFGA": "防守出手数", "PREVENT": "少让对手进的球"}
DEF_FIT_SEASONS = list(range(2015, 2020))
BOX_NAMES = {"PTS": "得分", "FGA": "出手", "FTA": "罚球", "FG3A": "三分出手", "AST": "助攻", "TOV": "失误",
             "OREB": "前场板", "DREB": "后场板", "STL": "抢断", "BLK": "盖帽", "PF": "犯规"}


def load_player_logs(seasons=None) -> pd.DataFrame:
    """seasons：只读这几个赛季（默认全部）。"""
    frames = []
    for path in sorted(PLAYERS_DIR.glob("playerlog_*.csv")):
        season = int(path.stem.split("_")[1][:4])
        if seasons is not None and season not in seasons:
            continue
        df = pd.read_csv(path, dtype={"GAME_ID": str})
        df["SEASON"] = season
        frames.append(df)
    if not frames:
        raise SystemExit("data/raw/players 里没有数据，先运行 python src/fetch_players.py")
    logs = pd.concat(frames, ignore_index=True)
    logs["GAME_DATE"] = pd.to_datetime(logs.GAME_DATE)
    tg, _ = load_processed()
    team = tg[["GAME_ID", "TEAM_ID", "PTS", "OPP_PTS", "GAME_MIN", "HOME"]].rename(columns={"PTS": "T_PTS"})
    logs = logs.merge(team, on=["GAME_ID", "TEAM_ID"], how="inner")
    logs["TEAM_MARGIN"] = logs.T_PTS - logs.OPP_PTS
    return logs[logs.MIN > 0]


def load_defense() -> pd.DataFrame:
    """每个球员每季的防守数据总数（SEASON, PLAYER_ID 为索引）。"""
    frames = []
    for path in sorted(PLAYERS_DIR.glob("defense_*.csv")):
        d = pd.read_csv(path)
        d["SEASON"] = int(path.stem.split("_")[1][:4])
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=DEF)
    d = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "SEASON": d.SEASON, "PLAYER_ID": d.PLAYER_ID,
        "CONTESTED": d.CONTESTED_SHOTS, "DEFL": d.DEFLECTIONS, "CHARGES": d.CHARGES_DRAWN,
        "LOOSE": d.LOOSE_BALLS_RECOVERED, "BOXOUT": d.DEF_BOXOUTS, "DFGA": d.D_FGA,
        "PREVENT": d.D_FGA * d.NORMAL_FG_PCT - d.D_FGM,
    })
    return out.groupby(["SEASON", "PLAYER_ID"]).sum(min_count=1)


def defense_rates(defense: pd.DataFrame, season_minutes: pd.Series) -> pd.DataFrame:
    """防守数据换算成每 48 分钟（用球员整季的出场分钟）。"""
    m = season_minutes.reindex(defense.index)
    return pd.DataFrame({f"{c}48": 48 * defense[c] / m for c in DEF}, index=defense.index)


def season_onoff(logs: pd.DataFrame) -> pd.DataFrame:
    """每个球员每季（同一支球队）的数据统计和 on-off。"""
    g = logs.groupby(["SEASON", "PLAYER_ID", "TEAM_ID"])
    s = g[BOX + ["MIN", "PLUS_MINUS", "TEAM_MARGIN", "GAME_MIN"]].sum()
    s["NAME"] = g.PLAYER_NAME.last()
    off_min = s.GAME_MIN - s.MIN
    s["ON48"] = 48 * s.PLUS_MINUS / s.MIN
    s["OFF48"] = 48 * (s.TEAM_MARGIN - s.PLUS_MINUS) / off_min.clip(lower=1)
    s["ONOFF"] = s.ON48 - s.OFF48
    s["W"] = 1 / (1 / s.MIN + 1 / off_min.clip(lower=1))     # 在场和不在场都要有足够分钟，才算可靠
    for c in BOX:
        s[f"{c}48"] = 48 * s[c] / s.MIN
    s = s.reset_index()
    # 防守数据是按球员整季的（不分球队），换队的球员每个队用同一组
    season_min = logs.groupby(["SEASON", "PLAYER_ID"]).MIN.sum()
    d48 = defense_rates(load_defense(), season_min)
    return s.merge(d48, left_on=["SEASON", "PLAYER_ID"], right_index=True, how="left")


def league_rates(s: pd.DataFrame) -> pd.DataFrame:
    """每季联盟平均（按分钟加权）的每 48 分钟数据。"""
    tot = s.groupby("SEASON")[BOX + ["MIN"]].sum()
    return pd.DataFrame({c: 48 * tot[c] / tot.MIN for c in BOX})


def league_def_rates(s: pd.DataFrame) -> pd.DataFrame:
    """每季联盟平均（按分钟加权）的每 48 分钟防守数据。"""
    out = {}
    for c in DEF:
        ok = s[f"{c}48"].notna()
        out[c] = s[ok].groupby("SEASON").apply(lambda x: np.average(x[f"{c}48"], weights=x.MIN), include_groups=False)
    return pd.DataFrame(out)


def _design(x: pd.DataFrame, lg: pd.DataFrame, lg_def: pd.DataFrame | None):
    cols = [x[f"{c}48"].to_numpy() - lg.loc[x.SEASON, c].to_numpy() for c in BOX]
    if lg_def is not None:   # 没有防守数据的球员按联盟平均算（居中后是 0）
        cols += [np.nan_to_num(x[f"{c}48"].to_numpy() - lg_def.reindex(x.SEASON)[c].to_numpy()) for c in DEF]
    return np.column_stack(cols)


def fit_weights(s: pd.DataFrame, seasons=FIT_SEASONS, with_defense=False):
    fit = s[s.SEASON.isin(seasons) & (s.MIN >= 250) & (s.GAME_MIN - s.MIN >= 250)]
    lg, lg_def = league_rates(s), (league_def_rates(s) if with_defense else None)
    X = np.column_stack([np.ones(len(fit)), _design(fit, lg, lg_def)])
    w = np.sqrt(fit.W.to_numpy())
    coef, *_ = np.linalg.lstsq(X * w[:, None], fit.ONOFF.to_numpy() * w, rcond=None)
    beta = dict(zip(BOX, coef[1:1 + len(BOX)].astype(float)))
    beta_def = dict(zip(DEF, coef[1 + len(BOX):].astype(float))) if with_defense else None
    return float(coef[0]), beta, beta_def, len(fit)


def season_values(s, intercept, beta, beta_def=None):
    """每个球员赛季的价值，每季居中（联盟按分钟加权平均 = 0）。"""
    lg, lg_def = league_rates(s), (league_def_rates(s) if beta_def else None)
    coef = np.array(list(beta.values()) + (list(beta_def.values()) if beta_def else []))
    v = intercept + _design(s, lg, lg_def) @ coef
    v = pd.Series(v, index=s.index)
    return v - s.assign(V=v).groupby("SEASON").apply(lambda x: np.average(x.V, weights=x.MIN), include_groups=False).reindex(s.SEASON).to_numpy()


def team_check(s, value, fit_seasons):
    """球队层面校准和检验：球队场均净胜分 ≈ a × 全队阵容价值。返回 (a, 拟合期相关, 2021 以后相关)。"""
    team = s.assign(VM=value * s.MIN / 48).groupby(["SEASON", "TEAM_ID"]).VM.sum().rename("lineup").to_frame()
    tg, _ = load_processed()
    tm = tg.groupby(["SEASON", "TEAM_ID"]).agg(margin=("PTS", "sum"), opp=("OPP_PTS", "sum"), gp=("GAME_ID", "size"))
    team = team.join(tm)
    lp, mp = team.lineup / team.gp, (team.margin - team.opp) / team.gp
    seasons = team.index.get_level_values("SEASON")
    f, later = seasons.isin(fit_seasons), seasons >= 2021
    a = float((lp[f] * mp[f]).sum() / (lp[f] ** 2).sum())
    return a, float(np.corrcoef(lp[f], mp[f])[0, 1]), float(np.corrcoef(lp[later], mp[later])[0, 1])


def main():
    logs = load_player_logs()
    s = season_onoff(logs)

    # 旧版：只用数据统计
    intercept, beta, _, n = fit_weights(s)
    s["VALUE"] = season_values(s, intercept, beta)
    a, r_fit, r_later = team_check(s, s.VALUE, FIT_SEASONS)

    # 防守版：数据统计 + 防守数据
    d_int, d_beta, d_def, n_def = fit_weights(s, DEF_FIT_SEASONS, with_defense=True)
    s["VALUE_DEF"] = season_values(s, d_int, d_beta, d_def)
    d_a, d_fit, d_later = team_check(s, s.VALUE_DEF, DEF_FIT_SEASONS)
    _, b_fit, b_later = team_check(s, s.VALUE, DEF_FIT_SEASONS)   # 旧版在同一段拟合期上的相关，公平对比

    p = json.loads(VALUE_PATH.read_text()) if VALUE_PATH.exists() else {}
    p.update({"intercept": intercept, "beta": beta, "team_scale": a, "fit_seasons": FIT_SEASONS,
              "def_model": {"intercept": d_int, "beta": d_beta, "beta_def": d_def, "team_scale": d_a,
                            "fit_seasons": DEF_FIT_SEASONS}})
    VALUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    VALUE_PATH.write_text(json.dumps(p, indent=2))

    print(f"旧版：{n} 个球员赛季拟合（{season_str(FIT_SEASONS[0])} ~ {season_str(FIT_SEASONS[-1])}）")
    print("  每 48 分钟多 1 次：" + "  ".join(f"{BOX_NAMES[c]} {v:+.2f}" for c, v in beta.items()))
    print(f"防守版：{n_def} 个球员赛季拟合（{season_str(DEF_FIT_SEASONS[0])} ~ {season_str(DEF_FIT_SEASONS[-1])}）")
    print("  数据统计：" + "  ".join(f"{BOX_NAMES[c]} {v:+.2f}" for c, v in d_beta.items()))
    print("  防守数据：" + "  ".join(f"{DEF_NAMES[c]} {v:+.2f}" for c, v in d_def.items()))
    print("\n球队层面检验（全队阵容价值 vs 球队场均净胜分的相关系数）：")
    print(f"  旧版    拟合期 {b_fit:.3f}   2021-22 以后（没参与拟合）{b_later:.3f}")
    print(f"  防守版  拟合期 {d_fit:.3f}   2021-22 以后（没参与拟合）{d_later:.3f}")

    s["变化"] = d_a * s.VALUE_DEF - a * s.VALUE
    cur = s[(s.SEASON == 2025) & (s.MIN >= 1500)].copy()
    cur["旧版"], cur["防守版"] = a * cur.VALUE, d_a * cur.VALUE_DEF
    show = ["NAME", "旧版", "防守版", "变化"]
    print("\n2025-26 加了防守数据以后涨得最多（出场 ≥ 1500 分钟，单位：每场分）：")
    print(cur.sort_values("变化", ascending=False)[show].head(10).round(2).to_string(index=False))
    print("\n跌得最多：")
    print(cur.sort_values("变化")[show].head(8).round(2).to_string(index=False))
    print("\n防守版价值最高：")
    print(cur.sort_values("防守版", ascending=False)[show].head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
