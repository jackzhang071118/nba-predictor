"""把原始比赛记录整理成两张表，存到 data/processed/：

- team_games.csv：每场比赛每支球队一行，带对手数据、回合数、效率、四要素
- games.csv：每场比赛一行（主队 vs 客队），给模型用

用法：python src/process.py
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RAW_DIR

BOX = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PTS", "MIN"]

# 2019-20 赛季复赛在奥兰多"园区"里打，没有真正的主场
BUBBLE_START = pd.Timestamp("2020-07-30")


def load_raw() -> pd.DataFrame:
    frames = []
    for path in sorted(RAW_DIR.glob("gamelog_*.csv")):
        df = pd.read_csv(path, dtype={"GAME_ID": str})
        df["SEASON"] = int(path.stem.split("_")[1][:4])
        frames.append(df)
    if not frames:
        raise SystemExit("data/raw 里没有数据，先运行 python src/fetch.py")
    return pd.concat(frames, ignore_index=True)


def build_team_games(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "WL"] + BOX].copy()
    df = df.rename(columns={"TEAM_ABBREVIATION": "TEAM"})
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["HOME"] = df["MATCHUP"].str.contains("vs.", regex=False)

    # 海外赛、NBA 杯拉斯维加斯赛这类中立场比赛，两队都标成 "@"。
    # 保留下来标成中立场，随便指定 TEAM_ID 小的一方当名义主队
    counts = df.groupby("GAME_ID").agg(n=("TEAM_ID", "size"), homes=("HOME", "sum"))
    neutral_ids = counts[(counts.n == 2) & (counts.homes == 0)].index
    nominal_home = df[df.GAME_ID.isin(neutral_ids)].groupby("GAME_ID").TEAM_ID.transform("min")
    df.loc[nominal_home.index, "HOME"] = df.loc[nominal_home.index, "TEAM_ID"] == nominal_home
    df["NEUTRAL_SITE"] = df.GAME_ID.isin(neutral_ids)

    # 剩下还不是"两行、一主一客"的就是真不完整，丢掉
    counts = df.groupby("GAME_ID").agg(n=("TEAM_ID", "size"), homes=("HOME", "sum"))
    bad = counts[(counts.n != 2) | (counts.homes != 1)].index
    if len(bad):
        print(f"丢掉 {len(bad)} 场数据不完整的比赛")
        df = df[~df.GAME_ID.isin(bad)]

    # 把对手的数据接到同一行
    opp = df[["GAME_ID", "TEAM_ID", "TEAM"] + BOX].rename(
        columns={c: f"OPP_{c}" for c in ["TEAM_ID", "TEAM"] + BOX})
    m = df.merge(opp, on="GAME_ID")
    m = m[m.TEAM_ID != m.OPP_TEAM_ID].copy()

    # 比赛时长：常规 48 分钟，每个加时 +5。MIN 是全队上场分钟之和（5 人 × 48 = 240）
    ot = np.maximum(0, np.round((m.MIN - 240) / 25))
    m["GAME_MIN"] = 48 + 5 * ot

    # 回合数估算（Basketball-Reference 的公式），两队各估一次取平均：
    # 出手 + 0.4×罚球 − 抢回来的前场板（按投丢的球 × 前场板率折算） + 失误
    def poss_estimate(fga, fta, fgm, tov, oreb, opp_dreb):
        orb_rate = oreb / (oreb + opp_dreb)
        return fga + 0.4 * fta - 1.07 * orb_rate * (fga - fgm) + tov

    own = poss_estimate(m.FGA, m.FTA, m.FGM, m.TOV, m.OREB, m.OPP_DREB)
    other = poss_estimate(m.OPP_FGA, m.OPP_FTA, m.OPP_FGM, m.OPP_TOV, m.OPP_OREB, m.DREB)
    m["POSS"] = (own + other) / 2
    m["PACE"] = m.POSS * 48 / m.GAME_MIN          # 折算成每 48 分钟的回合数

    # 效率：每 100 回合得分 / 丢分
    m["ORTG"] = 100 * m.PTS / m.POSS
    m["DRTG"] = 100 * m.OPP_PTS / m.POSS

    # Dean Oliver 的四要素
    m["EFG"] = (m.FGM + 0.5 * m.FG3M) / m.FGA            # 有效命中率
    m["TOV_PCT"] = m.TOV / (m.FGA + 0.44 * m.FTA + m.TOV)  # 失误率
    m["ORB_PCT"] = m.OREB / (m.OREB + m.OPP_DREB)         # 进攻篮板率
    m["FT_RATE"] = m.FTM / m.FGA                           # 罚球率
    m["FG3A_RATE"] = m.FG3A / m.FGA                        # 三分出手占比（以后分析打法用）

    m["NEUTRAL"] = m.NEUTRAL_SITE | ((m.SEASON == 2019) & (m.GAME_DATE >= BUBBLE_START))
    m = m.drop(columns="NEUTRAL_SITE")
    return m.sort_values(["GAME_DATE", "GAME_ID", "HOME"]).reset_index(drop=True)


def build_games(tg: pd.DataFrame) -> pd.DataFrame:
    h = tg[tg.HOME]
    g = pd.DataFrame({
        "GAME_ID": h.GAME_ID,
        "SEASON": h.SEASON,
        "GAME_DATE": h.GAME_DATE,
        "HOME_ID": h.TEAM_ID,
        "HOME_TEAM": h.TEAM,
        "AWAY_ID": h.OPP_TEAM_ID,
        "AWAY_TEAM": h.OPP_TEAM,
        "HOME_PTS": h.PTS,
        "AWAY_PTS": h.OPP_PTS,
        "POSS": h.POSS,
        "GAME_MIN": h.GAME_MIN,
        "PACE": h.PACE,
        "NEUTRAL": h.NEUTRAL,
    })
    g["MARGIN"] = g.HOME_PTS - g.AWAY_PTS     # 主队净胜分
    g["TOTAL"] = g.HOME_PTS + g.AWAY_PTS
    g["HOME_WIN"] = (g.MARGIN > 0).astype(int)
    return g.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def load_processed():
    """其他脚本用这个读整理好的数据。"""
    tg = pd.read_csv(PROCESSED_DIR / "team_games.csv", dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])
    g = pd.read_csv(PROCESSED_DIR / "games.csv", dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])
    return tg, g


def build_all():
    tg = build_team_games(load_raw())
    return tg, build_games(tg)


def main():
    tg, g = build_all()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tg.to_csv(PROCESSED_DIR / "team_games.csv", index=False)
    g.to_csv(PROCESSED_DIR / "games.csv", index=False)

    summary = g.groupby("SEASON").agg(
        比赛数=("GAME_ID", "size"),
        中立场=("NEUTRAL", "sum"),
        场均总分=("TOTAL", "mean"),
        场均回合=("PACE", "mean"),
    )
    summary.insert(2, "主场胜率", g[~g.NEUTRAL].groupby("SEASON").HOME_WIN.mean())
    lg = tg.groupby("SEASON").agg(pts=("PTS", "sum"), poss=("POSS", "sum"), fg3=("FG3A", "sum"), fga=("FGA", "sum"))
    summary["联盟进攻效率"] = 100 * lg.pts / lg.poss
    summary["三分出手占比"] = lg.fg3 / lg.fga
    print(summary.round(3).to_string())
    print(f"\n已保存到 {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
