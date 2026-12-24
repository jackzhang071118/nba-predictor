"""拉取每个赛季的球员逐场数据（每场比赛每个上场球员一行），存到 data/raw/players/。
没上场的球员（伤病、轮休、教练没让上）不会出现在当场的记录里，这正好用来判断谁缺阵。

另外拉防守数据（整季汇总，2015-16 起）：defense_<赛季>.csv
- 追踪数据（hustle）：干扰投篮、破坏传球、制造进攻犯规、抢地板球、防守卡位
- 防守对位：被他防守的出手数、命中率，以及这些出手者平时的命中率

用法：
    python src/fetch_players.py               # 全部赛季（已下载的会跳过，进行中的赛季总是重新拉）
    python src/fetch_players.py --start 2026  # 只拉 2026-27
"""
import argparse
import time

from nba_api.stats.endpoints import leaguedashptdefend, leaguegamelog, leaguehustlestatsplayer

from config import CURRENT_SEASON, FIRST_SEASON, RAW_DIR, season_str
from fetch import with_retry

PLAYERS_DIR = RAW_DIR / "players"


def fetch_player_season(year: int):
    return with_retry(f"{season_str(year)} 球员", lambda: leaguegamelog.LeagueGameLog(
        season=season_str(year), season_type_all_star="Regular Season",
        player_or_team_abbreviation="P", timeout=90,
    ).get_data_frames()[0])


def fetch_one(year: int):
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_player_season(year)
    df.to_csv(PLAYERS_DIR / f"playerlog_{season_str(year)}.csv", index=False)
    print(f"{season_str(year)}: {len(df)} 行，{df.PLAYER_ID.nunique()} 名球员")


DEFENSE_FIRST_SEASON = 2015


def fetch_defense(year: int):
    s = season_str(year)
    h = with_retry(f"{s} 追踪数据", lambda: leaguehustlestatsplayer.LeagueHustleStatsPlayer(
        season=s, per_mode_time="Totals", timeout=90).get_data_frames()[0])
    time.sleep(0.8)
    d = with_retry(f"{s} 防守对位", lambda: leaguedashptdefend.LeagueDashPtDefend(
        season=s, defense_category="Overall", per_mode_simple="Totals", timeout=90).get_data_frames()[0])
    h = h[["PLAYER_ID", "PLAYER_NAME", "MIN", "CONTESTED_SHOTS", "DEFLECTIONS", "CHARGES_DRAWN",
           "LOOSE_BALLS_RECOVERED", "DEF_BOXOUTS"]]
    d = d.rename(columns={"CLOSE_DEF_PERSON_ID": "PLAYER_ID"})[["PLAYER_ID", "D_FGM", "D_FGA", "NORMAL_FG_PCT"]]
    out = h.merge(d, on="PLAYER_ID", how="outer")
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PLAYERS_DIR / f"defense_{s}.csv", index=False)
    print(f"{s} 防守数据：{len(out)} 名球员")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=FIRST_SEASON)
    p.add_argument("--end", type=int, default=CURRENT_SEASON)
    p.add_argument("--defense", action="store_true", help="只拉防守数据")
    args = p.parse_args()
    if args.defense:
        for year in range(max(args.start, DEFENSE_FIRST_SEASON), args.end + 1):
            if (PLAYERS_DIR / f"defense_{season_str(year)}.csv").exists() and year != CURRENT_SEASON:
                continue
            fetch_defense(year)
            time.sleep(0.8)
        return
    for year in range(args.start, args.end + 1):
        if (PLAYERS_DIR / f"playerlog_{season_str(year)}.csv").exists() and year != CURRENT_SEASON:
            print(f"{season_str(year)} 已存在，跳过")
            continue
        fetch_one(year)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
