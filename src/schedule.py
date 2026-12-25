"""本赛季赛程（包括还没打的比赛），predict.py 和网页共用。"""
import os

import pandas as pd

from config import CURRENT_SEASON, RAW_DIR, season_str

SCHEDULE_PATH = RAW_DIR / f"schedule_{season_str(CURRENT_SEASON)}.csv"


def load_schedule() -> pd.DataFrame:
    """整个赛季的常规赛赛程，加一列 d = 比赛日期（美国东部时间）。
    环境变量 NBA_SOURCE=espn 时（GitHub 自动更新），读 fetch_espn.py 更新好的本地赛程，不连 stats.nba.com。"""
    if os.environ.get("NBA_SOURCE") == "espn":
        sched = pd.read_csv(SCHEDULE_PATH, dtype={"gameId": str})
        sched["d"] = pd.to_datetime(sched.d).dt.date
        return sched[sched.gameStatus != 0]          # 0 = 延期，等 ESPN 给出新日期
    from nba_api.stats.endpoints import scheduleleaguev2
    sched = scheduleleaguev2.ScheduleLeagueV2(season=season_str(CURRENT_SEASON), timeout=60).get_data_frames()[0]
    sched["d"] = pd.to_datetime(sched.gameDate, format="%m/%d/%Y %H:%M:%S").dt.date
    sched = sched[sched.gameId.str.startswith("002")].copy()
    keep = ["gameId", "d", "gameDateTimeUTC", "gameStatus", "gameStatusText", "isNeutral"]
    sched[keep + [f"{x}Team_{c}" for x in ("home", "away") for c in ("teamId", "teamTricode", "score")]].to_csv(
        SCHEDULE_PATH, index=False)
    return sched


def day_games(sched: pd.DataFrame, date) -> pd.DataFrame:
    return sched[sched.d == date]


def rest_days(sched: pd.DataFrame, tid, date) -> float:
    """按赛程表算休息天数（最多 4）。预测明天的比赛时，今天的比赛还没打完、不在数据里，所以要看赛程。"""
    prev = sched[((sched.homeTeam_teamId == tid) | (sched.awayTeam_teamId == tid)) & (sched.d < date)].d
    return 4.0 if prev.empty else float(min(4, (date - prev.max()).days))


def is_neutral(g) -> bool:
    return str(g.isNeutral).lower() in ("true", "1")


def unrecorded_finished(sched: pd.DataFrame, last_date, date) -> int:
    """已经打完、但还没收进比赛数据的场数（提醒用户更新）。"""
    return int(((sched.d > last_date) & (sched.d < date) & (sched.gameStatus == 3)).sum())
