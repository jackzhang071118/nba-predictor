"""拉取打法数据（每队每个赛季的整季汇总），存到 data/raw/style/：

- shots_<赛季>.csv：各区域的出手数和命中率，进攻端（自己投）和防守端（对手投）
- playtypes_<赛季>.csv：各种战术占全队回合的比例（POSS_PCT）和每回合得分（PPP）

战术类型数据从 2015-16 赛季开始才有。

逐回合模拟的回测还要用 snapshots/shots_<赛季>_<日期>.csv：每个月底截一次"赛季到此为止"的数据。

用法：
    python src/fetch_style.py                       # 全部赛季（已下载的会跳过，进行中的赛季总是重新拉）
    python src/fetch_style.py --start 2026          # 只拉 2026-27
    python src/fetch_style.py --snapshots 2024 2025 # 按月快照
"""
import argparse
import time

import pandas as pd
from nba_api.stats.endpoints import leaguedashteamshotlocations, synergyplaytypes

from config import CURRENT_SEASON, RAW_DIR, season_str
from fetch import with_retry

STYLE_DIR = RAW_DIR / "style"
STYLE_FIRST_SEASON = 2015

ZONES = {
    "Restricted Area": "RA",          # 合理冲撞区（篮下）
    "In The Paint (Non-RA)": "PAINT",  # 油漆区其他位置（抛投、勾手）
    "Mid-Range": "MID",               # 中投
    "Left Corner 3": "LC3",
    "Right Corner 3": "RC3",
    "Above the Break 3": "ATB3",      # 弧顶 / 45 度三分
    "Backcourt": "BACK",              # 后场（压哨超远）
    "Corner 3": "C3",                 # 底角三分（左 + 右）
}

PLAY_TYPES = ["Isolation", "Transition", "PRBallHandler", "PRRollman", "Postup",
              "Spotup", "Handoff", "Cut", "OffScreen", "OffRebound"]


def fetch_shots(year: int, side: str, date_to: str = "") -> pd.DataFrame:
    """side='Base' 是自己的出手，'Opponent' 是对手对这队的出手。
    date_to='2025-11-30' 只统计到这一天（含）为止的比赛。"""
    to = pd.Timestamp(date_to).strftime("%m/%d/%Y") if date_to else ""
    r = with_retry(f"{season_str(year)} 投篮区域 {side} {date_to}", lambda: leaguedashteamshotlocations.LeagueDashTeamShotLocations(
        season=season_str(year), season_type_all_star="Regular Season", distance_range="By Zone",
        measure_type_simple=side, per_mode_detailed="Totals", date_to_nullable=to, timeout=60,
    ).get_dict())
    rs = r["resultSets"]
    zones = rs["headers"][0]["columnNames"]
    prefix = "OPP_" if side == "Opponent" else ""
    cols = ["TEAM_ID", "TEAM_NAME"] + [f"{prefix}{ZONES[z]}_{s}" for z in zones for s in ("FGM", "FGA", "FG_PCT")]
    return pd.DataFrame(rs["rowSet"], columns=cols)


def fetch_playtypes(year: int) -> pd.DataFrame:
    frames = []
    for pt in PLAY_TYPES:
        df = with_retry(f"{season_str(year)} {pt}", lambda: synergyplaytypes.SynergyPlayTypes(
            season=season_str(year), play_type_nullable=pt, player_or_team_abbreviation="T",
            type_grouping_nullable="offensive", season_type_all_star="Regular Season",
            per_mode_simple="Totals", timeout=60,
        ).get_data_frames()[0])
        frames.append(df[["TEAM_ID", "TEAM_ABBREVIATION", "PLAY_TYPE", "POSS_PCT", "PPP", "POSS"]])
        time.sleep(0.6)
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=STYLE_FIRST_SEASON)
    p.add_argument("--end", type=int, default=CURRENT_SEASON)
    p.add_argument("--force", action="store_true")
    p.add_argument("--snapshots", type=int, nargs="+", metavar="赛季",
                   help="只拉按月快照，例如 --snapshots 2024 2025（逐回合模拟的回测要用）")
    args = p.parse_args()

    if args.snapshots:
        for year in args.snapshots:
            fetch_snapshots(year)
        return

    for year in range(max(args.start, STYLE_FIRST_SEASON), args.end + 1):
        s = season_str(year)
        if _paths(year)[0].exists() and _paths(year)[1].exists() and not args.force and year != CURRENT_SEASON:
            print(f"{s} 已存在，跳过")
            continue
        fetch_one(year)


def _paths(year):
    s = season_str(year)
    return STYLE_DIR / f"shots_{s}.csv", STYLE_DIR / f"playtypes_{s}.csv"


def fetch_one(year: int):
    STYLE_DIR.mkdir(parents=True, exist_ok=True)
    shots_path, pt_path = _paths(year)
    own = fetch_shots(year, "Base")
    time.sleep(0.6)
    opp = fetch_shots(year, "Opponent")
    own.merge(opp.drop(columns="TEAM_NAME"), on="TEAM_ID").to_csv(shots_path, index=False)
    pt = fetch_playtypes(year)
    pt.to_csv(pt_path, index=False)
    print(f"{season_str(year)}: 投篮区域 {len(own)} 队，战术类型 {pt.TEAM_ID.nunique()} 队 × {pt.PLAY_TYPE.nunique()} 种")


SNAPSHOT_DIR = STYLE_DIR / "snapshots"


def snapshot_dates(year: int):
    """10 月到 3 月每个月的最后一天。"""
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(f"{year}-10-01", f"{year + 1}-03-31", freq="ME")]


def fetch_snapshots(year: int):
    """按月快照：每个月底截一次"赛季到此为止"的投篮区域数据。
    回测时某场比赛只能用它之前最近的一次快照，这样不会偷看未来。"""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for d in snapshot_dates(year):
        path = SNAPSHOT_DIR / f"shots_{season_str(year)}_{d}.csv"
        if path.exists():
            continue
        own = fetch_shots(year, "Base", d)
        time.sleep(0.6)
        opp = fetch_shots(year, "Opponent", d)
        own.merge(opp.drop(columns="TEAM_NAME"), on="TEAM_ID").to_csv(path, index=False)
        print(f"{season_str(year)} 截至 {d}：{len(own)} 队")
        time.sleep(0.6)


if __name__ == "__main__":
    main()
