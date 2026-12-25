"""用 ESPN 的公开数据补上最新的比赛（给 GitHub 自动更新用：stats.nba.com 会挡云服务器，ESPN 不会）。

- 赛程：data/raw/schedule_<赛季>.csv 是从 NBA 官方存下来的，这里更新开赛时间、状态和比分
- 刚打完的比赛：按官方数据的格式，补进 gamelog（球队）和 playerlog（球员）
- 在自己电脑上跑 predict.py --refresh 时，会整个换回 NBA 官方的数据
- 打法数据（出手区域、进攻方式）ESPN 没有，只在自己电脑上更新；它不参与最终模型的胜率

用法：python src/fetch_espn.py
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from config import CURRENT_SEASON, PROCESSED_DIR, RAW_DIR, season_str
from injury import norm
from schedule import SCHEDULE_PATH

API = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
ET = ZoneInfo("America/New_York")
ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
GAMELOG = RAW_DIR / f"gamelog_{season_str(CURRENT_SEASON)}.csv"
PLAYERLOG = RAW_DIR / "players" / f"playerlog_{season_str(CURRENT_SEASON)}.csv"
DAYS_AHEAD = 8
NEW_ID = 90_000_000      # 官方数据里还没有的新球员：用 ESPN 的 ID 加上这个数


def get(path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(API + path, timeout=30) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def scoreboard(start, end) -> list[dict]:
    """start 到 end（含）每场比赛：日期（美东）、主客队、状态（1 没打 / 2 进行中 / 3 打完）、比分。"""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(4) as ex:
        boards = list(ex.map(lambda d: get(f"scoreboard?dates={d:%Y%m%d}")["events"], days))
    out = []
    for e in {e["id"]: e for b in boards for e in b}.values():
        c = e["competitions"][0]
        t = {x["homeAway"]: x for x in c["competitors"]}
        s = c["status"]["type"]
        utc = pd.Timestamp(e["date"])
        out.append({"espn": e["id"], "utc": utc, "date": utc.tz_convert(ET).date(),
                    "home": abbr(t["home"]), "away": abbr(t["away"]),
                    "status": {"pre": 1, "in": 2}.get(s["state"], 3 if s["completed"] else 0),   # 0 = 延期或取消
                    "text": s["shortDetail"], "home_pts": int(t["home"].get("score") or 0),
                    "away_pts": int(t["away"].get("score") or 0), "periods": len(t["home"].get("linescores", []))})
    return out


def abbr(side) -> str:
    a = side["team"]["abbreviation"]
    return ABBR.get(a, a)


def update_schedule(sched: pd.DataFrame, games: list[dict]) -> list[tuple[str, dict]]:
    """把 ESPN 的状态、比分、改期写进赛程表。返回 [(官方 GAME_ID, ESPN 的比赛)]。"""
    matched = []
    listed = {(g["date"], g["home"], g["away"]) for g in games}
    first, last = min(g["date"] for g in games), max(g["date"] for g in games)
    # 改期的比赛：赛程表上的那天 ESPN 已经没有这场了，或者标了延期
    gone = [s == 0 or (s != 3 and first <= d <= last and (d, h, a) not in listed) for s, d, h, a in
            zip(sched.gameStatus, sched.d, sched.homeTeam_teamTricode, sched.awayTeam_teamTricode)]
    for g in games:
        same = sched[(sched.homeTeam_teamTricode == g["home"]) & (sched.awayTeam_teamTricode == g["away"])]
        hit = same[same.d == g["date"]]
        if hit.empty and g["status"] != 0:
            hit = same[pd.Series(gone, index=sched.index)[same.index]]
        if hit.empty:
            continue                       # 季前赛、全明星、NBA 杯决赛这类不算常规赛的
        i = hit.index[0]
        if g["status"] in (0, 1) and sched.gameStatus[i] == 3:
            continue
        sched.loc[i, ["d", "gameDateTimeUTC", "gameStatus", "gameStatusText", "homeTeam_score", "awayTeam_score"]] = [
            g["date"], g["utc"].strftime("%Y-%m-%dT%H:%M:%SZ"), g["status"], g["text"], g["home_pts"], g["away_pts"]]
        matched.append((sched.gameId[i], g))
    return matched


def box(gid: str, g: dict, neutral: bool, teams: pd.DataFrame, ids: "PlayerIds"):
    """一场打完的比赛 → (2 行球队数据, 每个上场球员一行)，列名和官方数据一样。"""
    b = get(f"summary?event={g['espn']}")["boxscore"]
    pts = {g["home"]: g["home_pts"], g["away"]: g["away_pts"]}
    team_rows, player_rows = [], []
    for t in b["teams"]:
        a, s = abbr(t), {x["name"]: x["displayValue"] for x in t["statistics"]}
        opp = g["away"] if a == g["home"] else g["home"]
        info = {"SEASON_ID": 20000 + CURRENT_SEASON, "TEAM_ID": teams.TEAM_ID[a], "TEAM_ABBREVIATION": a,
                "TEAM_NAME": teams.TEAM_NAME[a], "GAME_ID": gid, "GAME_DATE": str(g["date"]),
                "MATCHUP": f"{a} vs. {opp}" if a == g["home"] and not neutral else f"{a} @ {opp}",
                "WL": "W" if pts[a] > pts[opp] else "L"}
        team_rows.append({**info, "MIN": 240 + 25 * max(0, g["periods"] - 4), **shooting(s),
                          "OREB": int(s["offensiveRebounds"]), "DREB": int(s["defensiveRebounds"]),
                          "REB": int(s["offensiveRebounds"]) + int(s["defensiveRebounds"]), "AST": int(s["assists"]),
                          "STL": int(s["steals"]), "BLK": int(s["blocks"]), "TOV": int(s["totalTurnovers"]),
                          "PF": int(s["fouls"]), "PTS": pts[a], "PLUS_MINUS": pts[a] - pts[opp], "VIDEO_AVAILABLE": 0})
        side = next(p for p in b["players"] if abbr(p) == a)["statistics"][0]
        for p in side["athletes"]:
            s = dict(zip(side["keys"], p["stats"]))
            if p.get("didNotPlay") or not s.get("minutes", "").isdigit():
                continue
            name = p["athlete"]["displayName"]
            pid, name = ids.find(name, info["TEAM_ID"], p["athlete"]["id"])
            player_rows.append({**info, "PLAYER_ID": pid, "PLAYER_NAME": name, "MIN": int(s["minutes"]), **shooting(s),
                                "OREB": int(s["offensiveRebounds"]), "DREB": int(s["defensiveRebounds"]),
                                "REB": int(s["rebounds"]), "AST": int(s["assists"]), "STL": int(s["steals"]),
                                "BLK": int(s["blocks"]), "TOV": int(s["turnovers"]), "PF": int(s["fouls"]),
                                "PTS": int(s["points"]), "PLUS_MINUS": int(s["plusMinus"]), "VIDEO_AVAILABLE": 0})
    return team_rows, player_rows


def shooting(s) -> dict:
    out = {}
    for key, name in (("fieldGoals", "FG"), ("threePointFieldGoals", "FG3"), ("freeThrows", "FT")):
        m, a = map(int, s[f"{key}Made-{key}Attempted"].split("-"))
        out |= {f"{name}M": m, f"{name}A": a, f"{name}_PCT": round(m / a, 3) if a else None}
    return out


class PlayerIds:
    """按名字找官方球员 ID：先找同队的，再找全联盟的；去掉 Jr.、III 这类后缀再试一次。"""
    SUFFIX = ("jr", "sr", "ii", "iii", "iv")

    def __init__(self, logs: pd.DataFrame):
        last = logs.sort_values("GAME_DATE").drop_duplicates("PLAYER_ID", keep="last")
        self.rows = [(norm(n), self.short(n), t, i, n) for n, t, i in
                     zip(last.PLAYER_NAME, last.TEAM_ID, last.PLAYER_ID)][::-1]
        self.new = []

    def short(self, name):
        words = name.replace(".", "").split()
        return norm(" ".join(words[:-1] if words[-1].lower() in self.SUFFIX else words))

    def find(self, name, team, espn_id):
        full, short = norm(name), self.short(name)
        for test in (lambda r: r[0] == full and r[2] == team, lambda r: r[1] == short and r[2] == team,
                     lambda r: r[0] == full, lambda r: r[1] == short):
            hit = next((r for r in self.rows if test(r)), None)
            if hit:
                return hit[3], hit[4]
        self.new.append(name)
        return NEW_ID + int(espn_id), name


def main():
    from players import PLAYERS_DIR
    from process import build_all
    sched = pd.read_csv(SCHEDULE_PATH, dtype={"gameId": str})
    sched["d"] = pd.to_datetime(sched.d).dt.date
    log = pd.read_csv(GAMELOG, dtype={"GAME_ID": str})
    plog = pd.read_csv(PLAYERLOG, dtype={"GAME_ID": str})
    prev = pd.read_csv(PLAYERS_DIR / f"playerlog_{season_str(CURRENT_SEASON - 1)}.csv", dtype={"GAME_ID": str})
    teams = log.drop_duplicates("TEAM_ABBREVIATION").set_index("TEAM_ABBREVIATION")
    ids = PlayerIds(pd.concat([prev, plog])[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_DATE"]])

    last = pd.Timestamp(log.GAME_DATE.max()).date()
    today = datetime.now(ET).date()
    matched = update_schedule(sched, scoreboard(last - timedelta(days=3), today + timedelta(days=DAYS_AHEAD)))
    neutral = sched.set_index("gameId").isNeutral.astype(str).str.lower().isin(("true", "1"))
    # 只收昨天及以前的（原因见 predict.py 的 refresh）；当天打完的比分在赛程表里，网站照样会显示
    todo = [(gid, g) for gid, g in matched if g["status"] == 3 and g["date"] < today and gid not in set(log.GAME_ID)]
    with ThreadPoolExecutor(6) as ex:
        done = list(ex.map(lambda x: box(*x, bool(neutral[x[0]]), teams, ids), todo))
    sched.to_csv(SCHEDULE_PATH, index=False)
    if done:
        for path, old, rows in ((GAMELOG, log, [r for t, _ in done for r in t]),
                                (PLAYERLOG, plog, [r for _, p in done for r in p])):
            pd.concat([old, pd.DataFrame(rows).reindex(columns=old.columns)], ignore_index=True).to_csv(path, index=False)
    tg, games = build_all()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tg.to_csv(PROCESSED_DIR / "team_games.csv", index=False)
    games.to_csv(PROCESSED_DIR / "games.csv", index=False)
    print(f"从 ESPN 补了 {len(done)} 场打完的比赛，赛程对上 {len(matched)} 场"
          + (f"，新球员：{'、'.join(sorted(set(ids.new)))}" if ids.new else ""))


if __name__ == "__main__":
    main()
