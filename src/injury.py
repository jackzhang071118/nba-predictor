"""NBA 官方伤病报告：下载、解析、对应到球员 ID。

来源：NBA 官方每 15 分钟更新一次的 PDF
    https://ak-static.cms.nba.com/referee/injury/Injury-Report_<日期>_<时>_<分><AM/PM>.pdf
下载到 data/raw/injury/，用 pdfplumber 读文字再解析。报告里会提前列出第二天的比赛。

状态 → 上场概率：Out 0、Doubtful 0.25、Questionable 0.5、Probable 0.9、Available 1

用法：python src/injury.py   # 下载今天最新的报告，打印解析结果
"""
import re
import unicodedata
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from config import RAW_DIR

INJURY_DIR = RAW_DIR / "injury"
URL = "https://ak-static.cms.nba.com/referee/injury/{name}"
PLAY_PROB = {"Out": 0.0, "Doubtful": 0.25, "Questionable": 0.5, "Probable": 0.9, "Available": 1.0}
STATUS_ZH = {"Out": "缺阵", "Doubtful": "大概率缺阵", "Questionable": "出战成疑", "Probable": "大概率出战",
             "Available": "可以出战"}

_DATE = re.compile(r"^(\d{2}/\d{2}/\d{4})\s+")
_TIME_MATCHUP = re.compile(r"^\d{2}:\d{2}\(ET\)\s+([A-Z]{3}@[A-Z]{3})\s*")
_PLAYER = re.compile(r"^([^\s,]+,[^\s]+)\s+(Out|Questionable|Doubtful|Probable|Available)\b\s*(.*)$")


def norm(name: str) -> str:
    """去掉重音、空格和标点，转小写：'Nikola Jokić' 和 'Jokic,Nikola' 都变成 'nikolajokic'。"""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    if "," in s:                      # 报告里是"姓,名"
        last, first = s.split(",", 1)
        s = first + last
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _report_name(t: datetime) -> str:
    return f"Injury-Report_{t:%Y-%m-%d}_{t:%I}_{t:%M}{t:%p}.pdf"


def download_latest(now: datetime | None = None, max_back_hours: int = 30):
    """从现在往前，每 15 分钟试一次，找到最新的一份报告。返回本地路径（找不到返回 None）。"""
    now = now or datetime.now(ZoneInfo("America/New_York"))
    t = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    INJURY_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(max_back_hours * 4):
        name = _report_name(t)
        path = INJURY_DIR / name
        if path.exists():
            return path
        req = urllib.request.Request(URL.format(name=name), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.status == 200 and r.headers.get_content_type() == "application/pdf":
                    path.write_bytes(r.read())
                    return path
        except Exception:
            pass
        t -= timedelta(minutes=15)
    return None


def parse(path, team_names: dict) -> pd.DataFrame:
    """team_names：去空格小写的队名（如 'milwaukeebucks'）-> TEAM_ID。"""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        lines = "\n".join(p.extract_text() or "" for p in pdf.pages).split("\n")
    rows, date, matchup, team = [], None, None, None
    for line in lines:
        line = line.strip()
        if not line or line.startswith(("Injury Report:", "GameDate", "Page")):
            continue
        if m := _DATE.match(line):
            date, line = pd.to_datetime(m.group(1)), line[m.end():]
        if m := _TIME_MATCHUP.match(line):
            matchup, line = m.group(1), line[m.end():]
        first = line.split(" ", 1)[0]
        if norm(first) in team_names:          # 一行开头是队名
            team, line = team_names[norm(first)], line[len(first):].strip()
        if m := _PLAYER.match(line):
            rows.append({"GAME_DATE": date, "MATCHUP": matchup, "TEAM_ID": team, "NAME": m.group(1),
                         "KEY": norm(m.group(1)), "STATUS": m.group(2), "REASON": m.group(3)})
    return pd.DataFrame(rows)


def attach_player_ids(report: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """按名字对应球员 ID；同名时优先最近为这支队打过球的。"""
    recent = logs.sort_values("GAME_DATE").drop_duplicates("PLAYER_ID", keep="last")
    recent = recent.assign(KEY=recent.PLAYER_NAME.map(norm))[["KEY", "PLAYER_ID", "TEAM_ID", "PLAYER_NAME"]]
    ids, names = [], []
    for r in report.itertuples():
        hit = recent[recent.KEY == r.KEY]
        if len(hit) > 1 and (hit.TEAM_ID == r.TEAM_ID).any():
            hit = hit[hit.TEAM_ID == r.TEAM_ID]
        ids.append(hit.PLAYER_ID.iloc[0] if len(hit) else None)
        names.append(hit.PLAYER_NAME.iloc[0] if len(hit) else r.NAME)
    return report.assign(PLAYER_ID=ids, PLAYER_NAME=names, P_PLAY=report.STATUS.map(PLAY_PROB))


def team_name_map(team_games_raw: pd.DataFrame) -> dict:
    return {norm(n): tid for n, tid in team_games_raw[["TEAM_NAME", "TEAM_ID"]].drop_duplicates().itertuples(index=False)}


def load_report(logs: pd.DataFrame):
    """下载并解析今天最新的报告。返回 (报告表, 报告文件名)；下载失败返回 (空表, None)。"""
    from config import CURRENT_SEASON, season_str
    path = download_latest()
    if path is None:
        return pd.DataFrame(), None
    raw = pd.read_csv(RAW_DIR / f"gamelog_{season_str(CURRENT_SEASON)}.csv")
    rep = parse(path, team_name_map(raw))
    return (attach_player_ids(rep, logs) if len(rep) else rep), path.name


if __name__ == "__main__":
    from config import CURRENT_SEASON
    from players import load_player_logs
    logs = load_player_logs(seasons=[CURRENT_SEASON - 1, CURRENT_SEASON])
    rep, name = load_report(logs)
    if name is None:
        raise SystemExit("没找到伤病报告")
    print(f"{name}：{len(rep)} 条，{rep.TEAM_ID.nunique()} 支队，没对上球员 ID 的 {rep.PLAYER_ID.isna().sum()} 条")
    print(rep.STATUS.value_counts().to_string())
    print(rep[["GAME_DATE", "MATCHUP", "PLAYER_NAME", "STATUS", "REASON"]].head(12).to_string(index=False))
    miss = rep[rep.PLAYER_ID.isna()]
    if len(miss):
        print("没对上的：", ", ".join(miss.NAME))
