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
# 同一时间开打的第二场起，报告不再重复写时间，所以时间可有可无
_TIME_MATCHUP = re.compile(r"^(?:\d{2}:\d{2}\(ET\)\s+)?([A-Z]{3}@[A-Z]{3})\s*")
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
    rows, date, matchup, team, ahead = [], None, None, None, ""
    for line in lines:
        line = line.strip()
        if not line or line.startswith(("Injury Report:", "GameDate", "Page")):
            continue
        # 原因太长会折行：前半截在球员上面一行，后半截在下面一行
        if line.startswith("Injury/Illness"):
            ahead = line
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
                         "KEY": norm(m.group(1)), "STATUS": m.group(2), "REASON": m.group(3) or ahead})
            ahead = ""
        elif rows and line and "NOTYETSUBMITTED" not in line:
            rows[-1]["REASON"] += line
    return pd.DataFrame(rows)


# 原因翻成中文：左右 + 部位 + 伤情（按顺序找第一个对上的）
_PARTS = [("achilles", "跟腱"), ("hamstring", "腿筋"), ("quad", "股四头肌"), ("adductor", "内收肌"), ("groin", "腹股沟"),
          ("acl", "膝前十字韧带"), ("mcl", "膝内侧韧带"), ("meniscus", "膝半月板"), ("patella", "髌腱"), ("knee", "膝"),
          ("ankle", "脚踝"), ("calf", "小腿"), ("plantar", "足底筋膜"), ("metatarsal", "跖骨"), ("metacarpal", "掌骨"),
          ("toe", "脚趾"), ("heel", "脚跟"), ("foot", "脚"), ("tibia", "胫骨"), ("fibula", "腓骨"), ("shin", "胫骨"),
          ("rotator", "肩袖"), ("shoulder", "肩"), ("elbow", "肘"), ("wrist", "手腕"), ("thumb", "拇指"), ("finger", "手指"),
          ("hand", "手"), ("hip", "髋"), ("sciatica", "坐骨神经"), ("back", "背"), ("lumbar", "腰椎"), ("neck", "颈"),
          ("cervical", "颈"), ("oblique", "腹斜肌"), ("pubalgia", "腹股沟"), ("abdom", "腹部"), ("pectoral", "胸肌"),
          ("rib", "肋骨"), ("concussion", "脑震荡"), ("nasal", "鼻骨"), ("orbital", "眼眶"), ("face", "面部"), ("eye", "眼"),
          ("wisdom", "智齿"), ("thigh", "大腿"), ("leg", "腿")]
_KINDS = [("surgery", "手术"), ("repair", "手术"), ("arthroscopy", "手术"), ("fracture", "骨折"), ("rupture", "撕裂"),
          ("tear", "撕裂"), ("torn", "撕裂"), ("sprain", "扭伤"), ("strain", "拉伤"), ("contusion", "挫伤"), ("bruise", "挫伤"),
          ("tendin", "肌腱炎"), ("fasciitis", "炎"), ("inflammation", "发炎"), ("spasm", "痉挛"), ("soreness", "酸痛"),
          ("tightness", "发紧"), ("impingement", "撞击"), ("management", "伤病管理"), ("recovery", "恢复中")]
_OTHER = [("gleague", "发展联盟"), ("notwithteam", "没有随队"), ("personal", "个人原因"), ("suspension", "禁赛"),
          ("rest", "轮休"), ("coach", "教练决定"), ("trade", "交易"), ("illnessillness", "生病")]


def reason_zh(reason: str) -> str:
    t = re.sub(r"[^a-z0-9]", "", reason.lower())
    for k, zh in _OTHER:
        if t.startswith(k) or (k == "illnessillness" and t.endswith(k)):
            return zh
    t = t.removeprefix("injuryillness")
    find = lambda table: next((zh for k, zh in table if k in t), "")  # noqa: E731
    part, kind = find(_PARTS), find(_KINDS)
    side = "左" if "left" in t else "右" if "right" in t else ""
    if not part:
        return kind
    if part.endswith("腱") and kind == "肌腱炎":
        kind = "炎"
    return side + part + (kind or ("" if part == "脑震荡" else "伤"))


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


def recent_reports(logs: pd.DataFrame, days: int = 6) -> pd.DataFrame:
    """每队最近一次出现在报告里的名单（官方报告一般只有当天和第二天的比赛）。只用来显示，不改胜率：
    用 2025-26 回测过，拿旧报告推后面的比赛，并不比按全员能上场算更准。"""
    from config import CURRENT_SEASON, season_str
    teams = team_name_map(pd.read_csv(RAW_DIR / f"gamelog_{season_str(CURRENT_SEASON)}.csv"))
    now, found = datetime.now(ZoneInfo("America/New_York")), []
    seen = set()
    for i in range(days):
        end = now if i == 0 else (now - timedelta(days=i)).replace(hour=23, minute=45)
        path = download_latest(end, 30 if i == 0 else 3)
        rep = parse(path, teams) if path else pd.DataFrame()
        if len(rep):
            rep = rep[~rep.TEAM_ID.isin(seen)]
            rep = rep[rep.GAME_DATE == rep.groupby("TEAM_ID").GAME_DATE.transform("max")]
            found.append(rep)
            seen |= set(rep.TEAM_ID)
        if len(seen) == len(teams):
            break
    return attach_player_ids(pd.concat(found, ignore_index=True), logs) if found else pd.DataFrame()


def report_time(name: str | None) -> str | None:
    """'Injury-Report_2026-12-24_10_15PM.pdf' → '12/24 10:15 PM'（美东）。"""
    m = re.search(r"_\d{4}-(\d\d)-(\d\d)_(\d\d)_(\d\d)([AP]M)", name or "")
    return f"{int(m[1])}/{int(m[2])} {int(m[3])}:{m[4]} {m[5]}" if m else None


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
