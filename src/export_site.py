"""把预测导出成静态网站的数据：docs/data.json（网站本身是 docs/ 里的 index.html、style.css、app.js）。

网站不跑 Python，所以这里一次算好：未来 7 天的比赛（还没开打的同时存档）、存档过的旧比赛、
30 队的能力值和数据、任意两队的平均分差和总分、回测和真实战绩。

用法：
    python src/export_site.py                # 先跑 predict.py --refresh 更新数据
    python src/export_site.py --if-changed   # 预测、伤病、比分都没变，而且网站 3 小时内更新过，就不写文件
"""
import argparse
import json
import os
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import api
import track
from config import CURRENT_SEASON, RESULTS_DIR, ROOT, season_str
from injury import STATUS_ZH, reason_zh, report_time
from predict import typical_margin
from schedule import load_schedule

OUT = ROOT / "docs" / "data.json"
DAYS_AHEAD = 7       # 往后导出几天
KEEP_DETAIL = 7      # 打完的比赛，详情保留几天

ZH = {"ATL": "老鹰", "BKN": "篮网", "BOS": "凯尔特人", "CHA": "黄蜂", "CHI": "公牛", "CLE": "骑士", "DAL": "独行侠",
      "DEN": "掘金", "DET": "活塞", "GSW": "勇士", "HOU": "火箭", "IND": "步行者", "LAC": "快船", "LAL": "湖人",
      "MEM": "灰熊", "MIA": "热火", "MIL": "雄鹿", "MIN": "森林狼", "NOP": "鹈鹕", "NYK": "尼克斯", "OKC": "雷霆",
      "ORL": "魔术", "PHI": "76人", "PHX": "太阳", "POR": "开拓者", "SAC": "国王", "SAS": "马刺", "TOR": "猛龙",
      "UTA": "爵士", "WAS": "奇才"}


def r(x, n=1):
    return None if x is None or pd.isna(x) else round(float(x), n)


def injuries(ctx, g):
    """两队的伤病名单 [客, 主]：每人 [名字, 状态, 原因, 场均分钟, 影响几分]；src = 名单来自哪天的报告；cov = 是不是这场的。"""
    out = {"inj": [], "src": [], "cov": []}
    for side in ("away", "home"):
        t, source, covered = ctx.pr.injury_list(g[f"{side}_id"], g["date"])
        eff = dict(zip(g[f"injuries_{side}"]["球员"], g[f"injuries_{side}"]["影响（分）"]))
        out["inj"].append([[x.PLAYER_NAME, STATUS_ZH[x.STATUS], reason_zh(x.REASON), r(x.MPG, 0),
                            r(eff.get(x.PLAYER_NAME)) if covered else None] for x in t.itertuples()])
        out["src"].append(str(source) if source else None)
        out["cov"].append(bool(covered))
    return out


def margin_hist(margin):
    """模拟分差的分布：-40 到 40，每格 2 分（1–2、3–4……），单位是千分之几。没有 0（不会平局）。"""
    m = np.asarray(margin)
    k = np.sign(m) * np.minimum(np.ceil(np.abs(m) / 2), 20)
    return [r(1000 * (k == i).mean()) for i in range(-20, 21) if i != 0]


def new_game(ctx, g, sg):
    """还没打（或今天正在打）的一场，带详情。"""
    sim = api.simulate_game(ctx, g["home_id"], g["away_id"], g["neutral"])
    out = {"id": sg.gameId, "away": g["away"], "home": g["home"], "utc": sg.gameDateTimeUTC, "neutral": bool(g["neutral"]),
           "p": r(g["p_final"], 4), "pts": [r(g["away_pts"]), r(g["home_pts"])], "m": r(g["mean_margin"], 2),
           "t": r(g["exp_home_pts"] + g["exp_away_pts"]), "b2b": [g["b2b_away"], g["b2b_home"]],
           **injuries(ctx, g),
           "detail": {"pf": r(g["p_formula"], 3), "pe": r(g["p_elo"], 3), "covered": bool(g["covered_home"] and g["covered_away"]),
                      "adj": [r(g["lineup_away"]), r(g["lineup_home"])]}}
    if sim:
        q = lambda x: [int(np.percentile(x, 10)), int(np.percentile(x, 90))]  # noqa: E731
        out["detail"].update(ps=r(sim["p_home"], 3), ot=r(sim["ot"], 3), hist=margin_hist(sim["margin"]),
                             range=[q(sim["away"]), q(sim["home"])])
    return out


def logged_game(row, sg, sigma):
    """存档里的一场：用当时存下的预测，不重算。"""
    m = row.PRED_HOME_PTS - row.PRED_AWAY_PTS
    t = row.PRED_HOME_PTS + row.PRED_AWAY_PTS
    if pd.notna(row.SHOW_HOME_PTS):
        pts = [r(row.SHOW_AWAY_PTS), r(row.SHOW_HOME_PTS)]
    else:                                      # 早期存档没有显示用的比分，按同一个公式补
        tm = typical_margin(m, sigma)
        pts = [r((t - tm) / 2), r((t + tm) / 2)]
    out = {"id": row.GAME_ID, "away": row.AWAY, "home": row.HOME, "utc": sg.gameDateTimeUTC, "neutral": False,
           "p": r(row.P_HOME, 4), "pts": pts, "m": r(m, 2), "t": r(t), "b2b": [False, False], "inj": [[], []]}
    if pd.notna(row.HOME_PTS):
        out["actual"] = [int(row.AWAY_PTS), int(row.HOME_PTS)]
    return out


def build_days(ctx, sched):
    today, sigma = api.today_et(), ctx.pr.final["sigma"]
    by_id = {g.gameId: g for g in sched.itertuples()}
    old = {}
    if OUT.exists():
        old = {g["id"]: g for d in json.loads(OUT.read_text())["days"] for g in d["games"]}

    fresh = {}
    for i in range(DAYS_AHEAD + 1):
        date = today + timedelta(days=i)
        games, _ = api.day_predictions(ctx, sched, date)       # 还没开打的会自动存档
        ids = {(g.homeTeam_teamId, g.awayTeam_teamId): g for g in sched[sched.d == date].itertuples()}
        for g in games:
            sg = ids[(g["home_id"], g["away_id"])]
            if g["status"] == 1:
                fresh[sg.gameId] = (str(date), new_game(ctx, g, sg))

    days = {}
    for row in track.fill_results(sched).itertuples():
        if row.GAME_ID in fresh or row.GAME_ID not in by_id:
            continue
        g = logged_game(row, by_id[row.GAME_ID], sigma)
        prev = old.get(row.GAME_ID, {})
        for k in ("b2b", "inj", "src", "cov", "neutral"):      # 开打前导出过的标签和伤病接着用
            if k in prev:
                g[k] = prev[k]
        if "detail" in prev and row.GAME_DATE >= str(today - timedelta(days=KEEP_DETAIL)):
            g["detail"] = prev["detail"]
        days.setdefault(row.GAME_DATE, []).append(g)
    for date, g in fresh.values():
        days.setdefault(date, []).append(g)
    return [{"date": d, "games": sorted(days[d], key=lambda g: (g["utc"], g["id"]))} for d in sorted(days)]


def build_teams(ctx):
    ids = list(ctx.teams.index)
    stats = {}
    for a, h in zip(ids[::2], ids[1::2]):
        t = api.team_table(ctx, a, h)
        stats[a], stats[h] = t.iloc[:, 0], t.iloc[:, 1]
    teams = {}
    for tid in ids:
        ab, c, s = ctx.teams.TEAM_ABBREVIATION[tid], api.style_card(ctx, tid), ctx.styles.loc[tid]
        teams[ab] = {"zh": ZH[ab], "rec": stats[tid]["战绩"], "ovr": c["overall"], "rat": c["ratings"], "c": c["cluster"],
                     "like": c["similar"], "xy": [r(s.MAP_X, 2), r(s.MAP_Y, 2)], "stats": stats[tid].drop("战绩").to_dict()}
    return teams


def build_pairs(ctx):
    """任意两队：pairs[主][客] = [主队平均分差, 总分]，按全员能上场、都休息两天算。"""
    date = ctx.pr.last_date + pd.Timedelta(days=30)     # 伤病报告覆盖不到的日子 = 不算伤病
    out = {}
    for hid, home in ctx.teams.TEAM_ABBREVIATION.items():
        out[home] = {}
        for aid, away in ctx.teams.TEAM_ABBREVIATION.items():
            if hid != aid:
                x = ctx.pr.matchup(hid, aid, False, date, (2, 2), ctx.pr.lineup(hid, date)[0] - ctx.pr.lineup(aid, date)[0])
                out[home][away] = [r(x["final_margin"]), r(x["final_home_pts"] + x["final_away_pts"], 0)]
    return out


def build_model(live):
    rp = pd.read_csv(RESULTS_DIR / "ml" / "rolling_predictions.csv")
    y = (rp.MARGIN > 0).to_numpy()
    # 准确率从 ml_report.md 读：csv 里的胜率只留了 3 位小数，有十几场变成正好 50%，重算会差一点
    acc = {n.strip(): r(float(v) / 100, 3) for n, v in
           re.findall(r"^\| (.+?) +\| +([\d.]+)% \|", (RESULTS_DIR / "ml_report.md").read_text(), re.M)}
    col = lambda key: next(c for c in rp.columns if c.startswith(key))  # noqa: E731

    def loss(c):
        p = np.clip(rp[c].to_numpy(), 1e-6, 1 - 1e-6)
        return -np.where(y, np.log(p), np.log(1 - p)), acc[c.removesuffix("_胜率")]

    base, base_acc = loss(col("A 实力（岭"))
    steps = [{"name": "只看球队实力", "acc": base_acc}]
    for name, key in (("+ 赛程（背靠背、休息）", "A+B 加赛程"), ("+ 赛程 + 打法", "A+B+C 加打法"),
                      ("+ 赛程 + 打法 + 对位", "A+B+C+D 加打法对位（岭"), ("+ 赛程 + 伤病阵容", "A+B+L 加阵容（新版"),
                      ("最终模型", "A+B+L+E+R")):
        ll, a = loss(col(key))
        d = 1000 * (base - ll)
        steps.append({"name": name, "acc": a, "gain": r(d.mean()), "ci": r(1.96 * d.std(ddof=1) / np.sqrt(len(d)))})

    p = rp[col("A+B+L+E+R")].to_numpy()
    fav, hit = np.maximum(p, 1 - p), (p >= 0.5) == y
    calib = []
    for lo in np.arange(0.5, 0.95, 0.05):
        k = (fav >= lo) & (fav < (1.01 if lo > 0.89 else lo + 0.05))
        if k.sum() >= 50 and lo < 0.91:
            calib.append([r(fav[k].mean(), 3), r(hit[k].mean(), 3), int(k.sum())])
    s = track.summary(live)
    rec = {}
    if len(s):
        t = s.loc["合计"]
        rec = {"n": int(t.场数), "hit": int(t.猜对), "exp": r(t.预期猜对), "err": r(t.分差误差)}
    keep = re.search(r"^\| 赛前伤病报告 .*\| +([\d.]+) \|$", (RESULTS_DIR / "injury_report_check.md").read_text(), re.M)
    return {"n": len(rp), "keep": r(float(keep[1]), 2), "home": r(y.mean(), 4), "steps": steps, "calib": calib, "live": rec}


def check_injuries(days):
    """自动更新时的保险：今天下午 1 点以后，还没打的比赛一支队的伤病报告都没有，多半是报告格式变了，停下来不发布。"""
    now = datetime.now(ZoneInfo("America/New_York"))
    left = [g for d in days if d["date"] == str(now.date()) for g in d["games"] if "actual" not in g and "cov" in g]
    if os.environ.get("NBA_SOURCE") == "espn" and now.hour >= 13 and left and not any(any(g["cov"]) for g in left):
        raise SystemExit("今天的比赛一支队的伤病报告都没读到，先不更新网站。检查 src/injury.py")


def unchanged(new) -> bool:
    if not OUT.exists():
        return False
    old = json.loads(OUT.read_text())
    age = pd.Timestamp(new["updated"]) - pd.Timestamp(old["updated"])
    strip = lambda d: {k: v for k, v in json.loads(json.dumps(d)).items() if k not in ("updated", "report")}  # noqa: E731
    return age < pd.Timedelta(hours=3) and strip(old) == strip(new)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--if-changed", action="store_true")
    args = p.parse_args()
    ctx, sched = api.load_context(), load_schedule()
    hist, info = ctx.all_styles, ctx.style_info
    days = build_days(ctx, sched)
    check_injuries(days)
    data = {
        "report": report_time(ctx.pr.report_name()),
        "updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "season": season_str(CURRENT_SEASON),
        "through": str(ctx.pr.last_date.date()), "sigma": r(ctx.pr.final["sigma"], 2), "totalSd": api.TOTAL_SD,
        "days": days, "teams": build_teams(ctx), "pairs": build_pairs(ctx), "model": build_model(track.load()),
        "map": {"axes": info["map_axes"], "clusters": {c["id"]: c["name"] for c in info["clusters"]},
                "hist": [[r(a, 2), r(b, 2)] for (s, _), a, b in zip(hist.index, hist.MAP_X, hist.MAP_Y) if s < CURRENT_SEASON]},
    }
    if args.if_changed and unchanged(data):
        print("和网站上的一样，不用更新")
        return
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    n = sum(len(d["games"]) for d in days)
    print(f"导出 {len(days)} 天 {n} 场 → {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
