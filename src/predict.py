"""用截至现在的数据预测比赛。

用法：
    python src/predict.py                      # 预测今天（美国东部时间）的全部比赛
    python src/predict.py --date 2026-12-25    # 预测某一天的全部比赛
    python src/predict.py BOS NYK              # 单场详细对比：BOS 客场打 NYK（先写客队，再写主队）
    python src/predict.py BOS NYK --neutral    # 中立场
    python src/predict.py BOS NYK --chart      # 顺便画两队对比雷达图
    加 --refresh 会先重新拉一遍本赛季最新数据（比赛数据和打法数据）

需要先跑过 python src/evaluate.py（它会生成 results/params.json）。
"""
import argparse
import json
import os
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from scipy.stats import norm

import model_elo as elo
import model_formula as formula
from config import CURRENT_SEASON, FINAL_MODEL_PATH, PARAMS_PATH, PROCESSED_DIR, RAW_DIR, season_str
from process import build_all, load_processed
from injury import STATUS_ZH
from ratings import RatingParams, current_ratings


def refresh():
    from fetch import fetch_season
    print(f"重新拉取 {season_str(CURRENT_SEASON)} 赛季数据 ...")
    df = fetch_season(CURRENT_SEASON)
    # 只收昨天及以前的：当天早场先收进来的话，晚上的比赛就会被当成"已经过去的一天"，丢掉伤病调整
    df = df[df.GAME_DATE < str(datetime.now(ZoneInfo("America/New_York")).date())]
    df.to_csv(RAW_DIR / f"gamelog_{season_str(CURRENT_SEASON)}.csv", index=False)
    tg, g = build_all()
    tg.to_csv(PROCESSED_DIR / "team_games.csv", index=False)
    g.to_csv(PROCESSED_DIR / "games.csv", index=False)

    import fetch_style
    import style
    print("重新拉取本赛季打法数据 ...")
    fetch_style.fetch_one(CURRENT_SEASON)
    style.build(verbose=False)

    import fetch_players
    print("重新拉取本赛季球员数据 ...")
    fetch_players.fetch_one(CURRENT_SEASON)


def load_params():
    if not PARAMS_PATH.exists():
        raise SystemExit("没有找到 results/params.json，先运行 python src/evaluate.py")
    p = json.loads(PARAMS_PATH.read_text())
    return RatingParams(**p["ratings"]), formula.FormulaParams(**p["formula"]), elo.EloParams(**p["elo"])


def typical_margin(mu, sigma):
    """看好的一方赢的话，通常赢几分：E[分差 | 看好的一方赢]（分差 ~ 正态(mu, sigma)）。
    预测的"平均分差"会往 0 缩（两队都可能赢，互相抵消），回测平均只有 5.5 分，实际赢球一方平均赢 12.4 分；
    这个条件期望回测平均 13.1 分，更像一场真实比赛的比分。胜率不受影响。"""
    z = mu / sigma
    if mu >= 0:
        return mu + sigma * norm.pdf(z) / norm.cdf(z)
    return mu - sigma * norm.pdf(z) / norm.cdf(-z)


class Predictor:
    def __init__(self):
        self.tg, self.games = load_processed()
        rp, self.fp, self.ep = load_params()
        self.tracker = current_ratings(self.games, CURRENT_SEASON, rp)
        _, self.elo = elo.run(self.games, self.ep)
        cur = self.tg[self.tg.SEASON == CURRENT_SEASON]
        self.ids = dict(zip(cur.TEAM, cur.TEAM_ID))
        self.last_date = cur.GAME_DATE.max()
        # 第五阶段的最终模型（实力 + 赛程），没跑过 ml.py 就没有
        self.final = pickle.loads(FINAL_MODEL_PATH.read_bytes()) if FINAL_MODEL_PATH.exists() else None
        self._strengths = {}

    def team_id(self, abbr):
        abbr = abbr.upper()
        if abbr not in self.ids:
            raise SystemExit(f"不认识 {abbr}。可用的球队：{' '.join(sorted(self.ids))}")
        return self.ids[abbr]

    def rest(self, tid, date):
        """date 这天开打前休息了几天（最多算 4 天）。1 = 背靠背。"""
        t = self.tg[(self.tg.SEASON == CURRENT_SEASON) & (self.tg.TEAM_ID == tid) & (self.tg.GAME_DATE < date)]
        return 4.0 if t.empty else float(min(4, (date - t.GAME_DATE.max()).days))

    def matchup(self, home_id, away_id, neutral=False, date=None, rest=None, lineup_adj=0.0, strength=None):
        """rest=(主队休息天数, 客队休息天数)；不给的话按已打完的比赛算。
        lineup_adj：主队阵容调整 − 客队阵容调整（伤病），见 lineup()。"""
        lg_ortg, lg_pace = self.tracker.league()
        h = self.tracker.team(home_id)
        a = self.tracker.team(away_id)
        row = pd.DataFrame([{
            "H_ORTG": h[0], "H_DRTG": h[1], "H_PACE": h[2],
            "A_ORTG": a[0], "A_DRTG": a[1], "A_PACE": a[2],
            "LG_ORTG": lg_ortg, "LG_PACE": lg_pace, "NEUTRAL": neutral,
        }])
        f = formula.predict(row, self.fp).iloc[0]
        eh, ea = self.elo.get(home_id, 1500.0), self.elo.get(away_id, 1500.0)
        e_p = 1 / (1 + 10 ** (-(eh - ea + (0 if neutral else self.ep.hca)) / 400))
        out = {"h": h, "a": a, "formula": f, "elo_h": eh, "elo_a": ea, "elo_p": e_p,
               "avg_p": (f.p_home + e_p) / 2}
        if self.final is not None and date is not None:
            _, raw_h, raw_a = formula.raw_scores(row)
            rest_h, rest_a = rest if rest else (self.rest(home_id, date), self.rest(away_id, date))
            x = pd.DataFrame([{"formula_margin": float(raw_h.iloc[0] - raw_a.iloc[0]), "elo_diff": eh - ea,
                               "home": 0.0 if neutral else 1.0, "rest_h": rest_h, "rest_a": rest_a,
                               "b2b_h": float(rest_h == 1), "b2b_a": float(rest_a == 1),
                               "lineup_adj": lineup_adj}])
            cols = self.final["cols"]
            if "adj_net" in cols:          # 对手调整评分（主 − 客）
                adj = self.adjusted(date)
                x["adj_net"] = adj.get(home_id, 0.0) - adj.get(away_id, 0.0)
            if "lineup_strength" in cols:  # 今晚阵容的球员价值总和（主 − 客）
                x["lineup_strength"] = (strength if strength is not None
                                        else self.strength(home_id, date) - self.strength(away_id, date))
            x = x[cols]
            margin = float(self.final["model"].predict(x)[0])
            tm = typical_margin(margin, self.final["sigma"])
            out.update(final_margin=margin, final_p=float(norm.cdf(margin / self.final["sigma"])),
                       final_home_pts=(f.pred_total + margin) / 2, final_away_pts=(f.pred_total - margin) / 2,
                       show_home_pts=(f.pred_total + tm) / 2, show_away_pts=(f.pred_total - tm) / 2,
                       b2b_h=rest_h == 1, b2b_a=rest_a == 1)
        return out

    def adjusted(self, date):
        """对手调整 + 近期加权的评分，按 date 算（第一次用到时才算）。"""
        key = pd.Timestamp(date)
        if getattr(self, "_adj_key", None) != key:
            from adjusted import current_ratings, load_params
            self._adj = current_ratings(self.games[self.games.SEASON >= CURRENT_SEASON - 2], load_params(), key)
            self._adj_key = key
        return self._adj

    def strength(self, tid, date):
        """今晚阵容实力：上场的人按 价值 × 预计分钟 加起来（每场分）。算 lineup() 时顺便算好。"""
        key = (tid, pd.Timestamp(date))
        if key not in self._strengths:
            self.lineup(tid, date)
        return self._strengths[key]

    def _lineups(self):
        """球员数据 + 今天最新的官方伤病报告（第一次用到时才加载）。"""
        if not hasattr(self, "_lu"):
            from injury import load_report
            from lineup import run
            from players import load_player_logs
            logs = load_player_logs(seasons=[CURRENT_SEASON - 1, CURRENT_SEASON])
            tracker = run(logs, [CURRENT_SEASON])
            try:
                report, name = load_report(logs)
            except Exception as e:          # 报告下载或解析出问题，不影响其他预测
                if os.environ.get("NBA_SOURCE") == "espn":
                    raise                    # 自动更新时宁可停下，也不能把网站换成没算伤病的预测
                print(f"（伤病报告读取失败：{e}）")
                report, name = pd.DataFrame(), None
            names = logs.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID").PLAYER_NAME
            self._lu = (tracker, report, name, names)
            self._logs = logs
        return self._lu

    def lineup(self, tid, date):
        """按伤病报告算这队今晚的阵容调整。返回 (调整分, 报告上这队的球员明细, 报告是否覆盖)。"""
        tracker, report, _, names = self._lineups()
        listed = pd.DataFrame()
        if len(report):
            listed = report[(report.TEAM_ID == tid) & (report.GAME_DATE == date) & report.PLAYER_ID.notna()]
        minutes = tracker.live_minutes(tid, dict(zip(listed.PLAYER_ID, listed.P_PLAY)) if len(listed) else {})
        adj, detail = tracker.adjustment(tid, minutes=minutes)
        self._strengths[(tid, pd.Timestamp(date))] = float((detail.价值 * detail.今晚分钟).sum() / 48)
        listed = listed[listed.P_PLAY < 1] if len(listed) else listed   # 只列可能缺阵的
        if len(listed):
            detail = detail.merge(listed[["PLAYER_ID", "STATUS"]], on="PLAYER_ID")
            detail["NAME"] = detail.PLAYER_ID.map(names)
            detail = detail[detail.影响 < -0.05].sort_values("影响")
        else:
            detail = pd.DataFrame(columns=["NAME", "STATUS", "影响"])
        covered = len(report) > 0 and ((report.TEAM_ID == tid) & (report.GAME_DATE == date)).any()
        return adj, detail, covered

    def injury_list(self, tid, date):
        """给网站显示的伤病名单。返回 (表, 名单来自哪天比赛的报告, 是不是这场的官方报告)。
        官方报告还没覆盖这场时，用这队最近一次报告里的名单（只显示，没有算进胜率）。"""
        from injury import recent_reports
        tracker, report, _, names = self._lineups()
        date = pd.Timestamp(date)
        t = report[(report.TEAM_ID == tid) & (report.GAME_DATE == date)] if len(report) else report
        covered = len(t) > 0
        if not covered:
            if not hasattr(self, "_recent"):
                self._recent = recent_reports(self._logs)
            t = self._recent[self._recent.TEAM_ID == tid] if len(self._recent) else self._recent
        if t.empty:
            return t, None, False
        source = t.GAME_DATE.iloc[0].date()
        t = t[(t.STATUS != "Available") & ~t.REASON.str.startswith("GLeague") & t.PLAYER_ID.notna()]
        t = t.assign(MPG=[tracker.usual_minutes(p) for p in t.PLAYER_ID])
        return t.sort_values("MPG", ascending=False), source, covered

    def report_name(self):
        return self._lineups()[2]

    def profile(self, tid):
        """本赛季到现在的实际数据（没有做先验混合）。"""
        t = self.tg[(self.tg.SEASON == CURRENT_SEASON) & (self.tg.TEAM_ID == tid)]
        s = t.sum(numeric_only=True)
        return {
            "有效命中率 eFG%": (s.FGM + 0.5 * s.FG3M) / s.FGA,
            "失误率": s.TOV / (s.FGA + 0.44 * s.FTA + s.TOV),
            "进攻篮板率": s.OREB / (s.OREB + s.OPP_DREB),
            "罚球率 FT/FGA": s.FTM / s.FGA,
            "三分出手占比": s.FG3A / s.FGA,
            "对手 eFG%（防守）": (s.OPP_FGM + 0.5 * s.OPP_FG3M) / s.OPP_FGA,
        }


def show_single(pr: Predictor, away, home, neutral):
    hid, aid = pr.team_id(home), pr.team_id(away)
    r = pr.matchup(hid, aid, neutral)
    h, a, f = r["h"], r["a"], r["formula"]
    away, home = away.upper(), home.upper()
    where = "中立场" if neutral else f"{home} 主场"
    print(f"\n{away} @ {home}（{where}）  {season_str(CURRENT_SEASON)} 赛季，数据截至 {pr.last_date:%Y-%m-%d}\n")

    rows = [
        ("战绩", f"{a[4]}-{a[3] - a[4]}", f"{h[4]}-{h[3] - h[4]}"),
        ("进攻效率（每百回合得分）", f"{a[0]:.1f}", f"{h[0]:.1f}"),
        ("防守效率（每百回合丢分）", f"{a[1]:.1f}", f"{h[1]:.1f}"),
        ("净效率", f"{a[0] - a[1]:+.1f}", f"{h[0] - h[1]:+.1f}"),
        ("节奏（每 48 分钟回合）", f"{a[2]:.1f}", f"{h[2]:.1f}"),
        ("Elo", f"{r['elo_a']:.0f}", f"{r['elo_h']:.0f}"),
    ]
    pa, ph = pr.profile(aid), pr.profile(hid)
    rows += [(k, f"{pa[k]:.1%}", f"{ph[k]:.1%}") for k in pa]
    print(pd.DataFrame(rows, columns=["", away, home]).set_index("").to_string())
    print("（效率和节奏已经混合了上赛季的先验；四要素是本赛季的原始数据）\n")

    print(f"预测比分：{away} {f.pred_away_pts:.0f} : {f.pred_home_pts:.0f} {home}"
          f"   （预计 {f.pred_pace:.1f} 个回合，总分约 {f.pred_total:.0f}）")
    for name, p in (("公式模型", f.p_home), ("Elo", r["elo_p"]), ("两者平均", r["avg_p"])):
        print(f"{name:<6}  {away} {1 - p:5.1%}   {home} {p:5.1%}")
    today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    adj_h, det_h, cov_h = pr.lineup(hid, today)
    adj_a, det_a, cov_a = pr.lineup(aid, today)
    r = pr.matchup(hid, aid, neutral, today, lineup_adj=adj_h - adj_a)
    if "final_p" in r:
        b2b = [t for t, b in ((away, r["b2b_a"]), (home, r["b2b_h"])) if b]
        note = f"{'、'.join(b2b)} 今天是背靠背" if b2b else "两队今天都不是背靠背"
        print(f"最终模型  {away} {1 - r['final_p']:5.1%}   {home} {r['final_p']:5.1%}"
              f"   预测比分 {r['show_away_pts']:.0f} : {r['show_home_pts']:.0f}"
              f"（最终模型，按今天比赛算：{note}）")
        fav = home if r["final_margin"] >= 0 else away
        print(f"          比分是\"{fav} 赢的话通常的比分\"；平均分差只有 {abs(r['final_margin']):.1f} 分"
              "（两队都可能赢，平均下来会往 0 缩）")
        print(f"\n伤病（{pr.report_name() or '没拿到伤病报告'}）：阵容调整 {away} {adj_a:+.1f}，{home} {adj_h:+.1f}"
              "（和平时阵容比；包括伤病球员本身，以及替补要多打带来的变化）")
        for team, det, cov in ((away, det_a, cov_a), (home, det_h, cov_h)):
            if not cov:
                print(f"  {team}：报告里今天没有这队（今天没比赛或还没提交），按全员健康算")
            elif det.empty:
                print(f"  {team}：没有影响明显的伤病")
            else:
                print(f"  {team}：" + "，".join(f"{x.NAME}（{STATUS_ZH[x.STATUS]}，{x.影响:+.1f}）"
                                                for x in det.head(5).itertuples()))
    print(f"\n分差的不确定性很大：大约 2/3 的比赛，实际分差落在预测分差 ±{pr.fp.sigma:.0f} 分以内。")


def _simulator(pr):
    """有模拟参数就返回逐回合模拟器，没有就返回 None（不影响其他预测）。"""
    from simulate import SIM_PARAMS_PATH, Simulator
    return Simulator(pr) if SIM_PARAMS_PATH.exists() else None


def show_sim(pr, away, home, neutral):
    sim = _simulator(pr)
    if not sim:
        return
    r = sim.run(pr.team_id(home), pr.team_id(away), neutral, n=10_000)
    print(f"\n逐回合模拟（1 万次）：{away} {1 - r['p_home']:.1%}   {home} {r['p_home']:.1%}   "
          f"平均比分 {r['away'].mean():.0f} : {r['home'].mean():.0f}   加时概率 {r['ot']:.1%}")
    print(f"  打法对位的细节（出手分布、命中率怎么变）：python src/simulate.py {away} {home}")
    print("  回测里模拟猜胜负略不如公式模型和 Elo（68.0% 对 69.3%），总分略准一点，主要用来看比分分布和打法细节")


def show_style(away, home, aid, hid, chart=False):
    import style
    try:
        df, _ = style.load_styles()
    except SystemExit:
        print("\n（还没有打法数据。运行 python src/fetch_style.py 和 python src/style.py 之后，这里会显示打法对比）")
        return
    cur = df.loc[CURRENT_SEASON]
    ra, rh = cur.loc[aid], cur.loc[hid]

    def similar(tid):
        (s, _), x = next(style.similar_teams(df, CURRENT_SEASON, tid, 1).iterrows())
        return f"{season_str(s)[2:]} {x.TEAM}（{x.W}-{x.GP - x.W}）"

    rows = [("打法类型", ra.STYLE, rh.STYLE)]
    rows += [(c[2:], ra[c], rh[c]) for c in ["R_总评", "R_进攻", "R_防守"] + style.rating_cols()]
    rows.append(("打法最像的历史球队", similar(aid), similar(hid)))
    print("\n===== 打法对比（2K 风格能力值，75 = 联盟平均） =====")
    print(pd.DataFrame(rows, columns=["", away, home]).set_index("").to_string())

    mpath = style.STYLE_RESULTS / "matchups.json"
    if mpath.exists():
        m = json.loads(mpath.read_text())
        ca, ch = int(ra.CLUSTER), int(rh.CLUSTER)
        if ca == ch:
            print("\n两队是同一种打法类型。")
        else:
            v, ci, n = m["mean"][ch][ca], m["ci"][ch][ca], m["n"][ch][ca]
            te, tci = m["type_effect"], m["type_effect_ci"]

            def eff(c):
                sig = "显著" if abs(te[c]) > tci[c] else "不显著"
                return f"{m['names'][c]} {te[c]:+.2f}（{sig}）"
            print(f"\n历史对位：{rh.STYLE}（{home}）对 {ra.STYLE}（{away}），"
                  f"{home} 平均比模型预测多赢 {v:+.1f} 分（±{ci:.1f}，{n} 场）")
            print(f"  · 类型本身（对谁都这样）：{eff(ch)}，{eff(ca)}")
            print(f"  · 扣掉类型本身后，纯对位效应整体检验 p = {m['p_pure_matchup']:.2f}，看不出来")
            print("  · 这些都还没有加进预测，第五阶段用赛前数据验证后再决定")
    if chart:
        import style_charts
        path = style_charts.radar_compare(df, [away, home])
        print(f"\n雷达图已保存：{path.relative_to(style.STYLE_RESULTS.parent.parent)}")


def show_date(pr: Predictor, date):
    from schedule import day_games, is_neutral, load_schedule, rest_days, unrecorded_finished
    sched = load_schedule()
    day = day_games(sched, date)
    if day.empty:
        print(f"{date} 没有常规赛比赛")
        return
    if date <= pr.last_date.date():
        print("注意：这一天的结果已经算进评分里了，下面不是真正的赛前预测。"
              "想看模型的真实水平，看 results/report.md")
    missing = unrecorded_finished(sched, pr.last_date.date(), date)
    if missing:
        print(f"注意：有 {missing} 场已结束的比赛还没收进数据（数据只到 {pr.last_date:%Y-%m-%d}），"
              "可以加 --refresh 先更新")

    sim = _simulator(pr)
    # 伤病报告只对今天及以后的比赛有意义（过去的比赛已经知道谁打了）
    use_lineup = pr.final is not None and "lineup_adj" in pr.final["cols"] and date > pr.last_date.date()
    rows, notes, archive = [], [], []
    for g in day.itertuples():
        neutral = is_neutral(g)
        # 背靠背按赛程表算：预测明天的比赛时，今天的比赛还没打完、不在数据里
        rest = (rest_days(sched, g.homeTeam_teamId, date), rest_days(sched, g.awayTeam_teamId, date))
        home, away = g.homeTeam_teamTricode, g.awayTeam_teamTricode
        la, covered = 0.0, True
        if use_lineup:
            adj_h, det_h, cov_h = pr.lineup(g.homeTeam_teamId, pd.Timestamp(date))
            adj_a, det_a, cov_a = pr.lineup(g.awayTeam_teamId, pd.Timestamp(date))
            la, covered = adj_h - adj_a, cov_h and cov_a
            notes.append((away, det_a, home, det_h))
        r = pr.matchup(g.homeTeam_teamId, g.awayTeam_teamId, neutral, pd.Timestamp(date), rest, la)
        f = r["formula"]
        final = "final_p" in r
        p = r["final_p"] if final else r["avg_p"]
        fav, fav_p = (home, p) if p >= 0.5 else (away, 1 - p)
        actual = f"{g.awayTeam_score:.0f}:{g.homeTeam_score:.0f}" if g.gameStatus == 3 else ""
        ah, hh = (r["show_away_pts"], r["show_home_pts"]) if final else (f.pred_away_pts, f.pred_home_pts)
        eah, ehh = (r["final_away_pts"], r["final_home_pts"]) if final else (f.pred_away_pts, f.pred_home_pts)
        row = {
            "时间(ET)": g.gameStatusText if g.gameStatus == 1 else ("已结束" if g.gameStatus == 3 else "进行中"),
            "对阵": f"{away} @ {home}" + ("（中立）" if neutral else ""),
            "预测比分": f"{ah:.0f}:{hh:.0f}",
            "公式": f"{f.p_home:.0%}",
            "Elo": f"{r['elo_p']:.0%}",
        }
        if sim:
            row["模拟"] = f"{sim.run(g.homeTeam_teamId, g.awayTeam_teamId, neutral, n=4000)['p_home']:.0%}"
        if final:
            row["背靠背"] = " ".join(t for t, b in ((away, r["b2b_a"]), (home, r["b2b_h"])) if b) or "—"
        if use_lineup:
            row["阵容"] = f"{la:+.1f}" + ("" if covered else "*")
        row["看好"] = f"{fav} {fav_p:.0%}"
        row["实际比分"] = actual
        rows.append(row)
        if g.gameStatus == 1 and date > pr.last_date.date():     # 还没开打的才算赛前预测，存档
            archive.append({"GAME_DATE": str(date), "GAME_ID": g.gameId, "AWAY": away, "HOME": home,
                            "REPORT": pr.report_name() if use_lineup else None,
                            "P_HOME": round(p, 4), "PRED_AWAY_PTS": round(eah, 1), "PRED_HOME_PTS": round(ehh, 1),
                            "SHOW_AWAY_PTS": round(ah, 1), "SHOW_HOME_PTS": round(hh, 1),
                            "P_FORMULA": round(f.p_home, 4), "P_ELO": round(r["elo_p"], 4),
                            "LINEUP": round(la, 2), "MODEL": "+".join(pr.final.get("groups", ["A", "B", "L"])) if final else "公式+Elo"})
    from track import save
    save(archive)
    print(f"\n{date} 共 {len(rows)} 场（数据截至 {pr.last_date:%Y-%m-%d}）"
          + (f"；{len(archive)} 场还没开打，预测已存档（python src/predict.py --review 看真实战绩）" if archive else "")
          + "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n比分写法是 客队:主队，是\"看好的一方赢的话通常的比分\"（平均分差会往 0 缩，看起来每场都很接近）；"
          "公式 / Elo / 模拟三列是主队胜率")
    if use_lineup:
        print(f"\n主要伤病（{pr.report_name() or '没拿到伤病报告，全部按全员健康算'}；括号里是对本队的影响，单位：分）：")
        for away, det_a, home, det_h in notes:
            parts = []
            for team, det in ((away, det_a), (home, det_h)):
                det = det[det.影响 <= -0.3]
                if len(det):
                    parts.append(f"{team} " + "、".join(f"{x.NAME}（{STATUS_ZH[x.STATUS]} {x.影响:+.1f}）"
                                                        for x in det.head(3).itertuples()))
            print(f"  {away} @ {home}：" + ("；".join(parts) if parts else "没有影响明显的伤病"))
    if pr.final:
        groups = ("实力 + 赛程 + 阵容 + 对手调整评分 + 阵容实力" if "lineup_strength" in pr.final["cols"]
                  else "实力 + 赛程 + 阵容" if "lineup_adj" in pr.final["cols"] else "实力 + 赛程")
        print(f"\n\"看好\" 和预测比分用的是最终模型（{groups}，回测最好的一个），见 results/ml_report.md")
        if use_lineup:
            print("\"阵容\" = 主队阵容调整 − 客队阵容调整（伤病），正数对主队有利；* = 报告里还没有这场，按全员健康算")
    else:
        print("\"看好\" 用的是公式和 Elo 的平均胜率（跑过 python src/ml.py 之后会换成最终模型）")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("teams", nargs="*", help="客队 主队，例如 BOS NYK")
    p.add_argument("--date", help="YYYY-MM-DD，默认今天（美国东部时间）")
    p.add_argument("--neutral", action="store_true", help="中立场")
    p.add_argument("--refresh", action="store_true", help="先重新拉本赛季数据")
    p.add_argument("--chart", action="store_true", help="单场模式：顺便画两队对比雷达图")
    p.add_argument("--review", action="store_true", help="补上存档里已经打完的比分，看真实战绩")
    args = p.parse_args()

    if args.review:
        from schedule import load_schedule
        from track import review
        review(load_schedule())
        return

    if args.refresh:
        refresh()
    pr = Predictor()
    if len(args.teams) == 2:
        away, home = (t.upper() for t in args.teams)
        show_single(pr, away, home, args.neutral)
        show_sim(pr, away, home, args.neutral)
        show_style(away, home, pr.team_id(away), pr.team_id(home), args.chart)
    elif not args.teams:
        date = (datetime.strptime(args.date, "%Y-%m-%d").date() if args.date
                else datetime.now(ZoneInfo("America/New_York")).date())
        show_date(pr, date)
    else:
        p.error("单场预测要给两支球队：客队 主队")


if __name__ == "__main__":
    main()
