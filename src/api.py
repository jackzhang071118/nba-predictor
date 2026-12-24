"""给网页（app.py）用的数据接口：把各个模型的结果整理成表格和字典，不打印东西。"""
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RAW_DIR, season_str
from injury import STATUS_ZH
from predict import Predictor
from schedule import day_games, is_neutral, rest_days, unrecorded_finished


def today_et():
    return datetime.now(ZoneInfo("America/New_York")).date()


@dataclass
class Context:
    pr: Predictor
    sim: object            # simulate.Simulator，没有模拟参数时是 None
    styles: pd.DataFrame   # 本赛季各队打法和能力值（index = TEAM_ID）
    all_styles: pd.DataFrame
    style_info: dict
    teams: pd.DataFrame    # TEAM_ID -> 缩写、全名


def load_context() -> Context:
    import style
    from predict import _simulator
    pr = Predictor()
    all_styles, info = style.load_styles()
    raw = pd.read_csv(RAW_DIR / f"gamelog_{season_str(CURRENT_SEASON)}.csv")
    teams = (raw[["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]].drop_duplicates("TEAM_ID")
             .set_index("TEAM_ID").sort_values("TEAM_ABBREVIATION"))
    return Context(pr, _simulator(pr), all_styles.loc[CURRENT_SEASON], all_styles, info, teams)


# ---------------- 一场比赛 ----------------
def predict_game(ctx: Context, hid, aid, neutral=False, date=None, rest=None) -> dict:
    """date 默认今天（美东）。rest=(主, 客) 休息天数，不给就按已打完的比赛算。"""
    pr = ctx.pr
    date = pd.Timestamp(date or today_et())
    use_lineup = (pr.final is not None and "lineup_adj" in pr.final["cols"]
                  and date.date() > pr.last_date.date())
    empty = pd.DataFrame(columns=["NAME", "STATUS", "影响"])
    if use_lineup:
        adj_h, det_h, cov_h = pr.lineup(hid, date)
        adj_a, det_a, cov_a = pr.lineup(aid, date)
    else:
        (adj_h, det_h, cov_h), (adj_a, det_a, cov_a) = (0.0, empty, False), (0.0, empty, False)
    r = pr.matchup(hid, aid, neutral, date, rest, adj_h - adj_a)
    f = r["formula"]
    final = "final_p" in r
    out = {
        "home": ctx.teams.TEAM_ABBREVIATION[hid], "away": ctx.teams.TEAM_ABBREVIATION[aid],
        "home_name": ctx.teams.TEAM_NAME[hid], "away_name": ctx.teams.TEAM_NAME[aid],
        "neutral": neutral, "date": date.date(),
        "p_formula": float(f.p_home), "p_elo": float(r["elo_p"]),
        "p_final": r["final_p"] if final else float(r["avg_p"]),
        # 显示用"看好的一方赢的话通常的比分"；平均比分（会往 0 缩）存档算误差用
        "home_pts": r["show_home_pts"] if final else float(f.pred_home_pts),
        "away_pts": r["show_away_pts"] if final else float(f.pred_away_pts),
        "exp_home_pts": r["final_home_pts"] if final else float(f.pred_home_pts),
        "exp_away_pts": r["final_away_pts"] if final else float(f.pred_away_pts),
        "mean_margin": r["final_margin"] if final else float(f.pred_home_pts - f.pred_away_pts),
        "pace": float(f.pred_pace), "total": float(f.pred_total),
        "b2b_home": bool(r.get("b2b_h", False)), "b2b_away": bool(r.get("b2b_a", False)),
        "use_lineup": use_lineup,
        "lineup_home": adj_h, "lineup_away": adj_a,
        "injuries_home": _injuries(det_h), "injuries_away": _injuries(det_a),
        "covered_home": cov_h, "covered_away": cov_a,
        "report": pr.report_name() if use_lineup else None,
        "model": "实力 + 赛程 + 阵容 + 对手调整评分 + 阵容实力" if final and "lineup_strength" in pr.final["cols"] else
                 "实力 + 赛程 + 阵容" if final and "lineup_adj" in pr.final["cols"] else
                 ("实力 + 赛程" if final else "公式和 Elo 平均"),
    }
    return out


def _injuries(det: pd.DataFrame) -> pd.DataFrame:
    if det is None or det.empty:
        return pd.DataFrame(columns=["球员", "状态", "影响（分）"])
    return pd.DataFrame({"球员": det.NAME, "状态": det.STATUS.map(STATUS_ZH),
                         "影响（分）": det.影响.round(1)}).reset_index(drop=True)


def simulate_game(ctx: Context, hid, aid, neutral=False, n=10_000) -> dict | None:
    if ctx.sim is None:
        return None
    from simulate import _side_table
    r = ctx.sim.run(hid, aid, neutral, n, seed=0)
    tables = {}
    for key, tid, side in (("home", hid, r["home_side"]), ("away", aid, r["away_side"])):
        t, base, game = _side_table(ctx.sim, tid, side)
        tables[key] = {"table": t, "ppp_base": base, "ppp_game": game}
    return {**r, "tables": tables}


def team_table(ctx: Context, aid, hid) -> pd.DataFrame:
    pr = ctx.pr
    a, h = pr.tracker.team(aid), pr.tracker.team(hid)
    ea, eh = pr.elo.get(aid, 1500.0), pr.elo.get(hid, 1500.0)
    rows = [
        ("战绩", f"{a[4]}-{a[3] - a[4]}", f"{h[4]}-{h[3] - h[4]}"),
        ("进攻效率（每百回合得分）", f"{a[0]:.1f}", f"{h[0]:.1f}"),
        ("防守效率（每百回合丢分）", f"{a[1]:.1f}", f"{h[1]:.1f}"),
        ("净效率", f"{a[0] - a[1]:+.1f}", f"{h[0] - h[1]:+.1f}"),
        ("节奏（每 48 分钟回合）", f"{a[2]:.1f}", f"{h[2]:.1f}"),
        ("Elo", f"{ea:.0f}", f"{eh:.0f}"),
    ]
    pa, ph = pr.profile(aid), pr.profile(hid)
    rows += [(k, f"{pa[k]:.1%}", f"{ph[k]:.1%}") for k in pa]
    return pd.DataFrame(rows, columns=["", ctx.teams.TEAM_ABBREVIATION[aid], ctx.teams.TEAM_ABBREVIATION[hid]]).set_index("")


def style_card(ctx: Context, tid) -> dict:
    import style
    r = ctx.styles.loc[tid]
    (s, _), sim = next(style.similar_teams(ctx.all_styles, CURRENT_SEASON, tid, 1).iterrows())
    return {
        "type": r.STYLE, "cluster": int(r.CLUSTER),
        "overall": {k: int(r[f"R_{k}"]) for k in ("总评", "进攻", "防守")},
        "ratings": {c[2:]: int(r[c]) for c in style.rating_cols()},
        "similar": f"{season_str(s)} {sim.TEAM}（{sim.W}-{sim.GP - sim.W}）",
    }


# ---------------- 某一天 ----------------
def day_predictions(ctx: Context, sched: pd.DataFrame, date) -> tuple[list[dict], int]:
    """返回 (每场的预测, 已打完但还没收进数据的场数)。"""
    games, archive = [], []
    for g in day_games(sched, date).itertuples():
        hid, aid = g.homeTeam_teamId, g.awayTeam_teamId
        rest = (rest_days(sched, hid, date), rest_days(sched, aid, date))
        p = predict_game(ctx, hid, aid, is_neutral(g), date, rest)
        p.update(home_id=hid, away_id=aid, rest=rest, status=int(g.gameStatus), time=g.gameStatusText,
                 home_score=g.homeTeam_score, away_score=g.awayTeam_score)
        if ctx.sim is not None:
            p["p_sim"] = ctx.sim.run(hid, aid, is_neutral(g), n=4000, seed=0)["p_home"]
        games.append(p)
        if p["status"] == 1 and date > ctx.pr.last_date.date():   # 还没开打的才算赛前预测，存档
            archive.append({"GAME_DATE": str(date), "GAME_ID": g.gameId, "AWAY": p["away"], "HOME": p["home"],
                            "REPORT": p["report"] if p["covered_home"] or p["covered_away"] else None, "P_HOME": round(p["p_final"], 4),
                            "PRED_AWAY_PTS": round(p["exp_away_pts"], 1), "PRED_HOME_PTS": round(p["exp_home_pts"], 1),
                            "SHOW_AWAY_PTS": round(p["away_pts"], 1), "SHOW_HOME_PTS": round(p["home_pts"], 1),
                            "P_FORMULA": round(p["p_formula"], 4), "P_ELO": round(p["p_elo"], 4),
                            "LINEUP": round(p["lineup_home"] - p["lineup_away"], 2),
                            "MODEL": "+".join(ctx.pr.final.get("groups", [])) if ctx.pr.final else "公式+Elo"})
    from track import save
    save(archive)
    return games, unrecorded_finished(sched, ctx.pr.last_date.date(), date)


def margin_distribution(margin: np.ndarray) -> pd.DataFrame:
    m = margin.astype(int)
    lo, hi = max(-50, int(np.percentile(m, 0.5))), min(50, int(np.percentile(m, 99.5)))
    values = [v for v in range(lo, hi + 1) if v != 0]
    return pd.DataFrame({"分差": values, "比例": [(m == v).mean() for v in values]})


# ---------------- 爆冷模式：按模型的胜率随机模拟一场 ----------------
TOTAL_SD = 19.0   # 实际总分和预测总分的标准差（2025-26 赛季 1230 场），和分差几乎不相关


def random_game(ctx: Context, g: dict, rng: np.random.Generator) -> dict:
    """从模型的分布里抽一场比赛：分差 ~ 正态(平均分差, σ)，总分 ~ 正态(预测总分, 19)。
    胜率 30% 的一方，抽很多次大约 30% 会赢，所以冷门按它本来的概率出现。"""
    sigma = ctx.pr.final["sigma"] if ctx.pr.final else ctx.pr.fp.sigma
    m = 0
    while m == 0:                       # 打平就进加时，相当于重抽
        m = int(round(rng.normal(g["mean_margin"], sigma)))
    t = int(round(rng.normal(g["exp_home_pts"] + g["exp_away_pts"], TOTAL_SD)))
    if (t + m) % 2:                     # 让两队得分都是整数（随机加或减 1，不偏高）
        t += int(rng.choice([-1, 1]))
    home, away = (t + m) // 2, (t - m) // 2
    return {"home_pts": home, "away_pts": away, "upset": (m > 0) != (g["p_final"] >= 0.5)}
