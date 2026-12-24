"""逐回合模拟一场比赛（默认 1 万次），看胜率、比分分布，以及打法对位的影响。

用法：
    python src/simulate.py GSW CLE             # GSW 客场打 CLE（先客后主）
    python src/simulate.py GSW CLE --neutral   # 中立场
    python src/simulate.py GSW CLE --n 50000   # 模拟次数
    python src/simulate.py GSW CLE --no-chart  # 不画图

需要先跑过 evaluate.py 和 evaluate_sim.py（生成 results/params.json、results/sim_params.json）。
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, RESULTS_DIR, season_str
from predict import Predictor
from sim_profiles import ZONE_NAMES, ZONES, ProfileBuilder, expected_ppp, matchup
from simulator import simulate

SIM_PARAMS_PATH = RESULTS_DIR / "sim_params.json"
SIM_RESULTS = RESULTS_DIR / "sim"


def load_sim_params():
    if not SIM_PARAMS_PATH.exists():
        raise SystemExit("没有找到 results/sim_params.json，先运行 python src/evaluate_sim.py")
    return json.loads(SIM_PARAMS_PATH.read_text())


class Simulator:
    """拿着当前赛季的数据，随时模拟任意两队。"""

    def __init__(self, pr: Predictor | None = None):
        self.pr = pr or Predictor()
        self.sp = load_sim_params()
        self.pb = ProfileBuilder(CURRENT_SEASON, self.pr.tg, self.pr.tracker.params, live=True)
        self.team, self.lg = self.pb.at(self.pr.last_date + pd.Timedelta(days=1))

    def sides(self, hid, aid, neutral=False):
        sp = self.sp
        d = 0.0 if neutral else sp["delta"]
        return (matchup(self.team.loc[hid], self.team.loc[aid], self.lg, sp["gamma"] + d, sp["rho"]),
                matchup(self.team.loc[aid], self.team.loc[hid], self.lg, sp["gamma"] - d, sp["rho"]))

    def baseline(self, tid):
        """这支队对上联盟平均防守时的样子。"""
        return matchup(self.team.loc[tid], self.lg, self.lg, self.sp["gamma"], self.sp["rho"])

    def run(self, hid, aid, neutral=False, n=10_000, seed=None):
        home, away = self.sides(hid, aid, neutral)
        _, lg_pace = self.pr.tracker.league()
        pace = self.pr.tracker.team(hid)[2] * self.pr.tracker.team(aid)[2] / lg_pace
        r = simulate(home, away, pace, self.sp["pace_sd"], n, self.sp["kappa"], np.random.default_rng(seed))
        return {"home": r.home, "away": r.away, "margin": r.margin, "p_home": r.p_home,
                "ot": float(r.overtime.mean()), "pace": pace, "home_side": home, "away_side": away}


def _side_table(sim: Simulator, tid, side):
    base = sim.baseline(tid)
    rows = []
    for i, z in enumerate(ZONES):
        rows.append((f"{ZONE_NAMES[z]}出手占比", base.share[i], side.share[i]))
    for i, z in enumerate(ZONES):
        rows.append((f"{ZONE_NAMES[z]}命中率", base.pct[i], side.pct[i]))
    rows += [("失误率", base.tov, side.tov), ("罚球回合占比", base.ftrip, side.ftrip),
             ("前场板率", base.orb, side.orb)]
    t = pd.DataFrame(rows, columns=["", "平时", "本场"]).set_index("")
    t["变化"] = (t.本场 - t.平时).map(lambda v: f"{v * 100:+.1f}")
    t["平时"] = t.平时.map(lambda v: f"{v:.1%}")
    t["本场"] = t.本场.map(lambda v: f"{v:.1%}")
    return t, 100 * expected_ppp(base), 100 * expected_ppp(side)


def show(sim: Simulator, away, home, neutral, n, chart):
    pr = sim.pr
    hid, aid = pr.team_id(home), pr.team_id(away)
    r = sim.run(hid, aid, neutral, n)
    h, a, m = r["home"], r["away"], r["margin"]
    where = "中立场" if neutral else f"{home} 主场"
    print(f"\n{away} @ {home}（{where}）  逐回合模拟 {n:,} 次  数据截至 {pr.last_date:%Y-%m-%d}\n")
    print(f"胜率：      {away} {1 - r['p_home']:.1%}    {home} {r['p_home']:.1%}")
    print(f"平均比分：  {away} {a.mean():.1f} : {h.mean():.1f} {home}    总分 {(h + a).mean():.1f}"
          f"（预计 {r['pace']:.1f} 个回合）")
    q = lambda x: f"{np.percentile(x, 10):.0f}–{np.percentile(x, 90):.0f}"  # noqa: E731
    print(f"80% 区间：  {away} {q(a)} 分，{home} {q(h)} 分，总分 {q(h + a)}")
    print(f"加时概率 {r['ot']:.1%}   {home} 赢 10 分以上 {(m >= 10).mean():.1%}   "
          f"{away} 赢 10 分以上 {(m <= -10).mean():.1%}")

    print("\n===== 打法对位：碰上这个对手，出手和命中率怎么变 =====")
    print("（平时 = 对上联盟平均防守；本场 = 对上这个对手的防守；变化单位是百分点）")
    for team, tid, opp, side in ((away, aid, home, r["away_side"]), (home, hid, away, r["home_side"])):
        t, ppp_base, ppp_game = _side_table(sim, tid, side)
        print(f"\n{team} 进攻（对上 {opp} 的防守）  每百回合得分：平时 {ppp_base:.1f} → 本场 {ppp_game:.1f}")
        print(t.to_string())

    if chart:
        path = draw(away, home, r)
        print(f"\n分差分布图：{path.relative_to(RESULTS_DIR.parent)}")


def draw(away, home, r):
    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import matplotlib.pyplot as plt

    from style_charts import INK, INK2, SERIES   # 同一套字体和配色

    m = r["margin"].astype(int)
    lo, hi = max(-50, int(np.percentile(m, 0.5))), min(50, int(np.percentile(m, 99.5)))
    values = np.arange(lo, hi + 1)
    values = values[values != 0]                     # 比赛不会打平
    share = np.array([(m == v).mean() for v in values])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = [SERIES[1] if v > 0 else SERIES[0] for v in values]   # 橙 = 主队赢，蓝 = 客队赢
    ax.bar(values, share * 100, width=0.8, color=colors, linewidth=0)
    ax.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.set_xlabel(f"分差（{home} 得分 - {away} 得分），每根柱子 = 一个具体分差", fontsize=10)
    ax.set_ylabel("占模拟次数的比例（%）", fontsize=10)
    ax.grid(axis="y", color="#e7e7e7", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0], label=f"{away} 赢  {1 - r['p_home']:.1%}"),
               plt.Rectangle((0, 0), 1, 1, color=SERIES[1], label=f"{home} 赢  {r['p_home']:.1%}"),
               plt.Line2D([], [], color=INK2, lw=1.5, ls=(0, (6, 4)), label="0 分（左边客队赢，右边主队赢）")]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=10)
    fig.suptitle(f"{away} @ {home}：{len(m):,} 次模拟的分差分布", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.905, f"平均比分 {away} {r['away'].mean():.1f} : {r['home'].mean():.1f} {home}，"
             f"加时概率 {r['ot']:.1%}", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    SIM_RESULTS.mkdir(parents=True, exist_ok=True)
    path = SIM_RESULTS / f"sim_{away}_{home}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("teams", nargs=2, help="客队 主队")
    p.add_argument("--neutral", action="store_true")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--no-chart", action="store_true")
    args = p.parse_args()
    away, home = (t.upper() for t in args.teams)
    show(Simulator(), away, home, args.neutral, args.n, not args.no_chart)


if __name__ == "__main__":
    main()
