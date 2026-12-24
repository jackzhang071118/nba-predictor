"""网页的样式和比赛卡片。app.py 用。

颜色都是 CSS 变量，用 light-dark(亮色值, 暗色值) 写：Streamlit 切到暗色主题时
.stApp 的 color-scheme 变成 dark，这些变量就自动换成暗色值。
"""
from html import escape

AWAY, HOME = "#257de0", "#f47230"   # 客队蓝、主队橙，和图里一致，亮暗两种背景上都清楚

CSS = """
<style>
.stApp{
  --card:light-dark(#ffffff,#161d29); --line:light-dark(#e5e8ee,#2a3445);
  --ink:light-dark(#14181f,#e6e9ef); --ink2:light-dark(#5b6472,#9aa4b5); --dim:light-dark(#a0a8b4,#5f6a7c);
  --soft:light-dark(#eef1f6,#1f2836); --shadow:light-dark(rgba(16,24,40,.06),rgba(0,0,0,0));
  --good:light-dark(#067647,#47cd89); --bad:light-dark(#b42318,#f97066); --live:light-dark(#fdecec,#3a1d1d);
}
[data-testid="stMainBlockContainer"]{padding-top:1.5rem;max-width:1320px}
header[data-testid="stHeader"]{background:transparent}
/* 标签页：分段按钮 */
.stTabs [role="tablist"]{gap:4px;background:var(--soft);padding:4px;border-radius:12px;width:fit-content;height:auto}
.stTabs [role="tablist"]::after,.stTabs [role="tab"]::after{display:none}
.stTabs [role="tab"]{height:36px;padding:0 18px;border-radius:9px;border:none}
.stTabs [role="tab"][aria-selected="true"]{background:var(--card);box-shadow:0 1px 3px var(--shadow)}
.stTabs [role="tab"] p{font-size:15px;font-weight:600}
/* 标题 */
.hero .t{font-size:30px;font-weight:800;color:var(--ink);line-height:1.2}
.hero .t span{color:#f47230}
.hero .s{font-size:14px;color:var(--ink2);margin-top:4px}
.sec{margin:12px 0 0;color:var(--ink2);font-size:13px}
.sec b{font-size:17px;color:var(--ink);margin-right:8px}
/* 比赛卡片 */
.ggrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.gcard{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:13px 16px;box-shadow:0 4px 14px var(--shadow);color:var(--ink2);font-size:12px}
.gtop{display:flex;justify-content:space-between;margin-bottom:8px}
.pill{border-radius:999px;padding:2px 10px;font-weight:600;background:var(--soft);color:var(--ink)}
.pill.live{background:var(--live);color:var(--bad)}
.grow{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:4px}
.ab{font-size:22px;font-weight:800;color:var(--ink)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 6px;vertical-align:middle}
.nm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h{text-align:right}
.score{text-align:center;font-variant-numeric:tabular-nums;white-space:nowrap}
.score .n{font-size:30px;font-weight:800;color:var(--ink)}
.score .n.dim{color:var(--dim)}
.score .x{font-size:20px;color:var(--dim);margin:0 5px}
.pbar{display:flex;gap:2px;height:8px;margin-top:10px}
.pbar div:first-child{border-radius:4px 0 0 4px}.pbar div:last-child{border-radius:0 4px 4px 0}
.plbl{display:flex;justify-content:space-between;margin-top:4px;font-variant-numeric:tabular-nums}
.plbl b,.gfoot b{color:var(--ink)}
.gfoot{border-top:1px dashed var(--line);margin-top:10px;padding-top:8px;line-height:1.55}
.upset{color:#f47230;font-weight:700}
.gcard.hot{border-color:#f47230}
.ok{color:var(--good);font-weight:700}.ng{color:var(--bad);font-weight:700}
/* 单场详情的大记分牌 */
.big{padding:18px 26px;font-size:13px}
.big .ab{font-size:34px}.big .score .n{font-size:52px}.big .score .x{font-size:34px}
.big .pbar{height:12px}
</style>
"""


def hero(title, sub):
    return f'<div class="hero"><div class="t">{title}</div><div class="s">{escape(sub)}</div></div>'


def section(title, note=""):
    return f'<div class="sec"><b>{escape(title)}</b>{escape(note)}</div>'


def _matchup(g, label="预测比分", pts=None):
    """客队 | 比分 | 主队。比分默认是预测比分，看好的一方是实色、另一方灰色；
    传了 pts=(客, 主) 就显示这个比分（爆冷模式的模拟结果），赢的一方是实色。"""
    if pts is None:
        pts, fav_home = (g["away_pts"], g["home_pts"]), g["p_final"] >= 0.5
    else:
        fav_home = pts[1] > pts[0]
    n = lambda pts, fav: f'<span class="n{"" if fav else " dim"}">{pts:.0f}</span>'  # noqa: E731
    return (f'<div class="grow">'
            f'<div><div class="ab"><span class="dot" style="background:{AWAY};margin-left:0"></span>{g["away"]}</div>'
            f'<div class="nm">{escape(g["away_name"])}</div></div>'
            f'<div class="score">{n(pts[0], not fav_home)}<span class="x">:</span>{n(pts[1], fav_home)}'
            f'<div>{escape(label)}</div></div>'
            f'<div class="h"><div class="ab">{g["home"]}<span class="dot" style="background:{HOME};margin-right:0"></span></div>'
            f'<div class="nm">{escape(g["home_name"])}</div></div></div>')


def _bar(g):
    """胜率条：客队在左（蓝），主队在右（橙），中间留 2px 缝。"""
    p = g["p_final"]
    return (f'<div class="pbar"><div style="flex:{1 - p:.4f};background:{AWAY}"></div>'
            f'<div style="flex:{p:.4f};background:{HOME}"></div></div>'
            f'<div class="plbl"><span>{g["away"]} <b>{1 - p:.0%}</b></span><span><b>{p:.0%}</b> {g["home"]}</span></div>')


def game_card(g, sim=None):
    """sim = api.random_game 的结果：爆冷模式下显示这场随机模拟出来的比分。"""
    if g["status"] == 1:
        pill = f'<span class="pill">{escape(g["time"])}</span>'
    elif g["status"] == 3:
        pill = '<span class="pill">已结束</span>'
    else:
        pill = f'<span class="pill live">● {escape(str(g["time"]))}</span>'
    tags = [f'{t} 背靠背' for t, b in ((g["away"], g["b2b_away"]), (g["home"], g["b2b_home"])) if b]
    if g["neutral"]:
        tags.append("中立场")
    if sim and sim["upset"]:
        tags.append('<span class="upset">🔥 爆冷</span>')

    foot = []
    if g["status"] == 3:
        right = (g["home_score"] > g["away_score"]) == (g["p_final"] >= 0.5)
        foot.append(f'实际 <b>{g["away_score"]:.0f} : {g["home_score"]:.0f}</b>　'
                    + ('<span class="ok">✓ 猜对</span>' if right else '<span class="ng">✗ 猜错</span>'))
    elif g["status"] == 2:
        foot.append(f'现在 <b>{g["away_score"]:.0f} : {g["home_score"]:.0f}</b>')
    if sim:
        foot.append(f'模型预测 <b>{g["away_pts"]:.0f} : {g["home_pts"]:.0f}</b>')
    for team, t in ((g["away"], g["injuries_away"]), (g["home"], g["injuries_home"])):
        t = t[t["影响（分）"] <= -0.3]
        if len(t):
            foot.append(f"<b>{team}</b> " + "、".join(f'{escape(r["球员"])}（{escape(r["状态"])}）'
                                                  for _, r in t.head(2).iterrows()))
    foot_html = f'<div class="gfoot">{"<br>".join(foot)}</div>' if foot else ""

    matchup = _matchup(g, "随机模拟一场", (sim["away_pts"], sim["home_pts"])) if sim else _matchup(g)
    return (f'<div class="gcard{" hot" if sim and sim["upset"] else ""}"><div class="gtop">{pill}'
            f'<span>{" · ".join(tags)}</span></div>{matchup}{_bar(g)}{foot_html}</div>')


def game_grid(games, sims=None):
    sims = sims or [None] * len(games)
    return '<div class="ggrid">' + "".join(game_card(g, s) for g, s in zip(games, sims)) + "</div>"


def scoreboard(g, where, date, note):
    fav = g["home"] if g["p_final"] >= 0.5 else g["away"]
    return (f'<div class="gcard big"><div class="gtop"><span class="pill">{escape(where)} · {date}</span>'
            f'<span>{escape(note)}</span></div>{_matchup(g, f"预测比分（{fav} 赢的话通常的比分）")}{_bar(g)}</div>')
