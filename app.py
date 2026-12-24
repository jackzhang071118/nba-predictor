"""NBA 比分预测网页。

运行：.venv/bin/streamlit run app.py
然后在浏览器打开它给的地址（默认 http://localhost:8501）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import api  # noqa: E402
import webui  # noqa: E402
from config import CURRENT_SEASON, RESULTS_DIR, season_str  # noqa: E402

st.set_page_config(page_title="NBA 比分预测", page_icon="🏀", layout="wide", initial_sidebar_state="collapsed")
st.html(webui.CSS)

# ---- 配色：客队蓝、主队橙（和命令行画的图一致；这两个颜色色弱也分得清） ----
AWAY, HOME = webui.AWAY, webui.HOME
# 图里的灰色都用半透明灰，亮色和暗色背景上都能看；文字颜色交给 Streamlit 主题
INK2, GRID, AXIS, CONTEXT = "rgba(128,128,128,0.8)", "rgba(128,128,128,0.18)", "rgba(128,128,128,0.4)", "rgba(128,128,128,0.3)"
FONT = dict(family='system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", sans-serif', size=13)
SURFACE = "#0f141d" if st.context.theme.type == "dark" else "#ffffff"   # 点外面那圈描边用背景色


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style_fig(fig, height, **kw):
    kw.setdefault("margin", dict(l=10, r=10, t=30, b=10))
    fig.update_layout(font=FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      hoverlabel=dict(font=FONT), **kw)
    return fig


# ---------------- 数据（缓存） ----------------
@st.cache_resource(show_spinner="加载数据和模型 ...")
def context():
    return api.load_context()


@st.cache_data(ttl=900, show_spinner="读取赛程 ...")
def schedule():
    from schedule import load_schedule
    return load_schedule()


@st.cache_data(ttl=900, show_spinner="计算这一天的预测 ...")
def day_predictions(date_str, report):
    return api.day_predictions(context(), schedule(), pd.Timestamp(date_str).date())


@st.cache_data(ttl=900, show_spinner="预测中 ...")
def game(hid, aid, neutral, date_str, rest, report):
    return api.predict_game(context(), hid, aid, neutral, pd.Timestamp(date_str), rest)


@st.cache_data(ttl=900, show_spinner="逐回合模拟 1 万场 ...")
def simulation(hid, aid, neutral, report):
    return api.simulate_game(context(), hid, aid, neutral)


ctx = context()
REPORT = ctx.pr.report_name()          # 第一次调用会下载最新的官方伤病报告
ABBR = ctx.teams.TEAM_ABBREVIATION
ID = {v: k for k, v in ABBR.items()}


def live_record():
    from track import fill_results, summary
    live = summary(fill_results(schedule()))
    return live, (f"{int(live.loc['合计', '猜对'])} / {int(live.loc['合计', '场数'])}" if "合计" in live.index else "—")


LIVE, LIVE_REC = live_record()
st.html(webui.hero("🏀 NBA 比分<span>预测</span>", "每天的比赛和预测比分"))


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.markdown("#### 数据")
    st.caption(f"{season_str(CURRENT_SEASON)} 赛季 · 比赛数据截至 {ctx.pr.last_date:%Y-%m-%d}")
    st.caption(f"伤病报告：{REPORT or '没拿到（按全员健康算）'}")
    if st.button("重新读取伤病报告", help="NBA 每 15 分钟更新一次伤病报告", width="stretch"):
        if hasattr(ctx.pr, "_lu"):
            del ctx.pr._lu
        st.cache_data.clear()
        st.rerun()
    if st.button("更新全部数据（1–2 分钟）", help="重新拉本赛季的比赛、打法、球员数据", width="stretch"):
        from predict import refresh
        with st.spinner("更新中 ..."):
            refresh()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.markdown("#### 模型")
    st.caption("最终模型 = 实力（公式模型 + Elo + 对手调整评分）+ 赛程（背靠背）+ 阵容（伤病 + 阵容实力）。"
               "2021-22 ~ 2025-26 回测猜对 68.1% 的比赛，详见「模型表现」。")


# ---------------- 图 ----------------
def margin_chart(sim, away, home):
    d = api.margin_distribution(sim["margin"])
    p = sim["p_home"]
    fig = go.Figure()
    for name, part, color in ((f"{away} 赢 {1 - p:.1%}", d[d.分差 < 0], AWAY), (f"{home} 赢 {p:.1%}", d[d.分差 > 0], HOME)):
        fig.add_bar(x=part.分差, y=100 * part.比例, name=name, marker_color=color,
                    hovertemplate=f"{home} 得分 - {away} 得分 = %{{x:+d}}<br>%{{y:.1f}}% 的模拟<extra></extra>")
    fig.add_vline(x=0, line=dict(color=INK2, width=1.5, dash="dash"))
    fig.update_xaxes(title=f"分差（{home} 得分 - {away} 得分）", gridcolor=GRID, zeroline=False, linecolor=AXIS)
    fig.update_yaxes(title="占模拟次数（%）", gridcolor=GRID, zeroline=False)
    return style_fig(fig, 330, bargap=0.2, legend=dict(orientation="h", y=1.12, x=0))


def radar(cards: dict, colors: dict):
    names = list(next(iter(cards.values()))["ratings"])
    theta = names + names[:1]
    fig = go.Figure()
    fig.add_scatterpolar(r=[75] * len(theta), theta=theta, mode="lines", name="联盟平均 75",
                         line=dict(color=INK2, width=1.2, dash="dash"), hoverinfo="skip")
    for team, card in cards.items():
        r = list(card["ratings"].values())
        fig.add_scatterpolar(r=r + r[:1], theta=theta, name=f"{team} 总评 {card['overall']['总评']}",
                             fill="toself", fillcolor=rgba(colors[team], 0.10),
                             line=dict(color=colors[team], width=2),
                             marker=dict(size=8, color=colors[team], line=dict(color=SURFACE, width=2)),
                             hovertemplate=f"{team} %{{theta}} %{{r}}<extra></extra>")
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[30, 100], tickvals=[50, 75, 100], gridcolor=GRID,
                                                 showticklabels=False, linecolor=AXIS),
                                 angularaxis=dict(direction="clockwise", rotation=90, gridcolor=GRID, linecolor=AXIS)))
    return style_fig(fig, 380, legend=dict(orientation="h", y=-0.08, x=0), margin=dict(l=60, r=60, t=30, b=10))


# ---------------- 一场比赛的详情 ----------------
def injuries_block(col, team, adj, table, covered, use_lineup):
    with col:
        if not use_lineup:
            st.caption(f"{team}：这一天不用伤病报告（过去的比赛，或者没有最终模型）")
        elif not covered:
            st.caption(f"{team}：报告里还没有这一场，按全员健康算")
        else:
            st.markdown(f"**{team}** 阵容调整 **{adj:+.1f}** 分")
            if table.empty:
                st.caption("没有影响明显的伤病")
            else:
                st.dataframe(table, hide_index=True)


def render_matchup(hid, aid, neutral, date, rest=None, key=""):
    away, home = ABBR[aid], ABBR[hid]
    g = game(hid, aid, neutral, str(date), rest, REPORT)
    sim = simulation(hid, aid, neutral, REPORT)

    where = "中立场" if neutral else f"{home} 主场"
    st.html(webui.scoreboard(g, where, date, f"平均分差 {abs(g['mean_margin']):.1f} 分 · 总分约 {g['total']:.0f} · "
                                             f"约 {g['pace']:.0f} 个回合"))
    c = st.columns(4)
    c[0].metric(f"公式模型 · {home} 胜率", f"{g['p_formula']:.0%}", border=True)
    c[1].metric(f"Elo · {home} 胜率", f"{g['p_elo']:.0%}", border=True)
    if sim:
        c[2].metric(f"逐回合模拟 · {home} 胜率", f"{sim['p_home']:.0%}", border=True,
                    help="回测里略不如公式和 Elo，主要用来看比分分布")
    b2b = [t for t, b in ((away, g["b2b_away"]), (home, g["b2b_home"])) if b]
    c[3].metric("背靠背", "两队都是" if len(b2b) == 2 else (b2b[0] if b2b else "都不是"), border=True)

    left, right = st.columns([3, 2])
    with left.container(border=True, height="stretch"):
        if sim:
            st.markdown("**逐回合模拟 1 万场的分差分布**")
            st.plotly_chart(margin_chart(sim, away, home), key=f"{key}mc")
            q = lambda x: f"{np.percentile(x, 10):.0f}–{np.percentile(x, 90):.0f}"  # noqa: E731
            st.caption(f"80% 区间：{away} {q(sim['away'])} 分，{home} {q(sim['home'])} 分。加时概率 {sim['ot']:.1%}，"
                       f"{home} 赢 10 分以上 {(sim['margin'] >= 10).mean():.0%}，{away} 赢 10 分以上 {(sim['margin'] <= -10).mean():.0%}")
    with right.container(border=True, height="stretch"):
        cards = {away: api.style_card(ctx, aid), home: api.style_card(ctx, hid)}
        st.markdown("**2K 风格能力值**")
        st.plotly_chart(radar(cards, {away: AWAY, home: HOME}), key=f"{key}rd")

    st.html(webui.section("伤病", f"{g['report'] or '不适用'} · 影响 = 对本队的分差，负数 = 变弱"))
    a_col, h_col = (c.container(border=True) for c in st.columns(2))
    injuries_block(a_col, away, g["lineup_away"], g["injuries_away"], g["covered_away"], g["use_lineup"])
    injuries_block(h_col, home, g["lineup_home"], g["injuries_home"], g["covered_home"], g["use_lineup"])

    t_col, s_col = (c.container(border=True, height="stretch") for c in st.columns([3, 2]))
    with t_col:
        st.markdown("**数据对比**（效率和节奏混合了上赛季的先验；四要素是本赛季原始数据）")
        st.dataframe(api.team_table(ctx, aid, hid))
    with s_col:
        st.markdown("**打法**")
        for team, card in cards.items():
            st.markdown(f"- **{team}**：{card['type']}。打法最像的历史球队：{card['similar']}")
        st.caption("打法类型和对位不影响预测：第三到第五阶段的检验都没发现它们有额外的预测价值。")

    if sim:
        with st.expander("打法对位细节：碰上这个对手，出手分布和命中率怎么变"):
            st.caption("平时 = 对上联盟平均防守；本场 = 对上这个对手的防守；变化单位是百分点")
            cols = st.columns(2)
            for col, key, team, opp in ((cols[0], "away", away, home), (cols[1], "home", home, away)):
                t = sim["tables"][key]
                col.markdown(f"**{team} 进攻**（对上 {opp} 防守）每百回合 {t['ppp_base']:.1f} → {t['ppp_game']:.1f}")
                col.dataframe(t["table"])


# ---------------- 页面 ----------------
def model_table(games):
    """当天每场比赛，几个模型各自给的主队胜率。"""
    rows = []
    for g in games:
        fav, p = (g["home"], g["p_final"]) if g["p_final"] >= 0.5 else (g["away"], 1 - g["p_final"])
        rows.append({
            "对阵（客 @ 主）": f"{g['away']} @ {g['home']}" + ("（中立）" if g["neutral"] else ""),
            "预测比分": f"{g['away_pts']:.0f} : {g['home_pts']:.0f}",
            "平均分差": f"{g['mean_margin']:+.1f}",
            "主队胜率": round(100 * g["p_final"]),
            "看好": f"{fav} {p:.0%}",
            "阵容（主 − 客）": (f"{g['lineup_home'] - g['lineup_away']:+.1f}" if g["use_lineup"] else "—"),
            "公式": f"{g['p_formula']:.0%}", "Elo": f"{g['p_elo']:.0%}",
            "模拟": f"{g['p_sim']:.0%}" if "p_sim" in g else "—",
            "实际比分": f"{g['away_score']:.0f} : {g['home_score']:.0f}" if g["status"] == 3 else "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "主队胜率": st.column_config.ProgressColumn("主队胜率（最终模型）", format="%d%%", min_value=0, max_value=100),
        "平均分差": st.column_config.TextColumn(help="主队得分 − 客队得分的平均值（预测比分是看好的一方赢的话通常的比分）"),
        "阵容（主 − 客）": st.column_config.TextColumn(help="伤病让主队相对强了（+）或弱了（−）几分"),
    })


tab_day, tab_game, tab_map, tab_model = st.tabs(["今日比赛", "比赛详情", "打法地图", "模型表现"])

def reroll():
    st.session_state.seed += 1


with tab_day:
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2], vertical_alignment="bottom")
    date = c1.date_input("日期（美东时间）", value=api.today_et())
    upset = c2.toggle("🎲 爆冷模式", help="按模型的胜率随机模拟每场一次：胜率 30% 的一方，大约每 10 次里赢 3 次。"
                                       "只是看个热闹，存档的正式预测不变")
    if upset:
        st.session_state.setdefault("seed", 1)
        c3.number_input("随机种子", min_value=0, step=1, key="seed", help="同一个种子总是得到同一组结果")
        c4.button("🎲 再来一次", on_click=reroll, width="stretch")
    games, missing = day_predictions(str(date), REPORT)
    if not games:
        st.info("这一天没有常规赛。")
    elif upset:
        rng = np.random.default_rng(st.session_state.seed)
        sims = [api.random_game(ctx, g, rng) for g in games]
        st.html(webui.game_grid(games, sims))
        expected = sum(min(g["p_final"], 1 - g["p_final"]) for g in games)
        st.caption(f"这一组模拟爆冷 {sum(s['upset'] for s in sims)} 场。按胜率算，这一天平均会爆冷 {expected:.1f} 场"
                   f"（每场冷门一方的胜率加起来）。比分是随机抽的一场，卡片底部是模型的正式预测。")
    else:
        st.html(webui.game_grid(games))
        st.caption("比分是看好的一方赢的话通常的比分，条上是两队胜率。想看某一场的细节，点上面的「比赛详情」。")
    if missing:
        st.caption(f"⚠️ 有 {missing} 场已结束的比赛还没收进数据，打开左上角 » 侧栏点「更新全部数据」会更准。")
    if games and date <= ctx.pr.last_date.date():
        st.caption("这一天的结果已经算进评分里了，上面不是真正的赛前预测。")

with tab_game:
    CUSTOM = "自选两队"
    labels = [f"{g['away']} @ {g['home']}" for g in games]
    st.caption(f"{date} 的比赛（日期在「今日比赛」里换），或者自选任意两队")
    pick = st.pills("选一场", labels + [CUSTOM], default=(labels or [CUSTOM])[0],
                    label_visibility="collapsed") or (labels or [CUSTOM])[0]
    if pick != CUSTOM:
        g = games[labels.index(pick)]
        render_matchup(g["home_id"], g["away_id"], g["neutral"], date, g["rest"], key="day")
    else:
        abbrs = list(ABBR.sort_values())
        c1, c2, c3 = st.columns([2, 2, 1])
        away = c1.selectbox("客队", abbrs, index=abbrs.index("GSW") if "GSW" in abbrs else 0)
        home = c2.selectbox("主队", abbrs, index=abbrs.index("CLE") if "CLE" in abbrs else 1)
        neutral = c3.checkbox("中立场")
        if away == home:
            st.warning("选两支不同的球队。")
        else:
            st.caption("按今天（美东）比赛算：背靠背按已打完的比赛判断，伤病用最新的官方报告。")
            render_matchup(ID[home], ID[away], neutral, api.today_et(), key="pair")

with tab_map:
    df, info = ctx.all_styles, ctx.style_info
    cur = df.loc[CURRENT_SEASON]
    hist = df[df.index.get_level_values("SEASON") < CURRENT_SEASON]
    ax = info["map_axes"]
    st.markdown("**风格地图**：离得越近，打法越像。每个小图高亮一种打法类型（大点 = 本赛季球队，淡蓝 = 历史同类，灰 = 其他）。"
                "把鼠标放在点上看是哪支队。")
    st.caption(f"横轴：← {'、'.join(ax[0]['neg'][:2])}多 ｜ {'、'.join(ax[0]['pos'][:2])}多 →　　"
               f"纵轴：↓ {'、'.join(ax[1]['neg'][:2])}多 ｜ {'、'.join(ax[1]['pos'][:2])}多 ↑")
    clusters = info["clusters"]
    fig = make_subplots(2, 3, subplot_titles=[c["name"] for c in clusters], horizontal_spacing=0.03, vertical_spacing=0.08)
    label = lambda d: [f"{season_str(s)} {t} · {st_}" for (s, _), t, st_ in zip(d.index, d.TEAM, d.STYLE)]  # noqa: E731
    for i, c in enumerate(clusters):
        row, col = i // 3 + 1, i % 3 + 1
        h = hist[hist.CLUSTER == c["id"]]
        k = cur[cur.CLUSTER == c["id"]]
        fig.add_scatter(x=df.MAP_X, y=df.MAP_Y, mode="markers", marker=dict(size=4, color=CONTEXT),
                        text=label(df), hovertemplate="%{text}<extra></extra>", row=row, col=col, showlegend=False)
        fig.add_scatter(x=h.MAP_X, y=h.MAP_Y, mode="markers", marker=dict(size=6, color=rgba(AWAY, 0.35)),
                        text=label(h), hovertemplate="%{text}<extra></extra>", row=row, col=col, showlegend=False)
        fig.add_scatter(x=k.MAP_X, y=k.MAP_Y, mode="markers+text", text=list(k.TEAM), textposition="top center",
                        textfont=dict(size=11),
                        marker=dict(size=11, color=AWAY, line=dict(color=SURFACE, width=2)),
                        customdata=[f"{t} · {r.W}-{r.GP - r.W} · 总评 {r.R_总评}" for t, r in zip(k.TEAM, k.itertuples())],
                        hovertemplate="%{customdata}<extra></extra>", row=row, col=col, showlegend=False)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, linecolor=AXIS, mirror=True)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, linecolor=AXIS, mirror=True)
    st.plotly_chart(style_fig(fig, 720), key="stylemap")

    team = st.selectbox("看一支球队", list(ABBR.sort_values()), key="mapteam")
    tid = ID[team]
    card = api.style_card(ctx, tid)
    l, r = st.columns([2, 3])
    with l:
        st.plotly_chart(radar({team: card}, {team: AWAY}), key="maprad")
    with r:
        import style
        st.markdown(f"**{team}**：{card['type']}　总评 {card['overall']['总评']}（进攻 {card['overall']['进攻']}，防守 {card['overall']['防守']}）")
        z = cur.loc[tid, [f"Z_{f}" for f in style.STYLE_FEATURES]].astype(float)
        z.index = [style.FEATURE_LABELS[c[2:]] for c in z.index]
        z = z.sort_values(ascending=False)
        st.markdown("最突出：" + "、".join(f"{k} {v:+.1f}σ" for k, v in z.head(4).items()))
        st.markdown("最少用：" + "、".join(f"{k} {v:+.1f}σ" for k, v in z.tail(3)[::-1].items()))
        sim3 = style.similar_teams(df, CURRENT_SEASON, tid, 3)
        st.markdown("打法最像的历史球队：")
        st.dataframe(pd.DataFrame({"赛季": [season_str(s) for s, _ in sim3.index], "球队": sim3.TEAM,
                                   "战绩": [f"{w}-{g - w}" for w, g in zip(sim3.W, sim3.GP)],
                                   "净效率": sim3.NET.round(1), "类型": sim3.STYLE}), hide_index=True)
    with st.expander("6 种打法类型各自的特点（热力图）"):
        st.image(str(RESULTS_DIR / "style" / "cluster_profiles.png"))

with tab_model:
    live = LIVE
    k = st.columns(4)
    k[0].metric("回测 · 猜对胜负", "68.1%", border=True, help="2021-22 ~ 2025-26 共 6150 场逐季滚动验证")
    k[1].metric("回测 · 对数损失", "0.601", border=True, help="越低越好；永远猜 50% 是 0.693")
    k[2].metric("回测 · 分差误差", "10.7 分", border=True, help="预测平均分差和实际分差的平均绝对误差")
    k[3].metric("真实战绩 · 猜对", LIVE_REC, border=True, help="开赛前自动存档的预测")
    if games:
        st.html(webui.section(f"{date} 每场各模型的胜率", "公式 / Elo / 模拟三列是主队胜率；日期在「今日比赛」里换"))
        model_table(games)
    st.html(webui.section("真实战绩", "开赛前自动存档的预测，比赛打完自动补上比分"))
    if live.empty:
        st.caption("还没有打完的存档比赛。每次打开「今日比赛」看还没开打的比赛，预测都会自动存档。")
    else:
        st.dataframe(live.rename_axis("日期").reset_index(), hide_index=True, column_config={
            "准确率": st.column_config.NumberColumn(format="percent"),
            "预期猜对": st.column_config.NumberColumn(format="%.1f"),
            "对数损失": st.column_config.NumberColumn(format="%.3f"),
            "分差误差": st.column_config.NumberColumn(format="%.1f")})
        st.caption("预期猜对 = 每场看好一方的胜率加起来，实际猜对数和它接近说明胜率给得准。"
                   "回测水平：准确率约 68%，对数损失约 0.60，分差误差约 10.7 分")
    st.html(webui.section("每一步加了什么、准了多少", "逐季滚动验证，2021-22 ~ 2025-26 共 6150 场，每个赛季只用它之前的数据训练"))
    path = RESULTS_DIR / "ml" / "rolling_predictions.csv"
    if path.exists():
        rp = pd.read_csv(path)
        y = (rp.MARGIN > 0).astype(int).to_numpy()
        rows = []
        for col in [c for c in rp.columns if c.endswith("_胜率")]:
            p = np.clip(rp[col].to_numpy(), 1e-6, 1 - 1e-6)
            rows.append({"模型": col.removesuffix("_胜率"),
                         "猜对胜负": ((p >= 0.5) == (y == 1)).mean(),
                         "Brier（越低越好）": ((p - y) ** 2).mean(),
                         "对数损失（越低越好）": -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()})
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "猜对胜负": st.column_config.NumberColumn(format="percent"),
            "Brier（越低越好）": st.column_config.NumberColumn(format="%.4f"),
            "对数损失（越低越好）": st.column_config.NumberColumn(format="%.4f")})
    st.image(str(RESULTS_DIR / "ml" / "ablation.png"), width=900)
    st.markdown("""
- **最有用的是阵容（伤病）**：知道今晚谁上场，比其他所有东西加起来都有用。注意回测用的是实际上场名单，实时预测靠赛前伤病报告，效果会打点折扣
- **背靠背也有用**：背靠背的一方大约少 2 分
- **打法和打法对位没有额外帮助**：球队打法确实不一样，但在知道两队实力之后，再加打法特征反而过拟合
- **逐回合模拟**猜胜负略不如公式模型，但给出的比分区间是准的（80% 区间实际覆盖 77.9%）
""")
    for title, name in (("公式模型和 Elo（第二阶段）", "report.md"), ("逐回合模拟（第四阶段）", "sim_report.md"),
                        ("机器学习和伤病（第五阶段之后）", "ml_report.md")):
        p = RESULTS_DIR / name
        if p.exists():
            with st.expander(f"完整报告：{title}"):
                st.markdown("\n".join(l for l in p.read_text().splitlines() if not l.startswith("![")))
