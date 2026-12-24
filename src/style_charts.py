"""打法画像的图，存到 results/style/：

- cluster_profiles.png：每种打法类型在 16 个打法特征上比联盟多还是少（热力图）
- style_map.png：风格地图，6 个小图各高亮一种类型，本赛季球队标出名字
- radar_all.png：本赛季 30 队的 2K 风格能力雷达图
- radar_<队>_<队>.png：两三支队叠在一起对比
"""
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 中文字体只有细体时的提示，不影响显示
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from adjustText import adjust_text  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import CURRENT_SEASON, season_str  # noqa: E402
from style import FEATURE_LABELS, RATINGS, STYLE_FEATURES, STYLE_RESULTS, rating_cols  # noqa: E402

# ---- 配色（数据可视化规范里的默认色板，前三个颜色互相之间色弱也能分清） ----
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2 = "#191919", "#666666"           # 主文字 / 次要文字
GRID, AXIS = "#e7e7e7", "#c2c2c2"          # 网格线 / 坐标轴
CONTEXT = "#d9d9d9"                        # 背景里的"其他"点
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#c42f30"])

plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "figure.facecolor": "white",
})

STYLE_ORDER = ["FG3A_RATE", "RIM_RATE", "MID_RATE", "FTA_RATE",            # 出手结构
               "PACE", "PT_Transition", "AST_RATE", "ORB_PCT",             # 节奏、传球、篮板
               "PT_PRBallHandler", "PT_PRRollMan", "PT_Isolation", "PT_Postup",  # 战术
               "PT_Spotup", "PT_Handoff", "PT_Cut", "PT_OffScreen"]
SHORT = {"FG3A_RATE": "三分出手", "RIM_RATE": "篮下出手", "MID_RATE": "中投出手", "FTA_RATE": "造罚球",
         "PACE": "节奏", "PT_Transition": "快攻", "AST_RATE": "助攻率", "ORB_PCT": "前场板",
         "PT_PRBallHandler": "挡拆持球", "PT_PRRollMan": "挡拆顺下", "PT_Isolation": "单打",
         "PT_Postup": "背身", "PT_Spotup": "定点投篮", "PT_Handoff": "手递手", "PT_Cut": "空切",
         "PT_OffScreen": "无球掩护"}
assert set(STYLE_ORDER) == set(STYLE_FEATURES) == set(SHORT) == set(FEATURE_LABELS)


def _save(fig, name):
    STYLE_RESULTS.mkdir(parents=True, exist_ok=True)
    path = STYLE_RESULTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------- 1. 打法类型热力图 ----------------
def cluster_profiles(df, info):
    done = df[df.index.get_level_values("SEASON") < CURRENT_SEASON]
    clusters = info["clusters"]
    M = np.array([[done[done.CLUSTER == c["id"]][f"Z_{f}"].mean() for f in STYLE_ORDER] for c in clusters])
    counts = [int((done.CLUSTER == c["id"]).sum()) for c in clusters]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.pcolormesh(M, cmap=DIVERGING, vmin=-2, vmax=2, edgecolors="white", linewidth=2)
    ax.invert_yaxis()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if abs(v) >= 0.7:   # 只标明显的格子
                ax.text(j + 0.5, i + 0.5, f"{v:+.1f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) >= 1.2 else "#0b0b0b")
    ax.set_xticks(np.arange(len(STYLE_ORDER)) + 0.5, [SHORT[f] for f in STYLE_ORDER], fontsize=10)
    ax.set_yticks(np.arange(len(clusters)) + 0.5,
                  [f"{c['name']}（{n} 队）" for c, n in zip(clusters, counts)], fontsize=10, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for x, label in ((0, "出手结构"), (4, "节奏 · 传球 · 篮板"), (8, "战术使用频率")):
        ax.text(x + 0.05, -0.12, label, fontsize=9, color=INK2, va="bottom")
    ax.axvline(4, color="white", lw=6)
    ax.axvline(8, color="white", lw=6)

    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-2, 2))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.015, ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    cb.set_label("比当季联盟平均（标准差）", fontsize=9, color=INK2)
    fig.suptitle("6 种打法类型的特点", x=0.01, y=1.06, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.985, "2015-16 ~ 2025-26 共 330 个球队赛季 · 红 = 比当季联盟用得多，蓝 = 用得少，"
             "只标出 ±0.7 个标准差以上的格子", ha="left", fontsize=10, color=INK2)
    return _save(fig, "cluster_profiles.png")


# ---------------- 2. 风格地图 ----------------
def style_map(df, info):
    clusters = info["clusters"]
    axes_desc = info["map_axes"]
    cur = df.loc[CURRENT_SEASON]
    hist = df[df.index.get_level_values("SEASON") < CURRENT_SEASON]

    fig, axs = plt.subplots(2, 3, figsize=(15, 9.6), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, clusters):
        ax.scatter(df.MAP_X, df.MAP_Y, s=9, color=CONTEXT, linewidths=0, zorder=1)
        h = hist[hist.CLUSTER == c["id"]]
        ax.scatter(h.MAP_X, h.MAP_Y, s=16, color=SERIES[0], alpha=0.35, linewidths=0, zorder=2)
        k = cur[cur.CLUSTER == c["id"]]
        ax.scatter(k.MAP_X, k.MAP_Y, s=64, color=SERIES[0], edgecolors="white", linewidths=2, zorder=3)
        labels = [ax.text(r.MAP_X, r.MAP_Y, f" {r.TEAM}", fontsize=9, color=INK, zorder=4) for _, r in k.iterrows()]
        if len(labels) > 1:   # 名字挤在一起时自动错开，必要时画一条细线连回点
            adjust_text(labels, x=k.MAP_X.to_numpy(), y=k.MAP_Y.to_numpy(), ax=ax, expand=(1.4, 1.6),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.set_title(f"{c['name']}", loc="left", fontsize=12, color=INK, pad=20)
        ax.text(0.0, 1.012, f"历史 {len(h)} 队 · 本赛季 {len(k)} 队", transform=ax.transAxes,
                fontsize=9, color=INK2, va="bottom")
        ax.set_xticks([]), ax.set_yticks([])

    x_desc = f"← {'、'.join(axes_desc[0]['neg'][:2])}多        {'、'.join(axes_desc[0]['pos'][:2])}多 →"
    y_desc = f"← {'、'.join(axes_desc[1]['neg'][:2])}多        {'、'.join(axes_desc[1]['pos'][:2])}多 →"
    for ax in axs[-1]:
        ax.set_xlabel(x_desc, fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel(y_desc, fontsize=9)
    fig.suptitle(f"风格地图：离得越近，打法越像（大点 = {season_str(CURRENT_SEASON)} 球队，淡蓝 = 历史同类球队，灰 = 其他）",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, "style_map.png")


# ---------------- 3. 雷达图 ----------------
def _radar_axes(ax, small=False):
    names = list(RATINGS)
    angles = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(30, 100)
    ax.set_yticks([50, 100])
    ax.set_yticklabels([] if small else ["50", "100"], fontsize=7, color=INK2)
    ax.set_xticks(angles, names, fontsize=8 if small else 11, color=INK2 if small else INK)
    ax.tick_params(axis="x", pad=0 if small else 6)
    ax.grid(color=GRID, linewidth=1)
    ax.spines["polar"].set_color(AXIS)
    # 联盟平均 75 的参考圈
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(t, np.full_like(t, 75), color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    return angles


def _radar_shape(ax, angles, values, color, small=False):
    a = np.append(angles, angles[0])
    v = np.append(values, values[0])
    ax.fill(a, v, color=color, alpha=0.10, zorder=2)
    ax.plot(a, v, color=color, lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    if not small:
        ax.scatter(angles, values, s=40, color=color, edgecolors="white", linewidths=2, zorder=4)


def radar_all(df):
    cur = df.loc[CURRENT_SEASON].sort_values("R_总评", ascending=False)
    fig, axs = plt.subplots(5, 6, figsize=(19, 17.5), subplot_kw={"projection": "polar"})
    for ax, (_, r) in zip(axs.flat, cur.iterrows()):
        angles = _radar_axes(ax, small=True)
        _radar_shape(ax, angles, r[rating_cols()].to_numpy(float), SERIES[0], small=True)
        ax.set_title(f"{r.TEAM}  总评 {r.R_总评}\n{r.STYLE}", fontsize=10, color=INK, pad=14, linespacing=1.5)
    fig.suptitle(f"{season_str(CURRENT_SEASON)} 球队能力值（按总评排序；虚线圈 = 联盟平均 75，外圈 = 100）",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5)
    return _save(fig, "radar_all.png")


def radar_compare(df, teams):
    if not 2 <= len(teams) <= 3:
        raise SystemExit("对比雷达图支持 2–3 支球队")
    cur = df.loc[CURRENT_SEASON].set_index("TEAM")
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"projection": "polar"})
    angles = _radar_axes(ax)
    handles = []
    for team, color in zip(teams, SERIES):
        r = cur.loc[team]
        _radar_shape(ax, angles, r[rating_cols()].to_numpy(float), color)
        handles.append(plt.Line2D([], [], color=color, lw=2, marker="o", markersize=7, markeredgecolor="white",
                                  label=f"{team}  总评 {r.R_总评} · {r.STYLE}"))
    handles.append(plt.Line2D([], [], color=INK2, lw=1.2, ls=(0, (6, 4)), label="联盟平均 75"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.12, 1.2), frameon=False, fontsize=10)
    return _save(fig, f"radar_{'_'.join(teams)}.png")


def draw_all(df, info):
    return [cluster_profiles(df, info), style_map(df, info), radar_all(df)]
