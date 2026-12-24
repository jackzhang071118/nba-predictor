"""打法画像：每队每个赛季的打法特征、2K 风格能力值、打法类型（聚类）。

两类东西要分开：
- 打法（选择做什么）：出手结构、节奏、各种战术的使用频率 → 用来聚类，决定"是哪种球队"
- 能力（做得多好）：命中率、效率、防守 → 用来算 2K 能力值，画雷达图
如果混在一起聚类，分出来的只会是"强队"和"弱队"。

所有指标都在同一赛季内标准化（和当季联盟比）。联盟整体一直在变：
2015-16 三分出手占比 28%，2026-27 已经 43%。不这样做的话，聚类只会按年代分。

用法：
    python src/style.py              # 重新计算，打印本赛季 30 队的打法类型和能力值，画图
    python src/style.py GSW          # 单队详情：能力值、打法特点、最像的历史球队
    python src/style.py GSW CLE      # 两队对比，画叠在一起的雷达图
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from config import CURRENT_SEASON, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, season_str
from process import load_processed

STYLE_RAW = RAW_DIR / "style"
STYLE_RESULTS = RESULTS_DIR / "style"
STYLES_PATH = PROCESSED_DIR / "team_styles.csv"
CLUSTERS_PATH = STYLE_RESULTS / "clusters.json"
STYLE_FIRST_SEASON = 2015
N_CLUSTERS = 6

# ---------- 打法特征（用来聚类）：值 = 这个特征偏高时的标签 ----------
STYLE_FEATURES = {
    "FG3A_RATE": "三分",          # 三分出手 / 总出手
    "RIM_RATE": "冲框",           # 篮下出手占比
    "MID_RATE": "中投",           # 中投出手占比
    "FTA_RATE": "造犯规",         # 罚球次数 / 出手
    "PACE": "快节奏",
    "AST_RATE": "团队传球",       # 助攻 / 命中
    "ORB_PCT": "冲前场板",
    "PT_Isolation": "单打",
    "PT_Transition": "快攻",
    "PT_PRBallHandler": "挡拆持球",
    "PT_PRRollMan": "挡拆顺下",
    "PT_Postup": "背身",
    "PT_Spotup": "定点投射",
    "PT_Handoff": "手递手",
    "PT_Cut": "空切",
    "PT_OffScreen": "无球跑位",
}

# ---------- 2K 能力值：几个指标（同赛季标准化后）的加权和；负权重 = 越低越好 ----------
RATINGS = {
    "三分": {"FG3_PCT": 0.6, "FG3A_RATE": 0.4},
    "内线": {"RIM_PCT": 0.5, "RIM_RATE": 0.3, "PAINT_PCT": 0.2},
    "中投": {"MID_PCT": 0.7, "MID_RATE": 0.3},
    "组织": {"AST_RATE": 0.5, "TOV_PCT": -0.5},
    "快攻": {"PT_Transition": 0.5, "PPP_Transition": 0.5},
    "篮板": {"ORB_PCT": 0.5, "DRB_PCT": 0.5},
    "外线防守": {"OPP_FG3_PCT": -0.4, "OPP_FG3A_RATE": -0.3, "OPP_TOV_PCT": 0.3},
    "内线防守": {"OPP_RIM_PCT": -0.4, "OPP_RIM_RATE": -0.3, "BLK_PCT": 0.3},
}
OVERALL = {"总评": {"NET": 1.0}, "进攻": {"ORTG": 1.0}, "防守": {"DRTG": -1.0}}

FEATURE_LABELS = {
    "FG3A_RATE": "三分出手占比", "RIM_RATE": "篮下出手占比", "MID_RATE": "中投出手占比",
    "FTA_RATE": "罚球/出手", "PACE": "节奏", "AST_RATE": "助攻/命中", "ORB_PCT": "进攻篮板率",
    "PT_Isolation": "单打频率", "PT_Transition": "快攻频率", "PT_PRBallHandler": "挡拆持球频率",
    "PT_PRRollMan": "挡拆顺下频率", "PT_Postup": "背身频率", "PT_Spotup": "定点投篮频率",
    "PT_Handoff": "手递手频率", "PT_Cut": "空切频率", "PT_OffScreen": "无球掩护频率",
}

SHOT_ZONES = ["RA", "PAINT", "MID", "LC3", "RC3", "ATB3", "BACK"]  # 加起来 = 全部出手


def rating_scale(z):
    """2K 风格：联盟平均 = 75，每高一个标准差 +10。"""
    return np.clip(np.round(75 + 10 * z), 25, 99).astype(int)


# ---------------- 汇总特征 ----------------
def _box_features(tg: pd.DataFrame) -> pd.DataFrame:
    tg = tg[tg.SEASON >= STYLE_FIRST_SEASON].assign(WIN=lambda d: (d.PTS > d.OPP_PTS).astype(int))
    g = tg.groupby(["SEASON", "TEAM_ID"])
    s = g.sum(numeric_only=True)
    f = pd.DataFrame(index=s.index)
    f["TEAM"] = g.TEAM.last()
    f["GP"] = g.size()
    f["W"] = s.WIN
    f["PACE"] = s.POSS / (s.GAME_MIN / 48)
    f["ORTG"] = 100 * s.PTS / s.POSS
    f["DRTG"] = 100 * s.OPP_PTS / s.POSS
    f["NET"] = f.ORTG - f.DRTG
    f["EFG"] = (s.FGM + 0.5 * s.FG3M) / s.FGA
    f["TOV_PCT"] = s.TOV / (s.FGA + 0.44 * s.FTA + s.TOV)
    f["ORB_PCT"] = s.OREB / (s.OREB + s.OPP_DREB)
    f["DRB_PCT"] = s.DREB / (s.DREB + s.OPP_OREB)
    f["FTA_RATE"] = s.FTA / s.FGA
    f["FG3A_RATE"] = s.FG3A / s.FGA
    f["FG3_PCT"] = s.FG3M / s.FG3A
    f["AST_RATE"] = s.AST / s.FGM
    f["STL_PCT"] = s.STL / s.POSS
    f["BLK_PCT"] = s.BLK / (s.OPP_FGA - s.OPP_FG3A)
    f["OPP_EFG"] = (s.OPP_FGM + 0.5 * s.OPP_FG3M) / s.OPP_FGA
    f["OPP_TOV_PCT"] = s.OPP_TOV / (s.OPP_FGA + 0.44 * s.OPP_FTA + s.OPP_TOV)
    f["OPP_FG3A_RATE"] = s.OPP_FG3A / s.OPP_FGA
    f["OPP_FG3_PCT"] = s.OPP_FG3M / s.OPP_FG3A
    return f


def _shot_features(season: int) -> pd.DataFrame:
    s = pd.read_csv(STYLE_RAW / f"shots_{season_str(season)}.csv")
    f = pd.DataFrame({"TEAM_ID": s.TEAM_ID, "SEASON": season})
    for side in ("", "OPP_"):
        total = sum(s[f"{side}{z}_FGA"] for z in SHOT_ZONES)
        f[f"{side}RIM_RATE"] = s[f"{side}RA_FGA"] / total
        f[f"{side}PAINT_RATE"] = s[f"{side}PAINT_FGA"] / total
        f[f"{side}MID_RATE"] = s[f"{side}MID_FGA"] / total
        f[f"{side}C3_RATE"] = s[f"{side}C3_FGA"] / total
        f[f"{side}RIM_PCT"] = s[f"{side}RA_FGM"] / s[f"{side}RA_FGA"]
        f[f"{side}PAINT_PCT"] = s[f"{side}PAINT_FGM"] / s[f"{side}PAINT_FGA"]
        f[f"{side}MID_PCT"] = s[f"{side}MID_FGM"] / s[f"{side}MID_FGA"]
    return f.set_index(["SEASON", "TEAM_ID"])


def _playtype_features(season: int) -> pd.DataFrame:
    p = pd.read_csv(STYLE_RAW / f"playtypes_{season_str(season)}.csv")
    freq = p.pivot_table(index="TEAM_ID", columns="PLAY_TYPE", values="POSS_PCT").add_prefix("PT_")
    ppp = p.pivot_table(index="TEAM_ID", columns="PLAY_TYPE", values="PPP").add_prefix("PPP_")
    f = freq.join(ppp)
    f["SEASON"] = season
    return f.reset_index().set_index(["SEASON", "TEAM_ID"])


def team_season_features(tg: pd.DataFrame) -> pd.DataFrame:
    seasons = sorted(s for s in tg.SEASON.unique() if s >= STYLE_FIRST_SEASON)
    missing = [season_str(s) for s in seasons if not (STYLE_RAW / f"shots_{season_str(s)}.csv").exists()]
    if missing:
        raise SystemExit(f"缺少打法数据：{', '.join(missing)}。先运行 python src/fetch_style.py")
    shots = pd.concat([_shot_features(s) for s in seasons])
    pts = pd.concat([_playtype_features(s) for s in seasons])
    return _box_features(tg).join(shots).join(pts)


# ---------------- 标准化、能力值、聚类 ----------------
def add_zscores(df: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in df.columns if c not in ("TEAM", "GP", "W") and df[c].dtype.kind == "f"]
    z = df[num].groupby(level="SEASON").transform(lambda x: (x - x.mean()) / x.std())
    return df.join(z.add_prefix("Z_"))


def add_ratings(df: pd.DataFrame) -> pd.DataFrame:
    for name, weights in {**RATINGS, **OVERALL}.items():
        comp = sum(w * df[f"Z_{col}"] for col, w in weights.items())
        comp = comp.groupby(level="SEASON").transform(lambda x: (x - x.mean()) / x.std())
        df[f"R_{name}"] = rating_scale(comp)
    return df


def _style_matrix(df):
    return df[[f"Z_{c}" for c in STYLE_FEATURES]].to_numpy()


def fit_clusters(df: pd.DataFrame, k: int = N_CLUSTERS):
    """只用已经打完的赛季拟合（结果固定），进行中的赛季按最近的中心归类。"""
    done = df.index.get_level_values("SEASON") < CURRENT_SEASON
    X_all = _style_matrix(df)
    pca = PCA(n_components=0.85, random_state=0).fit(X_all[done])
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(pca.transform(X_all[done]))
    labels = km.predict(pca.transform(X_all))

    # 起名字：每一类在哪两个打法特征上最突出
    centers = pd.DataFrame(X_all[done], columns=list(STYLE_FEATURES)).groupby(labels[done]).mean()
    order = centers.max(axis=1).sort_values(ascending=False).index  # 特点最鲜明的类排前面
    info, names_used = [], set()
    for new_id, old_id in enumerate(order):
        c = centers.loc[old_id].sort_values(ascending=False)
        n_tags = 2
        name = " + ".join(STYLE_FEATURES[f] for f in c.index[:n_tags])
        while name in names_used:
            n_tags += 1
            name = " + ".join(STYLE_FEATURES[f] for f in c.index[:n_tags])
        names_used.add(name)
        info.append({
            "id": new_id, "old": int(old_id), "name": name + "型",
            "high": {f: round(float(c[f]), 2) for f in c.index[:4]},
            "low": {f: round(float(c[f]), 2) for f in c.index[::-1][:3]},
        })
    remap = {d["old"]: d["id"] for d in info}
    sil = silhouette_score(pca.transform(X_all[done]), km.labels_)

    # 风格地图：把 16 个特征压成 2 个方向，记下每个方向两端分别是哪些特征
    pca2 = PCA(n_components=2, random_state=0).fit(X_all[done])
    coords = pca2.transform(X_all)
    axes = []
    for comp in pca2.components_:
        s = pd.Series(comp, index=list(STYLE_FEATURES)).sort_values()
        axes.append({"neg": [STYLE_FEATURES[f] for f in s.index[:3]],
                     "pos": [STYLE_FEATURES[f] for f in s.index[::-1][:3]]})
    return np.array([remap[l] for l in labels]), info, sil, coords, axes


def similar_teams(df: pd.DataFrame, season: int, team_id: int, n: int = 3) -> pd.DataFrame:
    """打法最像的历史球队（不算同一赛季）：打法特征空间里的欧氏距离。"""
    X = pd.DataFrame(_style_matrix(df), index=df.index)
    target = X.loc[(season, team_id)].to_numpy()
    others = X[X.index.get_level_values("SEASON") != season]
    d = np.sqrt(((others.to_numpy() - target) ** 2).sum(axis=1))
    idx = others.index[np.argsort(d)[:n]]
    out = df.loc[idx, ["TEAM", "W", "GP", "NET", "STYLE"]].copy()
    out["距离"] = np.sort(d)[:n]
    return out


# ---------------- 入口 ----------------
def build(k: int = N_CLUSTERS, verbose: bool = True) -> pd.DataFrame:
    tg, _ = load_processed()
    df = add_ratings(add_zscores(team_season_features(tg)))
    labels, info, sil, coords, axes = fit_clusters(df, k)
    df["CLUSTER"] = labels
    df["STYLE"] = [info[l]["name"] for l in labels]
    df["MAP_X"], df["MAP_Y"] = coords[:, 0], coords[:, 1]

    STYLE_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(STYLES_PATH)
    CLUSTERS_PATH.write_text(json.dumps({"k": k, "silhouette": sil, "clusters": info, "map_axes": axes},
                                        ensure_ascii=False, indent=2))
    if verbose:
        n_seasons = df.index.get_level_values("SEASON").nunique()
        print(f"{len(df)} 个球队赛季（{n_seasons} 个赛季），分成 {k} 类，轮廓系数 {sil:.3f}")
    return df


def load_styles():
    if not STYLES_PATH.exists():
        raise SystemExit("还没有打法数据，先运行 python src/style.py")
    df = pd.read_csv(STYLES_PATH).set_index(["SEASON", "TEAM_ID"])
    return df, json.loads(CLUSTERS_PATH.read_text())


def rating_cols():
    return [f"R_{n}" for n in RATINGS]


def cluster_summary(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    done = df[df.index.get_level_values("SEASON") < CURRENT_SEASON]
    rows = []
    for c in info["clusters"]:
        m = done[done.CLUSTER == c["id"]]
        cur = df.loc[CURRENT_SEASON]
        cur = cur[cur.CLUSTER == c["id"]]
        best = m.sort_values("NET", ascending=False).head(3)
        rows.append({
            "类型": c["name"],
            "历史队数": len(m),
            "平均胜率": m.W.sum() / m.GP.sum(),
            "平均净效率": m.NET.mean(),
            "突出": "、".join(f"{FEATURE_LABELS[f]} {v:+.1f}" for f, v in list(c["high"].items())[:3]),
            "偏少": "、".join(f"{FEATURE_LABELS[f]} {v:+.1f}" for f, v in list(c["low"].items())[:2]),
            "历史代表": "、".join(f"{season_str(s)[2:]} {t}" for (s, _), t in best.TEAM.items()),
            "本赛季": " ".join(sorted(cur.TEAM)),
        })
    return pd.DataFrame(rows)


def show_team(df, abbr):
    cur = df.loc[CURRENT_SEASON]
    hit = cur[cur.TEAM == abbr.upper()]
    if hit.empty:
        raise SystemExit(f"不认识 {abbr}。可用的球队：{' '.join(sorted(cur.TEAM))}")
    tid = hit.index[0]
    r = hit.iloc[0]
    print(f"\n{r.TEAM}  {season_str(CURRENT_SEASON)}  {r.W}-{r.GP - r.W}  打法类型：{r.STYLE}")
    print(f"总评 {r.R_总评}   进攻 {r.R_进攻}   防守 {r.R_防守}")
    print("  ".join(f"{c[2:]} {r[c]}" for c in rating_cols()))

    z = r[[f"Z_{c}" for c in STYLE_FEATURES]].astype(float)
    z.index = [FEATURE_LABELS[c[2:]] for c in z.index]
    z = z.sort_values(ascending=False)
    print("\n最突出：" + "、".join(f"{k} {v:+.1f}σ" for k, v in z.head(4).items()))
    print("最少用：" + "、".join(f"{k} {v:+.1f}σ" for k, v in z.tail(3)[::-1].items()))
    print("（σ = 比联盟平均高几个标准差）")

    print("\n打法最像的历史球队：")
    sim = similar_teams(df, CURRENT_SEASON, tid)
    for (s, _), x in sim.iterrows():
        print(f"  {season_str(s)} {x.TEAM:<4} {x.W}-{x.GP - x.W:<3} 净效率 {x.NET:+5.1f}  {x.STYLE}")
    return tid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("teams", nargs="*")
    p.add_argument("--k", type=int, default=N_CLUSTERS, help="分几类")
    p.add_argument("--no-charts", action="store_true")
    args = p.parse_args()

    if args.teams:
        df, info = load_styles()
        for t in args.teams:
            show_team(df, t)
        if not args.no_charts:
            import style_charts
            path = style_charts.radar_compare(df, [t.upper() for t in args.teams])
            print(f"\n雷达图：{path.relative_to(STYLE_RESULTS.parent.parent)}")
        return

    df = build(args.k)
    _, info = load_styles()
    print("\n===== 打法类型（用 2015-16 ~ 2025-26 拟合） =====")
    summary = cluster_summary(df, info)
    for _, r in summary.iterrows():
        print(f"\n【{r.类型}】 历史 {r.历史队数} 队，平均胜率 {r.平均胜率:.1%}，平均净效率 {r.平均净效率:+.1f}")
        print(f"  突出：{r.突出}")
        print(f"  偏少：{r.偏少}")
        print(f"  历史代表：{r.历史代表}")
        print(f"  本赛季：{r.本赛季 or '—'}")

    cur = df.loc[CURRENT_SEASON].sort_values("R_总评", ascending=False)
    cols = ["TEAM", "W", "GP", "STYLE", "R_总评", "R_进攻", "R_防守"] + rating_cols()
    table = cur[cols].rename(columns=lambda c: c[2:] if c.startswith("R_") else c)
    print(f"\n===== {season_str(CURRENT_SEASON)} 球队能力值（75 = 联盟平均） =====")
    print(table.to_string(index=False))

    (STYLE_RESULTS / "clusters.md").write_text(
        f"# 打法类型\n\n用 2015-16 ~ 2025-26 赛季拟合，{info['k']} 类，轮廓系数 {info['silhouette']:.3f}。"
        "数字是比当季联盟平均高（+）或低（−）几个标准差。\n\n" + summary.to_markdown(index=False, floatfmt=".3f")
        + f"\n\n# {season_str(CURRENT_SEASON)} 球队能力值\n\n" + table.to_markdown(index=False) + "\n")

    if not args.no_charts:
        import style_charts
        for path in style_charts.draw_all(df, info):
            print(f"已保存 {path.relative_to(STYLE_RESULTS.parent.parent)}")


if __name__ == "__main__":
    main()
