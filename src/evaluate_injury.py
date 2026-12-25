"""检验伤病报告的真实效果（2025-26 赛季）。

回测里"阵容"一项用的是实际上场名单，相当于赛前完全知道谁上场。真实预测只能用赛前的官方伤病报告。
这里补下载 2025-26 每个比赛日、第一场开赛前约 1 小时的那份报告，按报告算阵容调整，比较三种情况：
- 不看伤病：阵容调整 = 0（相当于"实力 + 赛程"）
- 赛前伤病报告：真实预测时能拿到的
- 已知谁上场：回测用的上限
模型用 2016-17 ~ 2024-25 训练的"实力 + 赛程 + 阵容"（和滚动验证的最后一折一样）。

用法：python src/evaluate_injury.py（第一次要下载约 160 份报告，几分钟）
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupKFold, cross_val_predict

from config import RAW_DIR, RESULTS_DIR, TEST_SEASON, season_str
from evaluate import score
from features import feature_groups, load_features
from injury import INJURY_DIR, URL, _report_name, attach_player_ids, parse, team_name_map
from lineup import run
from ml import ridge
from players import load_player_logs


def pregame_report(tip):
    """开赛前约 1 小时（往前最多找 3 小时）的那份报告，下载到 data/raw/injury/。"""
    t = (tip - timedelta(hours=1)).replace(second=0, microsecond=0)
    t = t.replace(minute=t.minute - t.minute % 15)
    for _ in range(12):
        path = INJURY_DIR / _report_name(t)
        if path.exists():
            return path
        req = urllib.request.Request(URL.format(name=path.name), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.status == 200 and r.headers.get_content_type() == "application/pdf":
                    path.write_bytes(r.read())
                    return path
        except Exception:
            pass
        t -= timedelta(minutes=15)
    return None


def main():
    from nba_api.stats.endpoints import scheduleleaguev2
    sched = scheduleleaguev2.ScheduleLeagueV2(season=season_str(TEST_SEASON), timeout=60).get_data_frames()[0]
    sched = sched[sched.gameId.str.startswith("002")].copy()
    sched["tip"] = pd.to_datetime(sched.gameDateTimeEst.str.replace("Z", ""))
    sched["d"] = sched.tip.dt.normalize()
    INJURY_DIR.mkdir(parents=True, exist_ok=True)

    logs = load_player_logs(seasons=[TEST_SEASON - 1, TEST_SEASON])
    teams = team_name_map(pd.read_csv(RAW_DIR / f"gamelog_{season_str(TEST_SEASON)}.csv"))
    reports, missing = {}, 0
    tips = sched.groupby("d").tip.min()
    with ThreadPoolExecutor(8) as ex:      # 报告要一份份试，并行快很多
        paths = list(ex.map(pregame_report, tips))
    for d, path in zip(tips.index, paths):
        if path is None:
            missing += 1
            continue
        rep = parse(path, teams)
        if len(rep):
            rep = attach_player_ids(rep, logs)
            reports[d] = rep[(rep.GAME_DATE == d) & rep.PLAYER_ID.notna()]
    print(f"{len(reports)} 个比赛日有赛前报告，{missing} 天没找到")

    # 每场开打前：按报告算阵容调整（球员状态 → 上场概率 → 预计分钟）
    rows = []
    date_of = dict(zip(logs.GAME_ID, logs.GAME_DATE))

    def record(tr, gid, tid, players):
        d = date_of[gid]
        rep = reports.get(d)
        if rep is None:
            return
        listed = rep[rep.TEAM_ID == tid]
        adj, _ = tr.adjustment(tid, minutes=tr.live_minutes(tid, dict(zip(listed.PLAYER_ID, listed.P_PLAY))))
        rows.append({"GAME_ID": gid, "TEAM_ID": tid, "ADJ_REPORT": adj})

    run(logs, [TEST_SEASON], record)
    rep_adj = pd.DataFrame(rows).set_index(["GAME_ID", "TEAM_ID"]).ADJ_REPORT

    f = load_features()
    g = feature_groups(f.columns)
    cols = g["A"] + g["B"] + g["L"]
    train, test = f[f.SEASON < TEST_SEASON], f[f.SEASON == TEST_SEASON].copy()
    from process import load_processed
    _, games = load_processed()
    test = test.merge(games[["GAME_ID", "HOME_ID", "AWAY_ID"]], on="GAME_ID")
    h = rep_adj.reindex(pd.MultiIndex.from_arrays([test.GAME_ID, test.HOME_ID])).to_numpy()
    a = rep_adj.reindex(pd.MultiIndex.from_arrays([test.GAME_ID, test.AWAY_ID])).to_numpy()
    test["lineup_report"] = h - a
    test = test[test.lineup_report.notna()]

    oof = cross_val_predict(ridge(), train[cols], train.MARGIN, groups=train.SEASON, cv=GroupKFold(5))
    sigma = float(np.std(train.MARGIN - oof))
    model = ridge().fit(train[cols], train.MARGIN)

    y, m = test.HOME_WIN.to_numpy(), test.MARGIN.to_numpy()
    out = {}
    for name, lineup in (("不看伤病", np.zeros(len(test))), ("赛前伤病报告", test.lineup_report.to_numpy()),
                         ("已知谁上场（回测上限）", test.lineup_adj.to_numpy())):
        x = test[cols].copy()
        x["lineup_adj"] = lineup
        pm = model.predict(x)
        out[name] = score(norm.cdf(pm / sigma), y, pm, m)
    t = pd.DataFrame(out).T.drop(columns="总分误差")
    gain = (t.对数损失["不看伤病"] - t.对数损失) / (t.对数损失["不看伤病"] - t.对数损失["已知谁上场（回测上限）"])
    t["拿到上限提升的比例"] = gain
    corr = np.corrcoef(test.lineup_report, test.lineup_adj)[0, 1]
    print(f"{len(test)} 场比赛（{season_str(TEST_SEASON)}）；赛前报告算出的阵容差和实际上场算出的相关系数 {corr:.2f}\n")
    print(t.to_string(formatters={"准确率": "{:.1%}".format, "拿到上限提升的比例": "{:.0%}".format}))
    (RESULTS_DIR / "injury_report_check.md").write_text(
        f"# 伤病报告的真实效果（{season_str(TEST_SEASON)}，{len(test)} 场）\n\n"
        f"每个比赛日用第一场开赛前约 1 小时的官方伤病报告。赛前报告算出的阵容差和实际上场算出的相关系数 {corr:.2f}。\n\n"
        + t.to_markdown(floatfmt=".4f") + "\n")


if __name__ == "__main__":
    main()
