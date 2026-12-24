"""预测存档：每次预测某一天的比赛，自动把"开赛前"的预测存下来；比赛打完后补上实际比分，算真实战绩。

- 只存还没开打的比赛（开打后再预测就不算赛前了）
- 同一场预测了好几次，保留开打前最后一次（伤病报告最新）
- 文件：data/predictions/log.csv

用法：
    python src/predict.py --review   # 补上已经打完的比分，看真实战绩
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import ROOT

LOG_PATH = ROOT / "data" / "predictions" / "log.csv"
COLS = ["GAME_DATE", "GAME_ID", "AWAY", "HOME", "MADE_AT", "REPORT", "P_HOME", "PRED_AWAY_PTS",
        "PRED_HOME_PTS", "SHOW_AWAY_PTS", "SHOW_HOME_PTS", "P_FORMULA", "P_ELO", "LINEUP", "MODEL", "AWAY_PTS", "HOME_PTS"]


def load() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(LOG_PATH, dtype={"GAME_ID": str}).reindex(columns=COLS)


def save(rows: list[dict]):
    """rows：每场一个 dict（键见 COLS，不含实际比分）。只存还没开打的。"""
    if not rows:
        return
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    new = pd.DataFrame(rows).assign(MADE_AT=now)
    log = load()
    log = pd.concat([log[~log.GAME_ID.isin(new.GAME_ID)], new], ignore_index=True)[COLS]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.sort_values(["GAME_DATE", "GAME_ID"]).to_csv(LOG_PATH, index=False)


def fill_results(sched: pd.DataFrame) -> pd.DataFrame:
    """用赛程表里的比分补上已经打完的比赛。"""
    log = load()
    if log.empty:
        return log
    done = sched[sched.gameStatus == 3].set_index("gameId")
    todo = log.HOME_PTS.isna() & log.GAME_ID.isin(done.index)
    if not todo.any():
        return log
    log.loc[todo, "AWAY_PTS"] = log.loc[todo, "GAME_ID"].map(done.awayTeam_score).to_numpy()
    log.loc[todo, "HOME_PTS"] = log.loc[todo, "GAME_ID"].map(done.homeTeam_score).to_numpy()
    log.to_csv(LOG_PATH, index=False)
    return log


def summary(log: pd.DataFrame) -> pd.DataFrame:
    """每天一行 + 合计：场数、猜对、准确率、对数损失、分差误差。"""
    d = log.dropna(subset=["HOME_PTS"]).copy()
    if d.empty:
        return pd.DataFrame()
    win = (d.HOME_PTS > d.AWAY_PTS).astype(float)
    p = d.P_HOME.clip(1e-6, 1 - 1e-6)
    d["对"] = ((p >= 0.5) == (win == 1)).astype(int)
    d["ll"] = -(win * np.log(p) + (1 - win) * np.log(1 - p))
    d["err"] = ((d.PRED_HOME_PTS - d.PRED_AWAY_PTS) - (d.HOME_PTS - d.AWAY_PTS)).abs()
    d["exp"] = np.maximum(p, 1 - p)

    def agg(x):
        return pd.Series({"场数": len(x), "猜对": int(x.对.sum()), "预期猜对": x.exp.sum(),
                          "准确率": x.对.mean(), "对数损失": x.ll.mean(), "分差误差": x.err.mean()})

    out = d.groupby("GAME_DATE").apply(agg, include_groups=False)
    out.loc["合计"] = agg(d)
    return out


def review(sched: pd.DataFrame):
    log = fill_results(sched)
    if log.empty:
        print("还没有存档。用 python src/predict.py 预测一次今天的比赛，就会开始存。")
        return
    s = summary(log)
    if s.empty:
        print(f"存了 {len(log)} 场预测，还没有打完的。")
        return
    t = s.copy()
    t["场数"] = t.场数.astype(int)
    t["猜对"] = t.猜对.astype(int)
    t["预期猜对"] = t.预期猜对.map(lambda v: f"{v:.1f}")
    t["准确率"] = t.准确率.map(lambda v: f"{v:.0%}")
    t["对数损失"] = t.对数损失.map(lambda v: f"{v:.3f}")
    t["分差误差"] = t.分差误差.map(lambda v: f"{v:.1f}")
    print("真实战绩（只算开赛前存下的预测）：\n")
    print(t.to_string())
    print("\n预期猜对 = 每场看好一方的胜率加起来；实际和它差不多，说明胜率给得准"
          "\n回测水平：准确率约 68%，对数损失约 0.60，分差误差约 10.7 分")
    last = log.dropna(subset=["HOME_PTS"]).GAME_DATE.max()
    day = log[log.GAME_DATE == last]
    print(f"\n{last} 逐场：")
    for r in day.itertuples():
        fav, fp = (r.HOME, r.P_HOME) if r.P_HOME >= 0.5 else (r.AWAY, 1 - r.P_HOME)
        ok = "✅" if (r.P_HOME >= 0.5) == (r.HOME_PTS > r.AWAY_PTS) else "❌"
        sa, sh = ((r.SHOW_AWAY_PTS, r.SHOW_HOME_PTS) if pd.notna(r.SHOW_AWAY_PTS)
                  else (r.PRED_AWAY_PTS, r.PRED_HOME_PTS))
        print(f"  {r.AWAY} @ {r.HOME}  看好 {fav} {fp:.0%}  预测 {sa:.0f}:{sh:.0f}"
              f"  实际 {r.AWAY_PTS:.0f}:{r.HOME_PTS:.0f} {ok}")
