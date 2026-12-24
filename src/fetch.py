"""从 NBA 官方数据接口拉取每个赛季的常规赛球队比赛记录（每场比赛每支球队一行）。

用法：
    python src/fetch.py                 # 拉全部赛季（已下载的会跳过，进行中的赛季总是重新拉）
    python src/fetch.py --start 2026    # 只拉 2026-27
    python src/fetch.py --force         # 全部重新拉
"""
import argparse
import time

from nba_api.stats.endpoints import leaguegamelog

from config import CURRENT_SEASON, FIRST_SEASON, RAW_DIR, season_str


def with_retry(label: str, fn, retries: int = 3):
    """接口偶尔超时或限流，失败了等一会儿再试。"""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            wait = 5 * attempt
            print(f"  {label} 第 {attempt} 次失败：{e}；{wait} 秒后重试")
            time.sleep(wait)
    raise RuntimeError(f"{label} 拉取失败")


def fetch_season(year: int):
    return with_retry(season_str(year), lambda: leaguegamelog.LeagueGameLog(
        season=season_str(year),
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",  # T = 球队数据
        timeout=60,
    ).get_data_frames()[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=FIRST_SEASON)
    p.add_argument("--end", type=int, default=CURRENT_SEASON)
    p.add_argument("--force", action="store_true", help="已下载的赛季也重新拉")
    args = p.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(args.start, args.end + 1):
        path = RAW_DIR / f"gamelog_{season_str(year)}.csv"
        if path.exists() and not args.force and year != CURRENT_SEASON:
            print(f"{season_str(year)} 已存在，跳过")
            continue
        df = fetch_season(year)
        df.to_csv(path, index=False)
        print(f"{season_str(year)}: {len(df)} 行（{len(df) // 2} 场）")
        time.sleep(1.0)  # 别请求太快


if __name__ == "__main__":
    main()
