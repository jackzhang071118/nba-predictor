"""项目里所有脚本共用的路径和赛季设置。"""
from pathlib import Path

import pandas as pd

pd.set_option("display.unicode.east_asian_width", True)  # 打印表格时中文对齐

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
PARAMS_PATH = RESULTS_DIR / "params.json"
FINAL_MODEL_PATH = RESULTS_DIR / "ml" / "final_model.pkl"   # 第五阶段的最终模型

# 赛季用开始的年份表示：2025 = 2025-26 赛季
FIRST_SEASON = 2014                    # 2014-15：只给下一季提供"先验"，不参与评估
TRAIN_SEASONS = list(range(2015, 2025))  # 2015-16 ~ 2024-25：用来拟合参数
TEST_SEASON = 2025                     # 2025-26：模型从没见过的赛季，用来打分
CURRENT_SEASON = 2026                  # 2026-27：进行中，用来预测接下来的比赛


def season_str(year: int) -> str:
    """2025 -> '2025-26'"""
    return f"{year}-{str(year + 1)[-2:]}"
