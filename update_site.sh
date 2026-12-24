#!/bin/bash
# 更新网站：拉最新的比赛和伤病报告 → 重新预测未来 7 天 → 推到 GitHub（1–2 分钟后网站自动更新）
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python src/predict.py --refresh
.venv/bin/python src/export_site.py
git add docs/data.json data/predictions/log.csv
if git diff --cached --quiet; then
  echo "没有新内容"
else
  git commit -q -m "更新预测 $(TZ=America/New_York date +%F)"
  git push
fi
