#!/bin/bash
# 手动更新网站（平时不用跑，GitHub 会自动更新）：用 NBA 官方数据整个重拉一遍，打法数据也会更新
set -euo pipefail
cd "$(dirname "$0")"
git pull -q --rebase --autostash
.venv/bin/python src/predict.py --refresh
.venv/bin/python src/export_site.py
git add docs/data.json data
if git diff --cached --quiet; then
  echo "没有新内容"
else
  git commit -q -m "更新预测 $(TZ=America/New_York date +%F)"
  git push
fi
