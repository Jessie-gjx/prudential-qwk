#!/usr/bin/env bash
# 补齐三个被 wall-clock 截断的基模型：随机森林分类 / 随机森林回归 / LightGBM分类
# 用法：bash src/run_missing_s1.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="C:/Users/15319/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
export S1_JOBS=6
export S1_SEARCH_JOBS=2

for m in 随机森林分类 随机森林回归 LightGBM分类; do
  echo "=== $m $(date +%H:%M:%S) ==="
  "$PY" -u src/stage1_models.py --only "$m" 2>&1 | tail -12
  echo "--- $m done rc=$? $(date +%H:%M:%S) ---"
done
echo "ALL_DONE $(date +%H:%M:%S)"
