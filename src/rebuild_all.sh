#!/usr/bin/env bash
# 基模型补齐后的整链重建：集成 -> 审计 -> 报告 -> README/候选/提交核对
set -u
cd "$(dirname "$0")/.." || exit 1
PY="C:/Users/15319/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
export S1_JOBS=6

run() {
  echo "=== $* $(date +%H:%M:%S) ==="
  "$PY" -u "$@" 2>&1 | tail -25
  echo "--- rc=$? $(date +%H:%M:%S) ---"
}

run src/stage1_ensemble.py
run src/stage1_audit.py
run src/build_report_stage1.py
run src/build_readme.py
run src/build_candidates.py
run src/build_submission_check.py
echo "CHAIN_DONE $(date +%H:%M:%S)"
