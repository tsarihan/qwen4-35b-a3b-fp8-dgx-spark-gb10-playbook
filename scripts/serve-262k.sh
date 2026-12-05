#!/usr/bin/env bash
# Qwen4-35B-A3B FP8 on one DGX Spark: the default lane used for every number in this repo
# except the 1M needle. 262,144-token window, 5 requests at once, fp8 KV, vision on, MTP drafts.
#
# This is the upstream recipe, unmodified, at the commit we measured. First run builds the
# image (~25 GB) and downloads the checkpoint (~57 GiB).
set -euo pipefail
RECIPE_DIR="${RECIPE_DIR:-$HOME/qwen4/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold}"
RECIPE_REPO="https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold.git"
RECIPE_COMMIT="76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e"   # patch 0017 (dense MXFP8), 2026-12-04

if [ ! -d "$RECIPE_DIR/.git" ]; then
  git clone "$RECIPE_REPO" "$RECIPE_DIR"
fi
git -C "$RECIPE_DIR" fetch -q origin
git -C "$RECIPE_DIR" checkout -q "$RECIPE_COMMIT"

cd "$RECIPE_DIR"
# Defaults are the measured config: CONTEXT=262144 PARALLEL=5 KV_DTYPE=fp8 VISION=1 DRAFTS on.
exec ./start.sh restart "$@"
