#!/usr/bin/env bash
# Qwen4-35B-A3B FP8 on one DGX Spark at a 1,048,576-token window, one request at a time.
#
# The upstream start.sh refuses CONTEXT > 262144 because the recipe has not validated a longer
# window. Qwen4-35B-A3B's own config declares 1,048,576 positions, and patch 0015 builds the
# engine with that geometry, so no YaRN or rope scaling is involved. We take the exact docker
# command start.sh would run (DRY_RUN=1), change only the window and the stream count, and run it.
#
# Measured with this script: a 1,043,900-token prompt, both needles (3% and 96% depth) found,
# cold TTFT 545 s, cached TTFT 0.8 s. See results/needle-1m.json.
#
# Run scripts/serve-262k.sh once first so the image and checkpoint exist.
set -euo pipefail
RECIPE_DIR="${RECIPE_DIR:-$HOME/qwen4/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold}"
NAME="${NAME:-qwen4-35b-a3b-tf-1m}"
CONTEXT_1M=1048576

cd "$RECIPE_DIR"
cmd=$(DRY_RUN=1 ./start.sh 2>&1 | sed -n '/^\[dry-run\]/{n;p;}' | sed 's/^ *//')
[ -n "$cmd" ] || { echo "could not read the docker command from DRY_RUN=1 ./start.sh" >&2; exit 1; }

cmd=$(printf '%s' "$cmd" | sed -E \
  -e "s/--name qwen4-35b-a3b-tf /--name $NAME /" \
  -e "s/--context [0-9]+/--context $CONTEXT_1M/" \
  -e "s/--parallel [0-9]+/--parallel 1/")

# One server owns port 8888: stop (never remove) whatever lane is running.
for c in $(docker ps --format '{{.Names}}' | grep -E '^qwen4-35b-a3b-tf' || true); do docker stop "$c" >/dev/null; done
docker rm "$NAME" >/dev/null 2>&1 || true   # only this script's own previous 1M container

echo "+ $cmd"
eval "$cmd"
echo "waiting for the API..."
for _ in $(seq 1 120); do
  curl -sf localhost:8888/v1/models >/dev/null && { echo "up: $NAME, context $CONTEXT_1M, parallel 1"; exit 0; }
  sleep 5
done
echo "server did not answer within 10 minutes; docker logs $NAME" >&2; exit 1
