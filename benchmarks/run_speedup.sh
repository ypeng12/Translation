#!/usr/bin/env bash
# Run the decoding-speedup benchmark and draw the figures.
#
#   bash benchmarks/run_speedup.sh gpu        # CUDA GPU: fp16, large-v2, speculative, Medusa
#   bash benchmarks/run_speedup.sh cpu        # CPU: tiny/base/small, speculative, int8
#   bash benchmarks/run_speedup.sh gpu quick  # 5 utterances, 1 repeat: check the setup first
#
# Results go to benchmarks/results/speedup/, figures to benchmarks/figures/.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:-gpu}
QUICK=${2:-}
PY=${PYTHON:-python}
MANIFEST=tmp/fleurs-large/manifest.jsonl
OUT=benchmarks/results/speedup
EXTRA=(--repeats 3)
[ "$QUICK" = quick ] && EXTRA=(--repeats 1 --limit 5) && OUT=benchmarks/results/speedup-quick

if [ ! -f "$MANIFEST" ]; then
  echo "Downloading the 40-utterance FLEURS test set (about 300 MB)..."
  (cd benchmarks && $PY prepare_fleurs_large.py ../tmp/fleurs-large --count 40)
fi

run() {  # config, then extra flags
  local config=$1; shift
  local setting=$1; shift
  echo "=== $(date +%H:%M:%S) $config ($setting)"
  $PY benchmarks/asr_speedup.py "$MANIFEST" "$OUT/$config-$setting.json" --config "$config" "${EXTRA[@]}" "$@" \
    || echo "!!! $config failed, continuing"
}

if [ "$MODE" = gpu ]; then
  $PY -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU found'; print('GPU:', torch.cuda.get_device_name(0))"
  $PY -c "import whisper_medusa" 2>/dev/null || {
    echo "Installing whisper-medusa (no dependency changes)..."
    $PY -m pip install -q --no-deps git+https://github.com/aiola-lab/whisper-medusa.git
  }
  for config in base base+spec small small+spec large-v2 large-v2+spec medusa-linear medusa-block; do
    run "$config" cuda-fp16 --device cuda --fp16
  done
else
  for config in tiny base base+spec base-int8 small small+spec small-int8 small-int8+spec; do
    run "$config" cpu-6t --threads 6
  done
  for config in base base-int8 small small+spec small-int8; do  # ~ Hugging Face free tier (2 vCPU)
    run "$config" cpu-2t --threads 2 --no-translate
  done
fi

$PY benchmarks/plot_speedup.py "$OUT"
echo "=== done: results in $OUT, figures in benchmarks/figures/"
