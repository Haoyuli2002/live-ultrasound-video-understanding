#!/bin/bash
# Create a frozen run directory + sbatch for one offline VLM on the GA4 holdout.
# Usage: offline_baseline/make_run.sh <tag> <model_snapshot> <time HH:MM:SS> <mem> "<batch sizes>" ['<processor kwargs JSON>']
# The script also runs as plain bash inside a held interactive GPU allocation (#SBATCH lines are comments there):
#   srun --jobid=<alloc> --overlap bash <run>/run.sbatch > <run>/logs/run-<date>.log 2>&1
# Protocol matches the final Qwen3.5-2B run: 64 frames (4 recent), max_new_tokens 256,
# replay capped at answer_time + 30 s (no answer by then = failure), decoded-frame cache shared with the 2B run.
set -euo pipefail
TAG=$1; MODEL=$2; TIME=$3; MEM=$4; BATCHES=$5; PK=${6:-"{}"}
REPO=$(cd "$(dirname "$0")/.." && pwd)
X=/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/experiments
GA4=$X/event_retrieval/full_28plus2_bs8_ga4_2ep_20261127T214433Z
CACHE=$X/offline_baseline/qwen35_2b_f64r4_holdout16_xvideo_20261128T152158Z/frame_cache
RUN=$X/offline_baseline/${TAG}_f64r4_t256_cap30_holdout16_$(date -u +%Y%m%dT%H%M%SZ)
test -d "$MODEL" && test -d "$CACHE" && test "$(ls "$CACHE"/*.npz | wc -l)" = 16
mkdir -p "$RUN/code/offline_baseline" "$RUN/logs" "$RUN/tmp"
cp "$REPO"/offline_baseline/{__init__,run,probe_batch,test_run}.py "$RUN/code/offline_baseline/"
(cd "$RUN/code" && sha256sum offline_baseline/*.py) > "$RUN/code.sha256"
cat > "$RUN/run.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=offvlm-$TAG
#SBATCH --partition=mcml-hgx-a100-80x4,mcml-hgx-h100-94x4
#SBATCH --qos=mcml
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=$MEM
#SBATCH --time=$TIME
#SBATCH --output=$RUN/logs/slurm-%j.log
set -euo pipefail
cd $RUN/code
export PYTHONPATH="$RUN/code:$GA4/deps"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=$RUN/tmp OMP_NUM_THREADS=4
PY=/dss/dsshome1/04/ge75vid2/miniconda3/envs/ultrasound/bin/python
nvidia-smi -L
(cd $RUN/code && sha256sum --quiet -c $RUN/code.sha256)
# 1. Batch-size probe on this GPU (worst case: 64 frames, 256 forced new tokens); results saved after every size.
if [ ! -f $RUN/batch_probe.json ]; then
  \$PY -B -u -m offline_baseline.probe_batch --model $MODEL --video $X/../videos/train_full295/az6h_u_8nhA.mp4 --frame-cache $CACHE/az6h_u_8nhA.npz \\
    --batch-sizes $BATCHES --max-new-tokens 256 --repeats 1 --processor-kwargs '$PK' --output $RUN/batch_probe.json || echo "probe ended early (kept partial results)"
fi
# 2. Largest batch within 85% of GPU memory whose throughput is >=5% above the next smaller one (fallback 4).
BS=\$(\$PY - $RUN/batch_probe.json <<'PYEOF'
import json, sys
try:
    r = [x for x in json.load(open(sys.argv[1]))['results'] if x['ok'] and x['peak_gib'] <= 0.85 * x['total_gib']]
except Exception:
    r = []
best = r[0] if r else {'batch_size': 4}
for x in r[1:]:
    if x['prompts_per_second'] >= 1.05 * best['prompts_per_second']:
        best = x
print(best['batch_size'])
PYEOF
)
echo "selected batch size: \$BS" | tee $RUN/selected_batch_size.txt
RESUME=""; [ -f $RUN/output/config.json ] && RESUME=--resume
\$PY -B -u -m offline_baseline.run --model $MODEL --model-label ${TAG}-offline-f64r4 \\
  --holdout $GA4/data/holdout --overlap-audit $GA4/judge_v2_prepare/overlap_audit.json \\
  --output $RUN/output --frame-cache $CACHE --frames 64 --recent 4 --max-new-tokens 256 \\
  --max-late-seconds 30 --processor-kwargs '$PK' --batch-size \$BS \$RESUME
EOF
echo "$RUN"
