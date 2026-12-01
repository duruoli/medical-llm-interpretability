#!/bin/bash
# Attractor mechanism on the GENERAL (non-medical) yes/no pool, one model per GPU. Resumable: a step whose
# REPORT.md exists is skipped; the follow-up also skips finished cond_*.json files.
#
#   cd /home/dlf8982/AAA/medical-llm-interpretability
#   nohup bash harness/attractor_general.sh llama 0  > /projects/p53430/medllm/attractor_gen/llama.log 2>&1 &
#   nohup bash harness/attractor_general.sh qwen35 1 > /projects/p53430/medllm/attractor_gen/qwen35.log 2>&1 &
#
# Steps per model:
#   0 smoke   16 situations (follow-up: 6), all code paths (probe + follow-up incl. fixed units and doses); fails fast
#   1 probe   where is the situation difference erased (all mid-prior situations, ~200; one shared selection)
#   2 addback (a) gN / gP = this pool's own top-8 erasing components per side: top / whole / rand / fittop (held-out)
#             (b) fixed_* = EXACTLY the abdominal unit sets (results/attractor/v3), + same-size random control
#             (c) dose series a = 0, .25, .5, .75 (1 = plain) on the main N set of each kind
set -euo pipefail
KEY=$1; GPU=$2
case $KEY in
  llama)  MODEL=meta-llama/Llama-3.1-8B-Instruct; DOSE=top_gN,top_gP,fixed_top_Lwide ;;
  qwen35) MODEL=Qwen/Qwen3.5-9B;                  DOSE=top_gN,fixed_top_Nwide ;;
  *) echo "key: llama | qwen35"; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES=$GPU
D=/projects/p53430/medllm/attractor_gen/$KEY
mkdir -p "$D"; chmod 700 /projects/p53430/medllm/attractor_gen
echo "start $(date) $(hostname) gpu $GPU"; nvidia-smi -L

FU_ARGS=(--domain general --k-comp 8 --fixed-units "harness/attractor_abd_units.json:$KEY"
         --doses 0,0.25,0.5,0.75 --dose-conds "$DOSE")

# 0 smoke
if [ ! -f "$D/smoke/fu/REPORT.md" ]; then
  # probe needs >= 15 situations per cell to report a cell; the follow-up then uses 6 of them
  python -u -m harness.attractor_probe --model $MODEL --domain general --max-per-test 16 --out "$D/smoke/probe"
  python -u -m harness.attractor_followup --model $MODEL --out "$D/smoke/fu" --limit 6 \
      --selection "$D/smoke/probe/selection.json" --groups-from-probe "$D/smoke/probe/report.json" "${FU_ARGS[@]}"
  echo "smoke ok $(date)"
fi
# 1 probe
if [ ! -f "$D/probe/REPORT.md" ]; then
  python -u -m harness.attractor_probe --model $MODEL --domain general --max-per-test 0 --out "$D/probe"
  echo "probe done $(date)"
fi
# 2 add-back
python -u -m harness.attractor_followup --model $MODEL --out "$D/fu" \
    --selection "$D/probe/selection.json" --groups-from-probe "$D/probe/report.json" "${FU_ARGS[@]}"
echo "all done $(date)"
