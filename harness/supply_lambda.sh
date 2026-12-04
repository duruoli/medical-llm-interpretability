#!/bin/bash
# From the Mac: bash harness/supply_lambda.sh   (lambda-gpu in ~/.ssh/config must point to the new IP)
# Copies code + data, runs a 3-patient smoke test, then the full run in the background.
set -e
H=lambda-gpu; D=/lambda/nfs/medllm/origin
ssh -o StrictHostKeyChecking=accept-new $H "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; ls -d /lambda/nfs/medllm/venv /lambda/nfs/medllm/hf/hub/*Qwen3.5-9B*; mkdir -p $D/data"
rsync -a --exclude __pycache__ harness $H:$D/
rsync -aL data/sigmoid_pool.jsonl $H:$D/data/
rsync -a results/attractor/scope_qwen35/margins.json $H:$D/
E="source /lambda/nfs/medllm/venv/bin/activate; export HF_HOME=/lambda/nfs/medllm/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false; cd $D"
ssh $H "$E; python -u -m harness.supply_test --margins margins.json --per 3 --out supply_smoke 2>&1 | tail -45"
ssh $H "$E; nohup python -u -m harness.supply_test --margins margins.json --out supply > supply.log 2>&1 < /dev/null &"
echo "full run started; log: $D/supply.log"
