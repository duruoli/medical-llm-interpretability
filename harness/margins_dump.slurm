#!/bin/bash
# Per-patient margins for bootstrap CIs (original, C3 edit, 3 random controls) on the repair TEST split.
# Submit from the repo root on Quest:  sbatch harness/margins_dump.slurm
# ~5 scoring passes x ~3 min + model load; wall time 1 h.
#SBATCH --account=p31777
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=margins_dump
#SBATCH --output=runs/margins_dump_%j.out
#SBATCH --error=runs/margins_dump_%j.err

PROJ=/projects/p31777
module purge all
source "$HOME/miniconda/bin/activate"
conda activate "$PROJ/envs/interp"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
cd "$SLURM_SUBMIT_DIR"
mkdir -p runs
export HF_HOME="$PROJ/.cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "start $(date) $(hostname) $SLURM_JOB_ID"; nvidia-smi -L

python -u -m harness.margins_dump --suite repair \
    --edit /projects/p53430/medllm/harness_r6/work/C3_L28k8_A1x075.pt \
    --seeds 0 1 2 --out /projects/p53430/medllm/bootstrap/margins_C3.json

echo "done $(date)"
