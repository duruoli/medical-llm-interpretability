#!/bin/bash
# 37 more random controls (seeds 3-39) for a randomization test of C3 vs random edits.
# Submit from the repo root on Quest:  sbatch harness/margins_dump.slurm
# ~39 scoring passes x ~3 min; wall time 3 h.
#SBATCH --account=p31777
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=margins_rand
#SBATCH --output=runs/margins_rand_%j.out
#SBATCH --error=runs/margins_rand_%j.err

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
    --seeds $(seq 3 39) --out /projects/p53430/medllm/bootstrap/margins_C3_rand3-39.json

echo "done $(date)"
