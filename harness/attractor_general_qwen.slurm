#!/bin/bash
# Continue the Qwen general-pool attractor run (harness/attractor_general.sh is resumable).
# Submitted with --dependency=afterany:<VS Code job on the node where it started>, so the two never overlap.
#SBATCH --account=p31777
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=attr_gen_qwen
#SBATCH --output=/projects/p53430/medllm/attractor_gen/slurm_qwen_%j.out
PROJ=/projects/p31777
module purge all
source "$HOME/miniconda/bin/activate"
conda activate "$PROJ/envs/interp"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export HF_HOME="$PROJ/.cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /home/dlf8982/AAA/medical-llm-interpretability
bash harness/attractor_general.sh qwen35 0 >> /projects/p53430/medllm/attractor_gen/qwen35.log 2>&1
