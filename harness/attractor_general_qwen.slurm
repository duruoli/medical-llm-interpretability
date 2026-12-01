#!/bin/bash
# Continue the Qwen general-pool attractor run (harness/attractor_general.sh is resumable).
# Hand-over: if the first run is still going on OLD_NODE (an interactive session), stop it first, so the two
# never write the same files.  Finished steps / conditions are skipped on resume.
#   sbatch --export=ALL,OLD_NODE=qgpu0404 harness/attractor_general_qwen.slurm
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
if [ -n "${OLD_NODE:-}" ] && [ "$OLD_NODE" != "$(hostname -s)" ]; then
  ssh -o BatchMode=yes -o ConnectTimeout=20 "$OLD_NODE" \
    "pkill -f 'attractor_general.sh qwen35'; pkill -f 'harness.attractor_.*Qwen/Qwen3.5-9B'; sleep 5; pgrep -fa 'Qwen/Qwen3.5-9B' || echo stopped" \
    >> /projects/p53430/medllm/attractor_gen/qwen35.log 2>&1 || true
  echo "hand-over from $OLD_NODE $(date)" >> /projects/p53430/medllm/attractor_gen/qwen35.log
fi
bash harness/attractor_general.sh qwen35 0 >> /projects/p53430/medllm/attractor_gen/qwen35.log 2>&1
