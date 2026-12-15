#!/bin/bash
#SBATCH --job-name=breed-train
#SBATCH --partition=NvidiaAll
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=runs/logs/slurm-%j.out
# Ensure the logs directory exists in runs/logs before Slurm needs it
# (Note: Create 'mkdir -p runs/logs' once in repo root before running sbatch)


# Redirect all temp and PyTorch inductor/dynamo caches to your own workspace
mkdir -p "$SLURM_SUBMIT_DIR/.tmp/torch_inductor"
export TMPDIR="$SLURM_SUBMIT_DIR/.tmp"
export TEMP="$SLURM_SUBMIT_DIR/.tmp"
export TMP="$SLURM_SUBMIT_DIR/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$SLURM_SUBMIT_DIR/.tmp/torch_inductor"
export TORCH_HOME="$SLURM_SUBMIT_DIR/.tmp/torch"
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/.tmp/matplotlib"


# Ensure we are in the directory where sbatch was called (your project root)
cd "$SLURM_SUBMIT_DIR" || exit 1

# Activate the virtual environment inside the repo
source .venv/bin/activate

# Run training
# "$@" forwards all flags (--model, --lr, --epochs, etc.) in any order
python -m scripts.train "$@"