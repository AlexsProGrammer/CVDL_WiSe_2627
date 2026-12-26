#!/bin/bash
#SBATCH --job-name=breed-train
#SBATCH --partition=NvidiaAll
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --output=runs/logs/slurm-%j.out

# Ensure we are in the directory where sbatch was called (your project root)
cd "$SLURM_SUBMIT_DIR" || exit 1

# Use a unique local /tmp folder per job (fast local SSD, avoids NFS .nfs lock errors)
JOB_TMP="/tmp/${USER}_slurm_${SLURM_JOB_ID}"
mkdir -p "$JOB_TMP/torch_inductor" "$JOB_TMP/matplotlib"

export TMPDIR="$JOB_TMP"
export TEMP="$JOB_TMP"
export TMP="$JOB_TMP"
export TORCHINDUCTOR_CACHE_DIR="$JOB_TMP/torch_inductor"
export MPLCONFIGDIR="$JOB_TMP/matplotlib"

# Keep pretrained weights cached in your persistent workspace so they aren't re-downloaded every job
export TORCH_HOME="$SLURM_SUBMIT_DIR/.tmp/torch"
export HF_HOME="$SLURM_SUBMIT_DIR/.tmp/huggingface"
mkdir -p "$TORCH_HOME" "$HF_HOME"

# Clean up your local /tmp folder automatically when the Slurm job exits
trap 'rm -rf "$JOB_TMP"' EXIT

# Activate the virtual environment inside the repo
source .venv/bin/activate || exit 1

# -u disables output buffering so tail -f updates immediately
python -u -m scripts.train "$@"
