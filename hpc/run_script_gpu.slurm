#!/bin/bash
#SBATCH --job-name=wpp_gpu
#SBATCH --account=<your-account>
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/project/wtd_profile_pinn/logs/gpu_%j.out
#SBATCH --error=/path/to/project/wtd_profile_pinn/logs/gpu_%j.out

# Usage: sbatch hpc/run_script_gpu.slurm scripts/<name>.py [args...]   (any script on one GPU)
PY=/path/to/project/PINN_inverse/conda_envs/pinn_torch/bin/python   # env python by absolute path ('module' is not available in batch shells here)
cd /path/to/project/wtd_profile_pinn
echo "job $SLURM_JOB_ID on $(hostname) at $(date); args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -u "$@"
echo "exit=$? at $(date)"
