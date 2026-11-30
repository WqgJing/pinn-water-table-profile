#!/bin/bash
#SBATCH --job-name=wpp_cpu
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/project/wtd_profile_pinn/logs/cpu_%j.out
#SBATCH --error=/path/to/project/wtd_profile_pinn/logs/cpu_%j.out

# Usage: sbatch hpc/run_script_cpu.slurm scripts/<name>.py [args...]
PY=/path/to/project/PINN_inverse/conda_envs/pinn_torch/bin/python
T=${WPP_THREADS:-1}   # threads per process (sbatch --export=ALL,WPP_THREADS=<n> for one multi-threaded training)
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
cd /path/to/project/wtd_profile_pinn
echo "job $SLURM_JOB_ID on $(hostname) at $(date); args: $*"
$PY -u "$@"
echo "exit=$? at $(date)"
