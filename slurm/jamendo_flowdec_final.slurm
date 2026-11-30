#!/bin/bash
#SBATCH --job-name=jamendo-flowdec-final
#SBATCH --account=torch_pr_529_general
#SBATCH --partition=h200_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=26:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/mg8253/flow-bitrate/logs/%x-%A_%a.out
#SBATCH --error=/scratch/mg8253/flow-bitrate/logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
case "${SLURM_ARRAY_TASK_ID}" in
  0) formulation=cartesian ;;
  1) formulation=cylindrical-disk ;;
  31) formulation=a31 ;;
  39) formulation=a39 ;;
  *) echo "Select Slurm array task 0, 1, 31 or 39." >&2; exit 2 ;;
esac

campaign=jamendo-flowdec-h200-v1
locks=/scratch/mg8253/flow-bitrate/runs/.ablation-locks
mkdir -p "$locks"
exec 9>"$locks/$campaign-$formulation.lock"
if ! flock -n 9; then
  echo "$formulation is already running in $campaign." >&2
  exit 1
fi
bash slurm/postfilter_train.slurm --config configs/jamendo.json \
  --flowdec-final "$formulation" --campaign "$campaign" --allocation-hours 26 "$@"
