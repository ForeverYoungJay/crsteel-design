#!/bin/bash
#SBATCH --job-name=9cr-pilot
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pilot-%j.out
#SBATCH --error=logs/pilot-%j.err

set -euo pipefail

module load python-waterboa/2025.06

export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs results/pilot data/provisional data/processed_pilot

python scripts/make_provisional_override.py \
  --input 9Cr_full_and_subdatasets_final/Updated_YS_dataset_with_high-throughput_CALPHAD_A3_Ms_no_cx_ARC_X_NP_full.csv \
  --output data/provisional/static_override_mode.csv \
  --metadata data/provisional/PROVISIONAL_DO_NOT_PUBLISH.json

python -m crsteel --config configs/raven_pilot.yaml freeze \
  --static-override data/provisional/static_override_mode.csv \
  --output data/processed_pilot

python -m crsteel --config configs/raven_pilot.yaml benchmark \
  --table data/processed_pilot/modeling_table.csv \
  --feature-sets composition_process,thermo,phase_delta,predicted_pags,oracle_pags \
  --models hist_gb,gpr \
  --split-mode grouped \
  --output results/pilot/grouped

python -m crsteel --config configs/raven_pilot.yaml benchmark \
  --table data/processed_pilot/modeling_table.csv \
  --feature-sets phase_delta,predicted_pags \
  --models hist_gb,gpr \
  --split-mode composition_ood \
  --output results/pilot/composition_ood
