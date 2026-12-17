#!/bin/bash
#SBATCH --job-name=9cr-original
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:59:00
#SBATCH --output=logs/original-%j.out
#SBATCH --error=logs/original-%j.err

set -euo pipefail

module load python-waterboa/2025.06

export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p logs results/original_protocol data/provisional data/processed_pilot

python scripts/make_provisional_override.py \
  --input 9Cr_full_and_subdatasets_final/Updated_YS_dataset_with_high-throughput_CALPHAD_A3_Ms_no_cx_ARC_X_NP_full.csv \
  --output data/provisional/static_override_mode.csv \
  --metadata data/provisional/PROVISIONAL_DO_NOT_PUBLISH.json

python -m crsteel --config configs/viper_original_protocol.yaml freeze \
  --static-override data/provisional/static_override_mode.csv \
  --output data/processed_pilot

python -m crsteel --config configs/viper_original_protocol.yaml benchmark \
  --table data/processed_pilot/modeling_table.csv \
  --feature-sets composition_process,thermo,phase_delta,predicted_pags,oracle_pags \
  --models random_forest,hist_gb,gpr \
  --split-mode original_5fold \
  --output results/original_protocol
