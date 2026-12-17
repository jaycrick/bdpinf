#!/bin/bash
# SLURM submit script: profile one fit_knots search method per array task on a
# pickled ladder case (scripts/profile_fit_knots.py --case X.pkl).
#
# Task i runs METHODS[i] (default "brent de-profile grid-newton") to
# completion, single process, and writes _output/profile/<name>_<method>.json.
# A pickled case holds classes of the application repo, so EXTRA_PYTHONPATH
# names that repo's src directory.
#
# Usage (from the repo root, after `uv sync` once on the login node):
#   CASE=cases/example.pkl NAME=example \
#     EXTRA_PYTHONPATH=$HOME/git_repos/<application repo>/src \
#     sbatch scripts/profile_fit_knots.slurm
#
# Sizing: searches of pchip cases with k = 4 to 6 took up to 70 min and
# 2.8 GB, at 1 to 2 cores busy. De-profile runs take the longest (76 min at k = 3).
#
# Logs: logs/slurm-profile-fit-knots-%A_%a-%N.log.
#SBATCH --job-name=profile-fit-knots
#SBATCH --account=punim1793
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/slurm-profile-fit-knots-%A_%a-%N.log

set -euo pipefail
trap 'my-job-stats -a -n -s || true' EXIT
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

read -r -a METHODS <<< "${METHODS:-brent de-profile grid-newton}"
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"
: "${CASE:?set CASE to a .pkl case}"
NAME="${NAME:-case}"
mkdir -p _output/profile

PYTHONPATH="${EXTRA_PYTHONPATH:-}" uv run --no-sync python scripts/profile_fit_knots.py \
  --case "$CASE" --method "$METHOD" --no-bench \
  --out "_output/profile/${NAME}_${METHOD}.json" "$@"
