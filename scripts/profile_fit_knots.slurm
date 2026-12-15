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
# Sizing: a one-sweep brent run of a cubic_natural k = 3 case
# took 13-18 min on a laptop at about 3.3 cores busy; a full search is
# expected to take hours, so 24 h is the cap.
#
# Logs: logs/slurm-profile-fit-knots-%A_%a-%N.log.
#SBATCH --job-name=profile-fit-knots
#SBATCH --account=punim1793
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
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
