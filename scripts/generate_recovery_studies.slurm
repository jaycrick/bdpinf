#!/bin/bash
# SLURM submit script: precompute the recovery-study (simulate-then-fit)
# datasets consumed by the heaviest qmd_scripts/validation notebooks, so
# rendering itself only has to load and plot.
#
# This mirrors the application repo's (nt-manuscripts)
# generate_bootstrap_kde_samples.slurm's role for bootstrap_samples/: an
# offline artifact generator chained ahead of the render job by
# render_all.sh, rather than something the render job computes inline. Each
# study parallelizes internally via joblib.Parallel(n_jobs=-1), same as
# render_cpu_parallel.slurm's notebooks, so this requests a similar
# many-core allocation.
#
# Usage (from the repo root, after `uv sync` once on the login node):
#   scripts/hpc_sbatch scripts/generate_recovery_studies.slurm
#
# The account comes from hpc.env (see hpc.env.example); adjust --partition
# if your allocation differs.
#
# Resource sizing (see job 26813050): 32 cpus / 64G / 30h completed in
# 6:11:42 at 53.82% CPU efficiency (~17 cores average) and 56.16% memory
# efficiency (35.94 GB peak). Right-sized to 24 cpus / 48G / 10h, leaving
# ~40% headroom over both observed peaks rather than requesting 32 cores
# the job never sustained.
#
# Logs land in repo-root logs/ (gitignored, kept out of the _output/ render
# tree so they aren't clobbered by re-rendering or _output/-only rsyncs; see
# README.md). The relative path requires submitting from the repo root ---
# both scripts/render_all.sh and a direct `scripts/hpc_sbatch` from the repo root satisfy
# this. %N disambiguates jobs submitted from different HPC clusters, since
# %j alone is only unique within one SLURM controller.
#SBATCH --job-name=generate-recovery-studies
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=2G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm-generate-recovery-studies-%j-%N.log

set -euo pipefail
trap 'my-job-stats -a -n -s || true' EXIT
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

uv run --no-sync python scripts/generate_recovery_studies.py
