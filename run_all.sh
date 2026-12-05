#!/usr/bin/env bash
# Runs every experiment and builds the figures (about 30 min on 4 cores).
set -e
export PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -W ignore -m experiments.exp_robustness --geoms 10 --samples 2000
python3 -W ignore -m experiments.exp_sqrt_law --geoms 10
python3 -W ignore -m experiments.exp_closed_loop --runs 8 --T 10
python3 -W ignore -m experiments.exp_tracking --runs 40 --T 30 --clutter 0 1 3 5 --psense 0.05
python3 -W ignore -m experiments.exp_tracking --runs 40 --T 30 --clutter 0 1 3 5 --psense 0.2
python3 make_figures.py
