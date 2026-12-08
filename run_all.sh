#!/usr/bin/env bash
# Run the five notebooks in order. Each notebook is executed from top to
# bottom and saved with its outputs. The tables, figures and result files
# under tables/, figures/ and results/ are written again. The run time of
# each notebook is printed and saved in results/run_times.txt.
set -euo pipefail
cd "$(dirname "$0")"

: > results/run_times.txt
for notebook in notebooks/0[1-5]_*.ipynb; do
    start=$SECONDS
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$notebook"
    echo "$notebook: $((SECONDS - start)) s" | tee -a results/run_times.txt
done
