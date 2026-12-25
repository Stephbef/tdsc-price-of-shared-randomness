#!/usr/bin/env bash
# From the raw archives to every number and both figures of the article. CPU only, about three minutes on two cores.
# Needs: bash, tar, sha256sum, and a python3 with numpy, torch (CPU build is enough) and matplotlib.
# usage: bash paper/run_all.sh          (PYTHON=..., PLOT_PYTHON=... and WORKDIR=... are optional)
set -euo pipefail
cd "$(dirname "$0")"; PY=${PYTHON:-python3}; PP=${PLOT_PYTHON:-$PY}; R=../results; W=${WORKDIR:-$(mktemp -d)}; mkdir -p "$W/e9" "$W/e13" "$W/npz9" "$W/npz13" out
echo "work folder: $W"; (cd $R && sha256sum -c SHA256SUMS.txt)
tar -xzf $R/results_tdsc_n1e9_e9.tar.gz -C "$W/e9"; tar -xzf $R/results_tdsc_n1e13_run2.tar.gz -C "$W/e13"
$PY ../analysis/recompute.py                                                                                        # E0 to E8 -> ../analysis/out/numbers.json
$PY analysis/e9_convert.py "$W/e9" "$W/npz9"; $PY analysis/e9_independent.py "$W/npz9" "$W/e9" - out/e9_independent.json > out/e9_independent_output.txt
S="$W/e13/results/e13/summary_e13.json"; $PY analysis/e13_convert.py "$W/e13" "$W/npz13"
$PY analysis/e13_independent.py "$W/npz13" "$W/e13" "$S" out/e13_independent.json > out/e13_independent_output.txt
$PY analysis/check_v2_sharper.py $R/results_tdsc_n1_confirm.tar.gz > out/check_v2_sharper_output.txt
$PY analysis/v23_reanalysis.py "$W/npz13" "$W/e13" out/e13_independent.json ../experiments/05_E13_second_run_v5.1/source/data/n1_data.json out/v23_reanalysis.json > out/v23_reanalysis_output.txt
$PY analysis/check_theorem2.py 3000 > out/check_theorem2_output.txt; $PY analysis/frontier_example.py out/frontier_example.json > out/frontier_example_output.txt
$PY analysis/paper_numbers.py out/e13_independent.json "$S" out/e9_independent.json out/check_v2_sharper_output.txt ../analysis/out/numbers.json out/v23_reanalysis.json out/frontier_example.json out
$PY analysis/registered_results.py out/e9_independent.json "$S" ../analysis/out/numbers.json ../REGISTERED_RESULTS.md
$PP figures/make_fig_overview.py out/values.json out/frontier_example.json figures/fig_overview.pdf; $PP figures/make_fig_results.py out/e13_independent.json out/v23_reanalysis.json figures/fig_results.pdf
echo "done: paper/out/values.json holds every printed number, REGISTERED_RESULTS.md every registered one"
