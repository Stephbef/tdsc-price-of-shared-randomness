#!/usr/bin/env bash
# From the raw archives to every number and the three figures of the article. CPU only, about ten minutes on two cores.
# Needs: bash, tar, sha256sum, and a python3 with numpy, scipy, torch (CPU build is enough) and matplotlib; rsvg-convert (optional) for the PDF of Fig. 1.
# usage: bash paper/run_all.sh          (PYTHON=..., PLOT_PYTHON=... and WORKDIR=... are optional; PLOT_PYTHON needs numpy, scipy and matplotlib)
set -euo pipefail
cd "$(dirname "$0")"; PY=${PYTHON:-python3}; PP=${PLOT_PYTHON:-$PY}; R=../results; W=${WORKDIR:-$(mktemp -d)}; mkdir -p "$W/e9" "$W/e13" "$W/npz9" "$W/npz13" out
echo "work folder: $W"; (cd $R && sha256sum -c SHA256SUMS.txt)
tar -xzf $R/results_tdsc_n1e9_e9.tar.gz -C "$W/e9"; tar -xzf $R/results_tdsc_n1e13_run2.tar.gz -C "$W/e13"
$PY ../analysis/recompute.py                                                                                        # E0 to E8 -> ../analysis/out/numbers.json
$PY analysis/e9_convert.py "$W/e9" "$W/npz9"; $PY analysis/e9_independent.py "$W/npz9" "$W/e9" - out/e9_independent.json > out/e9_independent_output.txt
S="$W/e13/results/e13/summary_e13.json"; D=../experiments/05_E13_second_run_v5.1/source/data/n1_data.json; $PY analysis/e13_convert.py "$W/e13" "$W/npz13"
$PY analysis/e13_independent.py "$W/npz13" "$W/e13" "$S" out/e13_independent.json > out/e13_independent_output.txt
$PY analysis/check_v2_sharper.py $R/results_tdsc_n1_confirm.tar.gz > out/check_v2_sharper_output.txt
$PY analysis/v23_reanalysis.py "$W/npz13" "$W/e13" out/e13_independent.json $D out/v23_reanalysis.json > out/v23_reanalysis_output.txt
$PY analysis/v24_extra.py "$W/npz13" "$W/e13" out/e13_independent.json out/v23_reanalysis.json $D out/v24_extra.json > out/v24_extra_output.txt
$PY analysis/check_theorem2.py 3000 > out/check_theorem2_output.txt
for c in check_proposition1 check_theorem3_responses check_acceptance_limit; do $PY analysis/$c.py > out/${c}_output.txt; done
$PP analysis/price_example.py out/price_example.json > out/price_example_output.txt                                  # about six minutes
$PP analysis/check_statements.py out/price_example.json out/check_statements.json > out/check_statements_output.txt
$PY analysis/v25_extra.py "$W/npz9" "$W/npz13" out/v25_extra.json > out/v25_extra_output.txt
$PY analysis/paper_numbers.py out/e13_independent.json "$S" out/e9_independent.json out/check_v2_sharper_output.txt ../analysis/out/numbers.json out/v23_reanalysis.json out/price_example.json out/v24_extra.json out/v25_extra.json out/check_statements.json out
$PY analysis/registered_results.py out/e9_independent.json "$S" ../analysis/out/numbers.json ../REGISTERED_RESULTS.md
$PP figures/make_fig_architecture.py figures/fig_architecture.svg; if command -v rsvg-convert > /dev/null; then rsvg-convert -f pdf -o figures/fig_architecture.pdf figures/fig_architecture.svg; fi
$PP figures/make_fig_price.py out/price_example.json figures/fig_price.pdf; $PP figures/make_fig_results.py out/e13_independent.json out/v24_extra.json figures/fig_results.pdf
echo "done: paper/out/values.json holds every printed number, REGISTERED_RESULTS.md every registered one"
