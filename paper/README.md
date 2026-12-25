# From the raw results to the article

```bash
bash paper/run_all.sh        # CPU only; about three minutes on two cores
```

`PYTHON=/path/to/python` selects the interpreter (it needs `numpy` and `torch`; the CPU build is enough),
`PLOT_PYTHON` the one that draws the figures (it needs `matplotlib`; default: the same), and `WORKDIR` the folder for the
unpacked archives. The script checks the SHA-256 of the archives, unpacks them, runs the steps below and rewrites `out/`,
`figures/*.pdf` and `../REGISTERED_RESULTS.md`. The files in `out/` are the ones used for the article.

| Step | Script | Result |
|---|---|---|
| 1 | `../analysis/recompute.py` | experiments E0 to E8, with the corrected analysis of E8 |
| 2 | `analysis/e9_convert.py`, `analysis/e9_independent.py` | first run (E9): tokens per pass, gains, intervals |
| 3 | `analysis/e13_convert.py`, `analysis/e13_independent.py` | second run (E13): the same, shares kept, exchange rate, extraction |
| 4 | `analysis/check_v2_sharper.py` | contexts in which the standard test passes the ceiling (laws of E1) |
| 5 | `analysis/v23_reanalysis.py` | secondary quantities: the observer's advantage, terciles, positions, exponents |
| 6 | `analysis/check_theorem2.py`, `analysis/frontier_example.py` | check of Theorem 2 and example of Fig. 1D (no model involved) |
| 7 | `analysis/paper_numbers.py` | `out/values.json`: every measured number of the article; it also asserts the sentences that summarize several numbers |
| 8 | `analysis/registered_results.py` | `../REGISTERED_RESULTS.md`: every registered quantity, printed in the article or not, and the deviations |
| 9 | `figures/make_fig_overview.py`, `figures/make_fig_results.py` | Figs. 1 and 2 |

`e9_independent.py` and `e13_independent.py` were written without reusing the registered analysis code
(`experiments/*/source/n1/analysis_*.py`). They give the same point values; intervals differ by resampling noise only.

| In the article | Where it comes from |
|---|---|
| Table III, Fig. 2a, Section VI-B | steps 2 and 3 (terciles and positions: step 5) |
| Table IV, Fig. 2b, Section VI-C | step 3 (exponents: step 5) |
| Table V, Fig. 2c, Section VI-D | steps 3 and 5 |
| Table VI, Section VI-E | step 3; contexts above the ceiling: step 4 |
| Section VII | step 1 (E8) |
| Fig. 1D, Section IV-B | step 6 |

`out/traceability.md` lists each printed value with its key in `out/values.json` and its script.
