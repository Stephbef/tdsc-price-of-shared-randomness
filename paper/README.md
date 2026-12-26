# From the raw results to the article

```bash
bash paper/run_all.sh        # CPU only; about ten minutes on two cores
```

`PYTHON=/path/to/python` selects the interpreter (it needs `numpy` and `torch`; the CPU build is enough),
`PLOT_PYTHON` the one that computes the example of Fig. 2 and draws the figures (it needs `numpy`, `scipy` and `matplotlib`; default: the same), and `WORKDIR` the folder for the
unpacked archives. The script checks the SHA-256 of the archives, unpacks them, runs the steps below and rewrites `out/`,
`figures/*.pdf` and `../REGISTERED_RESULTS.md`. The files in `out/` are the ones used for the article.

| Step | Script | Result |
|---|---|---|
| 1 | `../analysis/recompute.py` | experiments E0 to E8, with the corrected analysis of E8 |
| 2 | `analysis/e9_convert.py`, `analysis/e9_independent.py` | first run (E9): tokens per pass, gains, intervals |
| 3 | `analysis/e13_convert.py`, `analysis/e13_independent.py` | second run (E13): the same, shares kept, exchange rate, extraction |
| 4 | `analysis/check_v2_sharper.py` | contexts in which the standard test passes the ceiling (laws of E1) |
| 5 | `analysis/v23_reanalysis.py`, `analysis/v24_extra.py`, `analysis/v25_extra.py` | secondary quantities: larger trees with nothing shared against shared noise, target passes saved, ratio of squared errors, savings at three accuracies, terciles, positions, prompts that refer to a missing passage, exponents, budget of whole responses |
| 6 | `analysis/check_*.py`, `analysis/price_example.py` | checks of Theorems 2 and 3, of Proposition 1 and of the limit 2 ln 2; example of Fig. 2 with the copula rule; `analysis/check_statements.py`: statements about that example and small counterexamples (no model involved) |
| 7 | `analysis/paper_numbers.py` | `out/values.json`: every measured number of the article; it also asserts the sentences that summarize several numbers |
| 8 | `analysis/registered_results.py` | `../REGISTERED_RESULTS.md`: every registered quantity, printed in the article or not, and the deviations |
| 9 | `figures/make_fig_architecture.py`, `figures/make_fig_price.py`, `figures/make_fig_results.py` | Figs. 1, 2 and 3 (Fig. 1 is an SVG file set in TeX Gyre Termes; `rsvg-convert` turns it into a PDF) |

`e9_independent.py` and `e13_independent.py` are a second implementation of the analysis, by the same authors, that does not reuse
the registered code (`experiments/*/source/n1/analysis_*.py`). They give the same point values; intervals differ by resampling noise only.

| In the article | Where it comes from |
|---|---|
| Table III, Fig. 3a, Section VI-B | steps 2 and 3 (terciles, tree sizes and prompts: step 5) |
| Fig. 3b, Section VI-C | step 3 (exponents: step 5) |
| Table IV, Fig. 3c and 3d, Section VI-D | steps 3 and 5 |
| Table V, Section VI-E | step 3; contexts above the ceiling: step 4; budget: step 5 |
| Section VII | step 1 (E8) |
| Fig. 2, Sections IV-B and V-C | step 6 |

`out/traceability.md` lists each printed value with its key in `out/values.json` and its script. `analysis/flatten.py` writes it
when the article is typeset.
