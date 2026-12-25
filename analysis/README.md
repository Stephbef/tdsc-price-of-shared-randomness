# Analysis of the earlier experiments (E0 to E8)

The article uses two outputs of this folder: the corrected analysis of E8 (Section VII) and the verdicts of H1 to H10. Its
other numbers come from [`paper/`](../paper/README.md), whose `run_all.sh` also runs `recompute.py`.

```bash
pip install numpy torch matplotlib        # CPU versions are enough
python analysis/recompute.py              # about one minute on two CPU cores
python figures/mkfigs.py                  # figures of the earlier draft (E1, E3, E6, E8)
```

| File | Role |
|---|---|
| `common.py` | Checks the SHA-256 of each archive in `results/`, unpacks it into `analysis/.cache/`, imports the frozen extraction module of the experiments, and provides the bootstrap. |
| `recompute.py` | Recomputes all values and figure series: E1 to E4, E6 to E8, with the corrected analysis of E8 next to the first one. |
| `traceability.py` | For the earlier draft (v1.5): lists every measured value printed in it with its raw file, its key and its recomputed value, and every other number (setting, threshold, constant) with its source. With `--tex` it checks the manuscript against them and fails if a number differs or has no source. |
| `out/numbers.json` | All values, with intervals. |
| `out/tables.md` | The main tables in readable form. |
| `out/traceability.md` | The traceability table of the earlier draft. |

Conventions. Medians, slopes and rounds to a given accuracy come from the frozen functions of
`experiments/02_E6-E7_SSG_defense_v2.0/source/n1/extraction.py`. Intervals are 95% percentile bootstrap intervals over
prompts (10,000 resamples) or contexts (5,000 resamples). When a method does not reach an accuracy within 2^15 rounds, in
the data or in a resample, 2^15 is used, so the corresponding ratio is a lower bound.

The archives are never modified.
