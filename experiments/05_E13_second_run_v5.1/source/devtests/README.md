# Developer checks of E13 (CPU, small models; not run on the server)

- `check_analysis_vs_e9.py <E9 results/e9 dir> <scratch dir>` — the E13 analysis code applied to the raw E9 results gives the E9 numbers.
- `check_tasks.py <fake server root> <results dir of mode e13cpu> <frozen E6 source dir>` — every task recomputed with independent code.
- `check_real_vocab.py` — the key functions at the real vocabulary size.

The fake server is built by `devtools/make_fake_server.py`; a second-family drafter is added as a noisy copy of the fake OLMo-2 target.
Robustness runs (two workers, mixed precision, injected failures, kill and resume, missing optional model, other tokenizer,
failing final analysis) use the hooks `TDSC_TEST_FAIL`, `TDSC_FORCE_WORKERS` and `TDSC_RETRY_SLEEP` of `run_e13.py`.
