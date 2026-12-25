## 12. Deviations from the registered procedures

In the two runs of the article (E9 and E13) no threshold was changed after the data and no verdict depends on a deviation.

**First run (E9).**
- The final analysis did not run on the server: all ten computing tasks finished, the launcher stopped before the summary. The frozen analysis code was run off-line on the raw files, and an independent recomputation gives the same point values.

**Second run (E13).**
- It was registered as one launch and ran as two. A first attempt stopped before any computation because of a library loading error; the launcher template was changed (v5.1), the hashed code and the registration file were not. The OLMo-2 arm ran in a second launch, after its drafter had been copied to the off-line server. The other results of E13, including the outcome of H15, could be read at that time; the criterion of H17 and the code were fixed before. The result files common to the two archives are identical.
- H12 was formulated from the first run and registered, with its numerical predictions, before the second run.
- The two runs, the registration of the second and the OLMo-2 launch took place on the same day (24 December 2026).
- The intervals printed in the article come from `e9_independent.py` (5,000 resamples) and `e13_independent.py` (4,000 resamples; 1,000 for extraction), not from the registered analysis (2,000; 500). Point values are identical. Intervals of H14, H16 and of the standard-test reference come from the registered analysis.

**Earlier campaign (E0 to E8, H1 to H10).**
- The first analysis of E8 did not use the registered estimator. H10 failed on Qwen under that analysis and holds under the registered one ([`ERRATA.md`](ERRATA.md)).
- H1 to H4 were tested on a confirmatory split disjoint from the pilot; H1 was registered as descriptive. H5 to H10 were each tested in a single run, on prompts of the pilot split.
- The implementation gate of the first protocol (bfloat16, total variation below 0.02) stopped the pilot before any experiment and was replaced by a 32-bit gate at 1e-3 (v1.2).
- The first run of E8 was stopped after 75 of 200 contexts because it was slow, and restarted with a cheaper equality check (v3.1). The registered text still describes v3.0.
- E5 (descriptive) and some registered secondary outcomes are not used in the article: the end-to-end check of the protocol engine (E1v), a second watermark in E4, a variant of E2, the runs at temperature 0.7, and the partial reveals of E3. Their results are in `report.md` of the confirmatory archive.

**Protocol facts that a reader may need (E9 and E13).**
- The end-of-text token is suppressed: every response has 128 tokens. A round that reaches the last token is truncated.
- Prompt sets (names of the splits in `n1_data.json`): E9 tests on `confirm[0:500]` (T=1.0) and `confirm[500:1000]` (T=0.7). E13 tests on `human_confirm[0:500]` (arm A10), `human_confirm[500:1000]` (A07), `human_pilot[0:300]` (top-p) and `confirm[0:300]` (OLMo-2, that is, prompts of the first run); extraction uses `pilot[0:300]`; the 32-bit control and the ideal drafter reuse the first 64 and 100 texts of A10. Fitting uses separate prompts and texts.
- About a quarter of the prompts of A10 (127 of 500) belong to categories whose instruction refers to a passage that the prompt does not contain. The gain at price 5 is smaller on them: 12.1% against 13.2% with the 0.5B drafter, 16.5% against 20.8% with the 1.5B drafter (32 nodes).
- In the top-p arm the drafter is not truncated. In the OLMo-2 arm the 1B drafter receives the dialogue format of the target, for which it was not trained.
- The 32-bit control recomputes the trees and the one-token laws on texts that were written, and with parameters that were fitted, in bfloat16.
- The standard test and the robust trees verify the same number of tokens but not the same object: a chain sampled by the drafter against a tree of its most likely continuations.

## 13. Quantities of the article that were not registered

Marked "secondary" in the article and computed by `v23_reanalysis.py` on the archived files: the observer's advantage (ratio of squared median errors after the same number of draws) and its curves; the gain by tercile of the target's uncertainty and by position; the acceptance of the ideal drafter against the ceiling; the exponent fitted in each condition; the interval of the ratio between the two families in H15. The example of Fig. 1D (`frontier_example.py`) and the check of Theorem 2 (`check_theorem2.py`) involve no model. The share of contexts in which the standard test passes the ceiling (`check_v2_sharper.py`) is computed from the archived laws of E1.
