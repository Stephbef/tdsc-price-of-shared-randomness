## 12. Deviations from the registered procedures

In the two runs of the article (E9 and E13) no threshold was changed after the data and no verdict depends on a deviation.

**First run (E9).**
- The final analysis did not run on the server: all ten computing tasks finished, the launcher stopped before the summary. The frozen analysis code was run off-line on the raw files, and a second implementation by the same authors gives the same point values.

**Second run (E13).**
- It was registered as one launch and ran as two. A first attempt stopped before any computation because of a library loading error; the launcher template was changed (v5.1), the hashed code and the registration file were not. The OLMo-2 arm ran in a second launch, after its drafter had been copied to the off-line server. The other results of E13, including the outcome of H15, could be read at that time; the criterion of H17 and the code were fixed before. The result files common to the two archives are identical.
- H11r repeats the criterion of H11 on another population of prompts, not on a new sample of the first one. E9 draws on the instruction-only categories (open_qa, general_qa, brainstorming, creative_writing). The splits `human_*` used by E13 were built earlier as human texts for the watermark experiments: any category, human answer of at least 600 characters. E13 is therefore an extension of E9 rather than an exact replication. The registration names the splits but does not state this filter.
- H12 was formulated from the first run and registered, with its numerical predictions, before the second run.
- The two runs, the registration of the second and the OLMo-2 launch took place on the same day (24 December 2026).
- The intervals printed in the article come from `e9_independent.py` (5,000 resamples) and `e13_independent.py` (4,000 resamples; 1,000 for extraction), not from the registered analysis (2,000; 500). Point values are identical. Intervals of H14, H16 and of the standard-test reference come from the registered analysis.

**Earlier campaign (E0 to E8, H1 to H10).**
- The first analysis of E8 did not use the registered estimator. H10 failed on Qwen under that analysis and holds under the registered one ([`ERRATA.md`](ERRATA.md)).
- H8 is met by a narrow margin: the slope with the seed known is -0.810, for a criterion of at most -0.8, and its 95% bootstrap interval over contexts is [-1.05, -0.57].
- H9 asks the winning tokens of the two implementations to agree in at least 99.999% of the rounds. They agree in all 2,560 rounds compared per model, which is too few to establish that level.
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

Computed by `v23_reanalysis.py`, `v24_extra.py` and `v25_extra.py` on the archived files: the gain of 64 nodes with nothing shared over 32 nodes with nothing shared, its difference with price 5 and with full sharing at 32 nodes, the gain of price 5 at 64 nodes, and the share of the target passes saved; the ratio of squared median errors after the same number of draws, with four gaps and with all nine; the savings at the accuracies 0.3 and 0.2; the share of the gaps for which the estimate under full sharing still falls back on counts; the gain by tercile of the target's uncertainty, by position, and on the prompts that refer to a missing passage; the acceptance of the ideal drafter against the ceiling; the exponents that would have met H12; the interval of the ratio between the two families in H15; the budget of Theorem 3 for whole responses. The example of Fig. 2 (`price_example.py`) the statements about it and the small counterexamples (`check_statements.py`), and the checks of the theorems (`check_*.py`) involve no model. The share of contexts in which the standard test passes the ceiling (`check_v2_sharper.py`) is computed from the archived laws of E1.

The gain by position is computed but not printed in the article. By blocks of sixteen starting positions, over the first 96 of the 128, the gain of price 5 at 32 nodes goes, in the second run at T=1.0, from 7.0% in the first block to 12.9% in the last with the 0.5B drafter and from 10.1% to 20.9% with the 1.5B drafter; with OLMo-2 it shows no trend (18.3% in the first block, 15.9% to 19.6% after it). With the Qwen drafters the measured gain therefore depends on the length of the responses, here 128 tokens.
