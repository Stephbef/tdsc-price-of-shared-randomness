# Errata

The article that this repository accompanies was rewritten in December 2026 and has a new title. Its Section VII uses the
corrected numbers of E8 below. The remarks on the theory concern earlier drafts; for a party that chooses the public
randomness, Proposition 2 of the current article gives a bound that those drafts did not have.

## 25 December 2026: Algorithm 1 of the drafts up to v2.3

**What was wrong.** The algorithm printed in those drafts drew a new public part at every round. The proofs covered one
token, and the guarantees for a whole response (exact text for every drafter, exact exchange rate) do not hold for that
algorithm: the law of a token could depend on where the rounds end.

**How it was corrected.** The article now prints a protocol with one seed per response, drawn once the prompt is fixed, and
one public part per position of the text, used once. Proposition 1 proves that the whole text is then exact for every drafter,
and Theorem 3 bounds the rounds of a whole response. `paper/analysis/check_proposition1.py` and
`paper/analysis/check_theorem3_responses.py` check both numerically.

**What is not affected.** The two runs of the article (E9 and E13) draw the noise once per position and per text, as the
corrected algorithm does. No measured number changes.

## 23 December 2026: analysis of E8 (client-seeded sampler)

**What was wrong.** The first analysis of E8 dropped every logit gap that the constraints had not yet bracketed on
both sides. `experiments/03_E8_vLLM_seeded_sampler_v3.1/source/run_e8.py` stores these gaps as `NaN`, and the median
(`torch.nanmedian`) ignores them. The pre-registration announces the estimator of E3 and E7, which replaces such a gap
by the count estimate (Jeffreys log-ratio) of the same transcript. At 181 draws the dropped gaps were 52% of all gaps on
Qwen2.5-7B and 43% on OLMo-2-7B, and they were the hard ones. The first analysis was therefore far too favorable to the
attacker.

**How it was corrected.** `analysis/recompute.py` (function `e8`) applies the registered estimator to the same raw data.
In `raw.pt` the error of the count estimate is stored as the `private` error of the same context, gap and checkpoint,
because both arms use the same tokens. No threshold and no raw file was changed, and no experiment was run again.

| Quantity | First analysis (wrong) | Registered estimator (correct), 95% bootstrap interval |
|---|---|---|
| Draws to error 0.05, seed known, Qwen2.5-7B | 189 | 1,882 [972, 4,835] |
| Draws to error 0.05, seed known, OLMo-2-7B | 185 | 918 [648, 1,787] |
| Reduction at error 0.05, Qwen2.5-7B | > 173 | > 17.4 [6.8, 30.8] |
| Reduction at error 0.05, OLMo-2-7B | 129 | 26.0 [18.1, 34.4] |
| Slope, seed known, Qwen2.5-7B | -0.76 | -0.99 [-1.04, -0.92] |
| Slope, seed known, OLMo-2-7B | -0.85 | -1.00 [-1.04, -0.96] |
| Error ratio at 32,768 draws, Qwen2.5-7B | 73.3 | 20.6 [10.8, 27.1] |
| Error ratio at 32,768 draws, OLMo-2-7B | 64.9 | 32.0 [22.7, 43.2] |
| Hypothesis H10 | fails on Qwen, holds on OLMo | holds on both |

If a gap that is not bracketed counts as an infinite error, the draws to error 0.05 are 1,889 and 921, which leads to the
same conclusion. H9 is not affected.

**What is superseded.** Any text written before 23 December 2026 that quotes the numbers of the second column, including
manuscript drafts up to v1.4. The first version of this repository repeated some of them in `figures/make_arch.py` and
`figures/fig/curves.json`, and its README counted H10 among the hypotheses that fail. The files `summary.json`,
`E8_summary_all.json` and `tdsc_n1e8_e8.log` inside `results/results_tdsc_n1e8_v31.tar.gz` also contain them. The
archive is frozen by its SHA-256 and is left as it is.

## Other corrections made in the same review

- **Scope of E8.** The docstring of `source/vllm_murmur.py` says that E8 asserts bit-exactness against vLLM's Triton
  kernel. It does not: no vLLM code was run. E8 compares our PyTorch (GPU) and NumPy (CPU) reimplementations with each
  other. vLLM evaluates the inner logarithm with its own approximation, and the difference was not measured. The file is
  embedded in the frozen runner, so the docstring is left as it is.
- **Scope of the theory.** Drafts of the paper presented the bound 1/(1-gamma) as uniform over directions, and SSG as optimal
  without naming the observer. The bound holds in the worst direction and on average over coordinates. SSG attains it
  against a passive observer only, and gives no guarantee when the observer chooses the randomness or the seed. Drafts also
  ordered the observer views by power (V1 < V2a < V2b); a party that sets a seed (V2b) is not stronger than one that chooses
  the randomness directly (V2a), so the order was removed.
- **Emitted tokens in E8.** They were compared in 2,560 rounds per model. This is too few to establish the 99.999% level
  named in H9.
- **Noise formula.** In vLLM's default 32-bit mode the noise is `-log(-log(1-u))`. Drafts of the paper printed
  `-log(-log(u))`. The code was correct.
- **Gain retained by SSG.** Drafts gave the mean of per-prompt ratios. The frozen analysis uses the ratio of the means
  over prompts: 0.959 and 0.953 at alpha = 0.2, instead of 0.96 and 0.96.
- **E6 diagnostics.** The report inside the E6 archive prints a mean z-score of 8.6e10 for the self-agreement check. The
  z-score divides by a Monte-Carlo standard error that is zero at many positions. The aggregated check is in
  `analysis/out/numbers.json` (`E6a/self_agreement_mean_gap`): the mean gap is at most 6e-4.
- **E5** (descriptive experiment on the partial release of watermark keys) was run with the confirmatory experiments. Its
  results are in the confirmatory archive (`report.md`). The first version of this README did not mention it.
