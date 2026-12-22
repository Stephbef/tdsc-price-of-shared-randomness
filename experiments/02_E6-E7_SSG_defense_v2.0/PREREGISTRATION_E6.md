# TDSC N1 — Pre-registered protocol for E6 (SSG defence) and E7 (seeded-sampler emulation), v2.0

Written and frozen on 2026-12-17, **before any E6/E7 computation on real models**. Decisions D60, D62–D65.
This file, the configs, the data and the code are hashed into `protocol_freeze.json` before any GPU computation (same mechanism as v1.3).
The v1.3 protocol (`PREREGISTRATION.md`, E0–E5) is unchanged and runs from its own frozen package. E6/E7 are new experiments added after the theory report (THEORY_REPORT.md) and the pilot.

## 0. Why these experiments
- **E6.** THEORY_REPORT §3–§4 proves:
  - an agreement–leakage frontier, Fisher inflation ≥ 1/(1 − γ);
  - that the stable-split Gumbel strategy SSG_α attains it exactly: K = αΣ_P, I_S = I_P/α, agreement within α·min(σ_P, σ_Q) of Gumbel.
  
  The theory measures gain by self-agreement. E6 measures what matters operationally:
  - (a) speculative acceptance of SSG on real target/drafter pairs;
  - (b) logit-extraction cost from SSG transcripts;
  - (c) compute cost.
- **E7.** Revealed sampling randomness is no longer exotic. Late-2026 systems share or pre-draw the target's sampling noise with the drafter: DICE in SGLang/vLLM; Zero-Entropy SD; Pando. Separately, vLLM's documented sampler serves seeded requests with a per-request `torch.Generator` and `probs.div_(q).argmax()`, i.e. an exponential race. E7 tests, by exact emulation of that code on our hardware, whether a client who knows the seed can regenerate the noise bit-exactly and then extract logits at the fast (1/m) rate. **No real vLLM server and no third-party service is used.**

## 1. Models, data, randomness
- **Models.** Same as v1.3: target Qwen2.5-7B-Instruct (bf16); drafters Qwen2.5-0.5B (D1) and 1.5B (D2).
- **Data.** Prompts from the `pilot` split (instruction-only Dolly, frozen in v1.3). No threshold below was tuned on E6/E7 data.
- **Randomness.** All randomness is keyed by fixed keys in `configs/e6.json` (`ssg`, `seeded_api`) through the v1.3 PRF. Positive α-stable variables use the Kanter/Chambers–Mallows–Stuck representation, in float64 and log-space.

## 2. Known-truth tests (abort on failure; `E0_ssg`)
1. Laplace transform of the stable sampler: |MC − exp(−s^α)| < 5·10⁻³ for α ∈ {0.05, 0.2, 0.5}, s ∈ {0.5, 1, 2}.
2. SSG marginal: E_S P_S = P (max error < 5·10⁻³); self-agreement = 1 − ασ_P (± 10⁻²).
3. Lemma C.4: A_SSG ≥ A_Gumbel − α·min σ − 4 SE on random pairs.
4. Attacker MLE: error ratio (α = 0.2)/(α = 1) in (0.2, 0.9) (theory √0.2 ≈ 0.45).
5. Seeded noise reproducible on CPU.

v1.3's E0 (CPU tests, generator on both GPUs, fp32 implementation gate) also runs.

## 3. E6a — acceptance on real pairs
- **Setup.** 200 pilot prompts; the target samples 128 tokens (as E1). At 8 PRF-chosen positions per prompt (1 600 positions), the full-vocabulary P (target) and Q (D1, D2) are obtained by teacher forcing.
- **Exact per position:**
  - private ⟨P, Q⟩;
  - Gumbel (Daliri Th. 3);
  - Leviathan 1 − TV;
  - time-sharing at equal self-gain, TS_λ with λ = 1 − α: (1 − α)A_G + α⟨P, Q⟩.
- **SSG_α, α ∈ {0.02, 0.05, 0.1, 0.2, 0.5}.** A = E_S⟨P_S, Q_S⟩ by Rao–Blackwellised Monte Carlo (128 draws of S over the full vocabulary, common random numbers across α and drafters).
  - Known-truth check: self-agreement vs 1 − ασ_P (z-scores).
  - Lemma C.4 check: violations beyond 4 SE are counted.
- **Reported:** means with 95% bootstrap CIs over prompts, and the fraction of Gumbel's gain retained, (A_SSG − A_P)/(A_G − A_P).
- **H5:** for both drafters and every α ∈ {0.05, 0.1, 0.2, 0.5}, A_SSG − A_TS(λ = 1 − α) > 0, with the 95% bootstrap CI over prompts above 0.
  - Prediction: numerically supported on synthetic pairs (54/54 in the theory report); not guaranteed by any theorem.

## 4. E6b — extraction from SSG transcripts
- **Contexts.** 200 target contexts (first E6a position of each prompt), reduced exactly to top-64 plus the lumped tail. For SSG, lumping is exact by stability.
- **SSG attacker.** Conditional maximum likelihood on rounds whose token is a real top-64 token. It uses S of real tokens only, never the tail's S, so it is conservative. Ridge 10⁻⁴ on θ; damped Newton.
  - α ∈ {1 (private), 0.5, 0.2, 0.1, 0.05}.
- **Same contexts, pilot estimators unchanged:**
  - Gumbel closure;
  - time-sharing λ ∈ {0.5, 0.8, 0.9} (= pilot "partial" transcripts);
  - private Jeffreys.
- Up to 2¹⁵ rounds; √2 checkpoints.
- **Primary metric:** median absolute error of gaps to ranks 2–5; slopes fitted for n ≥ 2⁸; rounds-to-ε with log–log interpolation.
- **H6 (SSG keeps the private rate):** for α ∈ {0.1, 0.2}, both conditions hold:
  - (i) slope ∈ [−0.70, −0.35];
  - (ii) rounds_SSG(ε)/rounds_private-MLE(ε) ∈ [α/3, 3α].
  
  Here ε = 0.05, or 0.1 if the private MLE never reaches 0.05. Theory: ratio → α asymptotically.
- **H7 (SSG dominates time-sharing on extraction at equal self-gain):** for α ∈ {0.5, 0.2, 0.1} with λ = 1 − α, rounds_SSG(0.05) ≥ 2 × rounds_TS(0.05). If SSG never reaches ε within 2¹⁵, the ratio is bounded below by 2¹⁵/rounds_TS.

## 5. E6c — compute cost (descriptive, no hypothesis)
- GPU time per sampling step, V = 152 064, batch 1 and 32: the exponential race (vLLM) against SSG_0.1 (stable draw in fp32 and fp64, softmax, private race).
- Communication: none if S is derived from a shared PRF seed, as Gumbel noise is today.

## 6. E7 — seeded-sampler emulation
- **Server (GPU 0).** 50 target contexts (PRF position in a 64-token target response). probs = softmax(full lm_head logits, float32). For each of 4 096 requests with seed s_k, the noise is drawn exactly as in vLLM's seeded branch: `q[0].exponential_(generator=torch.Generator().manual_seed(s_k))` on a (1, V) float32 tensor, and y = argmax(probs/q).
  - Unseeded control: the noise comes from a generator the client does not know; the client sees y only.
- **Attacker (another process, GPU 1).** Regenerates q from s_k; checks bit-exact equality on the 64 candidate tokens and float64 checksums (sum, sum of squares) of the full vector.
  - Estimator: Gumbel-closure with g = −log q on the candidate set.
  - Declared limitation: the candidate set is the true top-64 (oracle), used for evaluation simplicity.
  - Unseeded baseline: Jeffreys log-count ratios.
- **H8:** all three conditions hold:
  - bit-exact reconstruction in ≥ 99.9% of requests;
  - seeded slope ≤ −0.8;
  - unseeded slope ≥ −0.65.
  
  Slopes are fitted for n ≥ 256, primary gaps.
- **Scope.** The emulation copies the documented code. Whether a production vLLM deployment exposes the same stream depends on its version, hardware and configuration: **not verified**. No claim is made about any commercial API.

## 7. Execution policy
Same as v1.3: E0 failures abort; smoke on real models first; a task failing twice is recorded and counts as "not established". Single run (no pilot/confirm split for E6/E7): the hypotheses above are fixed in advance from theory, not from data.

## 8. Ethics
E7 concerns a documented reproducibility feature of an open-source engine. If H8 holds, the PI is advised to notify the vLLM maintainers before submission, with a description of the issue and of the mitigation: never accept client seeds for drafter-invariant or Gumbel-max decoding, or key the generator with a server secret.
