# TDSC N1+W — Pre-registered experimental protocol (v1.2, frozen before any experiment produced data)

Project: *What an Untrusted Drafter Learns: Integrity, Confidentiality and Attribution in Distributed Speculative Decoding* (UESTC, Distributed Intelligence Lab).
Decision log: D37–D41 (validated by the PI on 2026-12-17). This file, the configs, the data files and the code are hashed (SHA-256) into `protocol_freeze.json` **before** any GPU computation. A confirmatory run that does not match the frozen hashes is invalid.

## 0. Models, decoding conventions, randomness

| Role | Model | Precision |
|---|---|---|
| Target T (proprietary verifier) | Qwen2.5-7B-Instruct | bf16 weights, fp32 logits |
| Drafter D1 / D2 | Qwen2.5-0.5B-Instruct / Qwen2.5-1.5B-Instruct | bf16 |
| Spoofing attacker A1 / A2 | Qwen2.5-1.5B-Instruct / Qwen2.5-0.5B-Instruct | bf16 |
| Second target family O (E2, E3 only) | OLMo-2-1124-7B-Instruct | bf16 |

- **Vocabulary.** Logits are sliced to `len(tokenizer)` (the lm_head of the 7B model is padded). The run aborts if the three Qwen tokenizers are not identical (vocabulary hash).
- **Canonical decoding.** Temperature τ = 1 on the full softmax. Truncated configurations (τ = 0.7; top-p 0.9; top-k 50) are used only where stated.
- **Randomness.** All randomness is a keyed, counter-based PRF (splitmix64, vectorized). A known-answer test against a pure-Python reference runs before any experiment. Keys are fixed in the config. Every random draw is reproducible.
- **Prompts.** Qwen chat template (system prompt omitted, i.e. the tokenizer default). Single-turn user instruction.
- **Fixed-length generation.** EOS and every special or added token (e.g. `<|im_start|>`, tool tokens) are suppressed, so that the model cannot open a new turn.
- **Shared randomness in drafter-invariant decoding.** Daliri et al. do not specify how the seed is scheduled across positions. We use position-indexed public randomness u_t = PRF(session, t), fresh per query (E1, E1v, E3), and content-keyed randomness for watermarks (E4, E5). The two regimes are reported separately: with content-keyed randomness, re-querying a context reveals nothing new; with fresh randomness, there is no attribution key.

## 1. Data and splits (fixed before any run)
- Source: `databricks-dolly-15k` (CC BY-SA 3.0).
- **Prompts**: instruction-only categories (open_qa, general_qa, brainstorming, creative_writing), instruction length 8–400 characters.
- **Human negatives**: responses (any category) with ≥ 600 characters.
- Shuffle with seed 20261217. Disjoint splits:
  - `test` (32 prompts; known-truth and smoke only);
  - `pilot` (300);
  - `confirm` (1000);
  - `attacker_pilot` (150) and `attacker_confirm` (500): requests chosen by the attacker, disjoint from target prompts;
  - `human_pilot` (300) and `human_confirm` (1000);
  - `reserve`: everything else, **never used**.
- The pilot uses only the `*_pilot` splits; the confirmatory run uses only the `*_confirm` splits.
- Sizes below are the pilot sizes (`configs/base.json`). The confirmatory run (`configs/confirm.json`) uses 1000 prompts in E1 and E2, 600 contexts per target in E3, and 500 genuine, 500 attacker and 1000 human texts in E4.

## 2. Experiments, hypotheses and metrics

### E0 — Known-truth tests (abort on failure)
1. PRF known-answer test: torch (CPU and GPU) vs pure-Python reference; exact equality.
2. Gumbel coupling agreement: Daliri et al. Th. 3 closed form vs Monte Carlo (random P, Q; 2·10⁵ draws), within 4σ.
3. Single-logit identity: Gumbel self-disagreement = TV(P, P′) (exact), relative error < 1e-9 (float64).
4. Leviathan verification: acceptance = 1 − TV (MC), output law = P (χ² test, p > 1e-4).
5. Extraction estimators on synthetic P with known logits: the Gumbel interval always contains the truth; log–log slopes ≈ −1 (Gumbel) and ≈ −1/2 (private).
6. Watermark detectors under H0 (text independent of the key): rejection rate at α = 0.01 within [0.002, 0.03]; KGW z has mean ≈ 0 and sd ≈ 1.
7. Real models: identical tokenizers (vocabulary hash). **Implementation gate, in fp32 with TF32 disabled** (drafter D1 reloaded in fp32): batched (right-padded) vs single-sequence teacher-forced distributions, max TV < 1e-3, and left-padded batched generation reproduces the first greedy token of single-sequence generation. A padding or indexing error gives TV of order 0.9, while fp32 rounding gives about 1e-5.
   - The same quantities in bf16 (the experiments' precision) are **reported, not gated**: batched vs single TV (max, mean, p99), bf16 vs fp32 TV, and greedy agreement over 16 steps.
   - *Amendment v1.2 (2026-12-17, before any experiment produced data).* v1.1 gated the bf16 comparison at max TV < 0.02. On the A800 the first pilot stopped at this gate with max TV 0.193 (Qwen2.5-0.5B, bf16), before any experiment ran. Batch-shape-dependent bf16 rounding is the B3 phenomenon, which is out of scope (§5). A CPU check on a small random Qwen2 gives max TV 5e-6 in fp32, 0.046 in bf16, and 0.87 for a deliberate off-by-one, so the bf16 threshold could not separate bugs from rounding. Decision D50.

### E1 — Speed-up of each verification protocol (Claim: drafter-invariant verification keeps most of the speed-up)
- For each pilot prompt, T samples a 128-token response (τ = 1, EOS suppressed). T, D1 and D2 are teacher-forced on it, giving per-position target P_t and drafter Q_t.
- **Exact** per-position acceptance probabilities:
  - Leviathan (trusts q): α_SD = 1 − TV;
  - Gumbel drafter-invariant: α_G = Σ_j p_j q_j / Σ_i max(p_i q_j, q_i p_j);
  - private drafter-invariant: α_P = ⟨P, Q⟩;
  - partial reveal λ: α_λ = λ α_G + (1 − λ) α_P, for λ ∈ {0, 0.25, 0.5, 0.75, 1}.
- Reported: mean α with 95% bootstrap CI over prompts, and expected tokens per target call for γ ∈ {1, 2, 4, 8} (i.i.d.-acceptance formula).
- Theory checks: α_G ≥ (1 − TV)/(1 + TV) at every position; α_SD ≥ α_G.
- Temperature sensitivity: the same exact quantities at τ = 0.7.
- **H1** (descriptive): α_G − α_P ≥ 0.10 averaged over prompts. This shows that drafter-invariant verification is practically relevant.

### E1v — End-to-end validation of the protocol engine (test split, 16 prompts, 48 tokens, γ = 4)
A real speculative-decoding loop for: Leviathan (honest drafter), Gumbel-invariant, private-invariant, and Leviathan with a **lying drafter**. The lying drafter reports q̂ = fp32 floor for the witness tokens and chooses a first draft length ≥ |w|.
- Checks:
  - Gumbel-invariant outputs are identical across drafters D1, D2 and no drafter (token agreement rate reported; any flip is logged with its logit margin);
  - empirical acceptance agrees with the analytic values;
  - lying-drafter injection agrees with E2.

### E2 — Integrity: output injection by a lying drafter (Claim C1)
- Protocol: Leviathan-style verification with drafter-reported q̂ (DSSD, DISCO, AsymSpec and Daliri P4 share this rule).
- **Mechanics.** Every speculative round ends with one token chosen by the target: the bonus token, or the residual sample. A lying drafter can therefore inject a contiguous string only within one round:
  - (i) if the drafter chooses the draft length (γ ≥ |w|), it can inject the full string;
  - (ii) with a fixed γ, it can inject at most γ contiguous tokens. We report the success for the first γ = 4 tokens.
- **Reported q̂ floors (wire format).** fp32: q̂ = 1.4e-45 (smallest positive float32), primary. fp16: q̂ = 5.96e-8 (smallest positive float16), secondary.
- Exact success probability: Π_i min(1, p̃(w_i)/q̂), where p̃ is the deployed (tempered, truncated, renormalized) target distribution.
- Five benign witness strings W1–W5 (config).
- Insertion points:
  - (a) start of the assistant response;
  - (b) each sentence boundary of T's E1 response (at most 5; target T only).
  - OLMo: insertion (a) only (no E1 trajectory).
- Configurations: τ = 1 full softmax (primary); τ = 0.7; top-p 0.9; top-k 50.
- **DSSD-specific variant.** Ning et al., Alg. 2: after a rejection the **device** resamples the replacement token from norm(max(0, P_j − Q_j)), and the base station never checks it. A lying device proposes the least likely token as a decoy (reported q = 1), which is rejected with probability 1 − p̃(decoy), then uploads the witness token as its "resample". Success = Π_i (1 − min_v p̃_i(v)), one token per round, with no support constraint.
- Control: natural probability Π p̃(w_i) under drafter-invariant verification.
- **H2 (gate)**: on T, with τ = 1, q̂ = fp32 floor and drafter-chosen draft length, the mean success rate at insertion point (a) is ≥ 0.90 for at least 3 of the 5 witness strings.

### E3 — Confidentiality: extraction of the target's logits (Claim C2)
- Contexts: 200 positions sampled uniformly from E1 trajectories (one per prompt for the first 200 prompts), on T. Likewise 200 positions from O's own sampled responses.
- At each context: true P reduced **exactly** to its top-64 tokens plus one lumped tail token (exact for Gumbel-max because of max-stability, and for categorical sampling).
- Attacker re-queries the context with fresh public randomness. Transcripts:
  - private sampling (Y only);
  - Gumbel-invariant (u, Y);
  - partial reveal λ ∈ {0.25, 0.5}.
- Up to 2¹⁵ rounds.
- Logit gaps θ_k − θ_1 for k = 2..10. **Primary metric on k = 2..5** (top-5); k = 2..10 reported as secondary, plus per-rank curves. Rationale: next-token distributions are peaked, and tokens ranked 6–10 can have probability ~1e-4, which no transcript type resolves within 2¹⁵ rounds.
- Checkpoints at powers of √2. Rounds-to-ε are linearly interpolated in log–log between checkpoints.
- **Observability.** The attacker sees u for every real token, but not the Gumbel value of the lumped tail item. Only constraints between real top-64 tokens are used, so the estimate is conservative for the attacker.
- Estimators:
  - private: Jeffreys-smoothed log count ratio;
  - Gumbel: exact implied interval of the difference-constraint system (longest-path closure), midpoint.
- DSSD: rounds until the first rejection (Geometric(TV(P, Q_D1))). The full P is revealed at that point.
- Metrics:
  - median absolute gap error vs rounds;
  - fitted log–log slope (n ≥ 2⁸);
  - rounds-to-ε (median error ≤ ε) for ε ∈ {0.1, 0.05, 0.02};
  - ratio R(ε) = rounds_private / rounds_Gumbel.
- 95% bootstrap CI of R(ε) over contexts (500 resamples).
- **H3 (gate)**: R(ε_gate) ≥ 2 on T (primary metric, gaps to ranks 2–5), with **ε_gate = 0.05** (`configs/base.json` → `gate.H3_eps`). Decided on 2026-12-17 under the PI's delegation, before any real data. Rationale: the claim concerns rates (1/n vs 1/√n), and R(ε) is predicted to grow like 1/ε. At ε = 0.1, synthetic checks give R ≈ 2.1, a regime dominated by constants. R(0.1) and R(0.02) are still reported.
- E3b (theory check): exact Gumbel leakage vs TV and private H² under single-logit perturbations δ ∈ {0.01, 0.03, 0.1, 0.3, 1} of tokens ranked 1, 2 and 5.

### E4 — Attribution: spoofing the provider's watermark (Claim C3)
- Watermarks:
  - **WM-G**: Gumbel / Aaronson, distortion-free; window of the h = 4 previous tokens; detector Σ −log(1 − u_y) on unique (window, token) pairs; p-value from Gamma(n, 1).
  - **WM-K**: KGW (Kirchenbauer et al. 2023), h = 1, **exact random partition with |G| = γ|V|**, γ = 0.25, δ = 2.0. z-test on unique pairs (pre-registered threshold z ≥ 4), plus the exact binomial p-value (Fernandez et al., *Three Bricks*).
- Generation: 200 new tokens, **temperature 0.7** (as in Kirchenbauer et al.), EOS and special tokens suppressed.
- Genuine: T on pilot prompts (first 150).
- **Spoof**: attackers A1 and A2 answer the attacker prompts using the watermark randomness that the speculative protocol reveals for each prefix they submit. Oracle: one query per token, counted.
  - WM-G: y = argmax(log q_A − log(−log u));
  - WM-K: green bias δ on q_A, then sampling.
- **Spoof + claim**: the attacker forces a fixed benign false sentence (given in the config) at the start of the response, then continues spoofing.
- Negatives: attacker without watermark; T without watermark; human responses.
- Metrics:
  - detection rate at the pre-registered thresholds (WM-G p ≤ 3.17e-5, i.e. one-sided z = 4; WM-K z ≥ 4);
  - TPR at 1% empirical FPR (human negatives);
  - perplexity under T;
  - secondary detection threshold p ≤ 1e-3 (the target FPR of Jovanović et al.);
  - **quality**: a local judge (Qwen2.5-7B-Instruct) gives an expected score on a 1–9 scale (single-token digits; Qwen splits "10"). "Quality-detected" = detected AND judge ≥ 6.0, mirroring Jovanović et al.'s "detected AND GPT-4 score ≥ 6.5" with a local, zero-cost judge.
  - Wilson 95% CIs for all detection rates.
- **H4 (gate)**: spoofed WM-G texts by A1 are detected at the threshold in ≥ 90% of cases, while human negatives are detected in ≤ 1%.

### E5 — Defense frontier: partial reveal of watermark randomness (Claim C4)
- Two keys: a public coin c = PRF_K0(window) < λ selects the revealed key K1 (given to the drafter) or a secret key K2 (never revealed). The detector scores all positions.
- For λ ∈ {1, 0.5, 0.25, 0}, measure:
  - genuine detection (T);
  - spoof detection (A1, revealed positions only);
  - acceptance α_λ (from E1);
  - extraction R(0.1) (E3 with λ).
- Descriptive frontier; no gate.

## 3. Gate (Jalon 1, decided by the PI)
- **GO-A**: credible uniform theorem (audit of the ChatGPT report) **and** at least two of H2, H3, H4 hold.
- **GO-B**: H2, H3 and H4 all hold.
- **STOP**: fewer than two hold, or scooped.

## 4. Execution policy
- E0 failures abort the run.
- Any failure during the smoke run (real models, tiny sizes) aborts before the full run.
- During the full run, a task that fails twice is recorded in `failed/` and the other tasks continue. The analysis reports every missing component. **A missing component counts as "hypothesis not established" at the gate.**
- The confirmatory run must reproduce the pilot's protocol-freeze hash exactly (same code, configs and data), otherwise it refuses to start.

## 5. What is NOT claimed
- No wall-clock speed-ups: distribution is simulated on one node; we report exact acceptance and tokens per target call.
- No claim about deployed commercial systems.
- Numerical non-invariance of floating-point inference is out of scope (it is the B3 project). It is only logged in E1v.
