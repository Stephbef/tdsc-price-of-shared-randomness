# LLM Speculative Decoding with Untrusted Drafters: The Exact Price of Sharing Sampling Randomness

Code, registrations and raw results for the article

> Befoum Stephane Richard, Qi Xia, Jintao Luo, Jianbin Gao, Hu Xia, Kombou Victor, Tsabeng Nguimgo Inesse Gavilla.
> *LLM Speculative Decoding with Untrusted Drafters: The Exact Price of Sharing Sampling Randomness.* Manuscript, 2026.

School of Computer Science and Engineering (School of Cyber Security),
University of Electronic Science and Technology of China (UESTC), Chengdu, China.

## In short

A provider runs a large target model; a drafter that it does not control proposes tokens. Sharing the provider's sampling
noise with the drafter raises acceptance, but it also reveals the target's distribution. The article measures this leak by
the *price* of a token, the number of ordinary samples that it is worth to the drafter.

- In every protocol that keeps the target's distribution, accepting a drafted token more often than the target's largest
  token probability reveals more than the text (Theorem 2).
- Stable-Split Gumbel (SSG) publishes one part of the Gumbel noise and keeps the other. It is exact for every drafter, its
  price is exactly 1/α for every pair of models, and no exact protocol with the same collision probability has a smaller
  price (Theorem 4, Corollary 2).
- On Qwen2.5-7B and OLMo-2-7B at temperature 1.0, with draft trees of 32 nodes, price 5 writes 11% to 20% more tokens per
  target pass than robust verification without sharing, about 95% of what our drafters gain from the whole noise. A larger
  tree with nothing shared is the alternative: 64 nodes instead of 32 gain 11% to 13%, and the two add up. In
  simulated extraction, sharing all the noise reduces the draws that an observer needs by factors of 13.6 and 14.6, which
  grow with the accuracy sought, against 4.3 and 5.4 at price 5.

## What is in this repository

| Folder or file | Content |
|---|---|
| [`paper/`](paper/README.md) | One command from the raw archives to every measured number and the three figures of the article |
| [`REGISTERED_RESULTS.md`](REGISTERED_RESULTS.md) | Every registered hypothesis and quantity with its outcome, whether or not the article prints it, and the deviations from the registered procedures |
| [`theory/`](theory/README.md) | Numerical checks of the theorems (NumPy only) |
| `experiments/` | For each experiment: the registration file, the frozen runner that was executed, its SHA-256 and its source |
| `results/` | Raw result archives with their SHA-256 |
| [`analysis/`](analysis/README.md) | Analysis of the earlier experiments E0 to E8 |
| `figures/` | Figures of the earlier experiments; they are not printed in the article |
| [`ERRATA.md`](ERRATA.md) | Corrections, first of all of the first analysis of E8 |

## Rebuild the article's numbers and figures

```bash
pip install numpy scipy torch matplotlib      # CPU versions are enough
bash paper/run_all.sh                   # about ten minutes on two cores; no GPU, model or network
```

## Experiments

| Folder | Experiment | Hypotheses | In the article |
|---|---|---|---|
| `05_E13_second_run_v5.1` | E13: six prices, two temperatures, nucleus sampling, OLMo-2, 32-bit control, ideal drafter, extraction on two families, throughput model | H11r, H12 to H17, precision control | Section VI (second run) |
| `04_E9_tokens_per_pass_v4.0` | E9: tokens per target pass on real drafters | H11 | Section VI (first run) |
| `03_E8_vLLM_seeded_sampler_v3.1` | E8: reimplementation of the client-seeded sampler of vLLM | H9, H10 | Section VII |
| `02_E6-E7_SSG_defense_v2.0` | E6: acceptance and extraction under SSG; E7: generator-based seeded sampler, emulated | H5 to H8 | not used, except as a comparison in `REGISTERED_RESULTS.md` |
| `01_E0-E4_pilot_and_confirmatory_v1.3` | E0 to E5: sanity checks, acceptance, integrity, extraction, watermarks | H1 to H4 | the laws of E1 (Section VI-E) |

Hypotheses, thresholds, seeds and analysis code were fixed in the `PREREGISTRATION*.md` file of each experiment and hashed
before the run. The registration is internal: no third party time-stamped it, and the two runs E9 and E13 took place on the
same day. The OLMo-2 arm of E13 was launched last, when the other results could already be read. Of the nineteen registered criteria, sixteen
are met; H4, H15 and the precision control are not. H10 failed under the hashed analysis code and is met with the estimator
that its registration specifies (`ERRATA.md`). All outcomes, and every departure from a registered procedure, are in
[`REGISTERED_RESULTS.md`](REGISTERED_RESULTS.md).

## Scope

- Speed is measured in tokens per target pass. Throughput is modeled from measured times; there is no end-to-end system.
- The two runs use two populations of prompts: E9 draws on four categories without a passage, E13 on all categories,
  restricted to prompts whose human answer has at least 600 characters. OLMo-2 uses prompts of E9.
- Extraction is simulated on the real next-token laws, and the observer is told which tokens are the most likely ones.
- The guarantees of SSG hold when the provider draws the public part once the prompt is fixed, one part per position of the
  text. If the observer chooses it, only the weaker bound of Proposition 2 remains.
- E8 studies our own reimplementation of the sampler. No vLLM code was run and no server was queried.

## Frozen runners and checksums

```bash
for d in experiments/*/; do (cd "$d" && sha256sum -c run_*.sha256); done
(cd results && sha256sum -c SHA256SUMS.txt)
```

Each runner is one self-contained shell file that embeds its source and verifies it before starting; `source/` holds the
same code unpacked, for reading.

## Run the experiments again

Linux, Python 3.10, PyTorch with CUDA; the experiments ran offline on two NVIDIA A800 (80 GB) with
`torch 2.7.1`, `transformers 4.57.6`, `tokenizers 0.22.2` and `numpy 2.2.6`. The models are not redistributed:
`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`,
`allenai/OLMo-2-1124-7B-Instruct`, `allenai/OLMo-2-0425-1B-Instruct`. The runners expect them under
`B3_run/models/<name>` relative to the working directory (see `configs/base.json`).

```bash
bash experiments/04_E9_tokens_per_pass_v4.0/run_tdsc_n1_e9.sh e9          # 33 minutes on our server
bash experiments/05_E13_second_run_v5.1/run_tdsc_n1_e13.sh e13
bash experiments/03_E8_vLLM_seeded_sampler_v3.1/run_tdsc_n1_e8.sh e8
bash experiments/02_E6-E7_SSG_defense_v2.0/run_tdsc_n1_e6.sh e6
bash experiments/01_E0-E4_pilot_and_confirmatory_v1.3/run_tdsc_n1.sh confirm
```

Prompts: `source/data/n1_data.json`, a fixed split of databricks-dolly-15k; its SHA-256 is recorded in the file.

## Responsible disclosure

The mechanism studied in E8 concerns software in wide use. It was described publicly on 1 December 2026 in
[issue 71034](https://github.com/vllm-project/vllm/issues/71034) of the vLLM repository. We also reported it, with the remedy
described in the article, to the vLLM maintainers on 22 December 2026 through their private security-advisory process. No
production service was queried.

## License

Code: MIT (see `LICENSE`). `n1_data.json` is derived from databricks-dolly-15k and keeps its CC BY-SA 3.0 license. Model
weights are not included and remain under their own licenses.

## Citation

```bibtex
@misc{richard2026untrusted,
  title  = {LLM Speculative Decoding with Untrusted Drafters: The Exact Price of Sharing Sampling Randomness},
  author = {Richard, Befoum Stephane and Xia, Qi and Luo, Jintao and Gao, Jianbin and Xia, Hu and Victor, Kombou and Gavilla, Tsabeng Nguimgo Inesse},
  year   = {2026},
  note   = {Manuscript}
}
```
