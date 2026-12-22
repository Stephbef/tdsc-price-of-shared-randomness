# The Price of Shared Randomness: Logit Leakage and an Optimal Defense in LLM Speculative Decoding

Code, pre-registrations, seeds and raw results for the paper

> Befoum Stephane Richard, Qi Xia, Jintao Luo, Jianbin Gao, Hu Xia, Kombou Victor, Tsabeng Nguimgo Inesse Gavilla.
> *The Price of Shared Randomness: Logit Leakage and an Optimal Defense in LLM Speculative Decoding.* Manuscript, 2026.

Distributed Intelligence Laboratory, School of Computer Science and Technology,
University of Electronic Science and Technology of China (UESTC).

## What is in this repository

| Folder | Content | Paper |
|---|---|---|
| `theory/` | Numerical checks of the theory (numpy only): identities, the matrix lower bound and its attainment by SSG, the non-asymptotic bound, SSG vs. time-sharing, extraction rates, protocol leakages. Each script has its recorded output `*.out.txt`. | Thms. 1–3, Prop. 1–2 |
| `experiments/01_E0-E4_pilot_and_confirmatory_v1.3/` | Frozen runner and source of experiments E0–E4 (sanity checks, integrity, agreement, extraction, impersonation); pre-registration of H1–H4. | Sec. on integrity, extraction; Table of H1–H10 |
| `experiments/02_E6-E7_SSG_defense_v2.0/` | Frozen runner and source of E6 (SSG defense on real models: acceptance, extraction rate, cost) and E7 (seeded-sampler emulation); pre-registration of H5–H8. | SSG evaluation, ablations over α |
| `experiments/03_E8_vLLM_seeded_sampler_v3.1/` | Frozen runner and source of E8 (offline reconstruction of the hash-derived seeded Gumbel noise and its effect on logit extraction); pre-registration of H9–H10. | Deployed-system section |
| `results/` | Raw result archives of the pilot, confirmatory, E6/E7 and E8 runs, with SHA-256 checksums. | All tables and figures |
| `figures/` | Scripts that draw the paper's figures, and the data they read. | Figs. 1–4 |

Every experiment was pre-registered before it was run: hypotheses, thresholds, seeds and analysis
are fixed in the `PREREGISTRATION*.md` file of each experiment folder. Eight of the ten hypotheses
hold; H4 and H10 (strict threshold, on Qwen) do not, and the paper reports them as such.

## Frozen runners and checksums

Each experiment folder contains the exact self-contained runner (`run_*.sh`) that was executed,
with its SHA-256 in `run_*.sh.sha256`. The runner embeds its source and verifies it before starting.
The `source/` folder holds the same code unpacked, for reading.

```bash
(cd experiments/01_E0-E4_pilot_and_confirmatory_v1.3 && sha256sum -c run_tdsc_n1.sh.sha256)
(cd experiments/02_E6-E7_SSG_defense_v2.0 && sha256sum -c run_tdsc_n1_e6.sh.sha256)
(cd experiments/03_E8_vLLM_seeded_sampler_v3.1 && sha256sum -c run_tdsc_n1_e8.sh.sha256)
(cd results && sha256sum -c SHA256SUMS.txt)
```

## Requirements

- Linux, Python 3.10, PyTorch with CUDA; experiments were run offline on 2 × NVIDIA A800 (80 GB).
- `transformers==4.57.6`, `tokenizers==0.22.2`, `huggingface_hub==0.36.2`, `safetensors==0.8.0`, `numpy`, `matplotlib`.
- Models (Hugging Face, not redistributed here): `Qwen/Qwen2.5-7B-Instruct` (target),
  `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` (drafters), `allenai/OLMo-2-1124-7B-Instruct`.
  The runners expect them under `B3_run/models/<name>` relative to the working directory (see `configs/base.json`).
- Prompts: `source/data/n1_data.json`, a fixed split of databricks-dolly-15k (CC BY-SA 3.0); its SHA-256 is recorded in the file.

## Running

```bash
# Theory checks (seconds to minutes, CPU)
cd theory && python 01_identities.py      # likewise 02_…, 03_…, 05_…, 06_…

# E0–E4 (pilot, then confirmatory)
bash experiments/01_E0-E4_pilot_and_confirmatory_v1.3/run_tdsc_n1.sh pilot
bash experiments/01_E0-E4_pilot_and_confirmatory_v1.3/run_tdsc_n1.sh confirm

# E6–E7
bash experiments/02_E6-E7_SSG_defense_v2.0/run_tdsc_n1_e6.sh e6

# E8 (smoke test without models, then the real run)
bash experiments/03_E8_vLLM_seeded_sampler_v3.1/run_tdsc_n1_e8.sh e8test
bash experiments/03_E8_vLLM_seeded_sampler_v3.1/run_tdsc_n1_e8.sh e8

# Figures
cd figures && python mkfigs.py && python make_arch.py fig/fig_arch.pdf
```

The runners never delete anything: an existing output folder is renamed `_old_<date>`.
`figures/fig/curves.json` and `figures/fig/e6a_retained.json` hold the values plotted in the paper,
taken from the result archives in `results/`.

## Responsible disclosure

The E8 finding concerns software in wide use. It was reported to the vLLM maintainers on 22 December 2026
through their private security-advisory process, together with the remedy described in the paper
(noise derived from a server-keyed pseudorandom function), before this repository was made public. No production service was queried.

## License

Code: MIT (see `LICENSE`). `n1_data.json` is derived from databricks-dolly-15k and keeps its
CC BY-SA 3.0 license. Model weights are not included and remain under their own licenses.

## Citation

```bibtex
@misc{richard2026price,
  title  = {The Price of Shared Randomness: Logit Leakage and an Optimal Defense in {LLM} Speculative Decoding},
  author = {Richard, Befoum Stephane and Xia, Qi and Luo, Jintao and Gao, Jianbin and Xia, Hu and Victor, Kombou and Gavilla, Tsabeng Nguimgo Inesse},
  year   = {2026},
  note   = {Manuscript}
}
```
