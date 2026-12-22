"""E3 — confidentiality: extraction of target logits from protocol transcripts (target and
OLMo), DSSD full-reveal rounds, and E3b exact leakage under single-logit perturbations."""
from __future__ import annotations

import math
import os

import torch

from . import coupling as C
from . import extraction as X
from . import models as M
from . import prf
from . import watermark as W
from .data import split
from .runtime import read_jsonl, write_json


def _contexts_from_e1(out_dir: str, n: int):
    recs = read_jsonl(os.path.join(out_dir, "E1", "records.jsonl"))
    recs = sorted(recs, key=lambda r: r["id"])[:n]
    p_red = torch.tensor([r["e3_ctx"]["p_red"] for r in recs], dtype=torch.float64)
    tv1 = torch.tensor([r["e3_ctx"]["tv_d1"] for r in recs], dtype=torch.float64)
    tv2 = torch.tensor([r["e3_ctx"]["tv_d2"] for r in recs], dtype=torch.float64)
    return p_red, tv1, tv2, [r["id"] for r in recs]


@torch.no_grad()
def _contexts_from_olmo(ctx, data, n: int, n_new: int, m: int):
    tok = ctx.tok("olmo")
    vt = ctx.vtok("olmo")
    model = ctx.model("olmo")
    items = split(data, ctx.cfg["splits"]["prompts"], n)
    reds, ids = [], []
    B = ctx.cfg["E3"]["batch"]
    for b0 in range(0, len(items), B):
        batch = items[b0:b0 + B]
        prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
        resp = M.generate(model, prompts, n_new, vt, ctx.device, W.plain_rule(ctx.cfg["keys"]["sample"]),
                          seq_ids=[it["id"] for it in batch], suppress=M.suppress_ids(tok))
        tpos = []
        for it, r in zip(batch, resp):
            s = prf.seed_from_ints(0xE3E3, torch.tensor([it["id"]]))
            tpos.append(int(prf.uniforms(s, 1)[0, 0] * len(r)))
        seqs = [p + r for p, r in zip(prompts, resp)]
        lps = M.forward_logprobs(model, seqs, vt, ctx.device, [[len(p) + t] for p, t in zip(prompts, tpos)])
        for lp in lps:
            red, _ = C.reduce_topm(lp.double().exp(), m)
            reds.append(red[0].cpu())
        ids.extend([it["id"] for it in batch])
        ctx.log(f"E3[olmo] contexts {len(reds)}/{len(items)}")
    return torch.stack(reds), ids


def _e3b(p_red: torch.Tensor, deltas, ranks) -> dict:
    out = {}
    C_ = p_red.shape[0]
    for r in ranks:
        k = torch.full((C_,), r, dtype=torch.long)
        for d in deltas:
            pp = C.single_logit_perturb(p_red, k, d)
            dis = C.gumbel_disagreement(p_red, pp)
            pk = p_red[:, r]
            tv_cf = pk * (1 - pk) * math.expm1(d) / (1 + pk * math.expm1(d))
            h2p = C.hellinger2(p_red, pp)
            out[f"rank{r + 1}_delta{d}"] = {
                "gumbel_leak_median": dis.median().item(),
                "tv_median": tv_cf.median().item(),
                "max_rel_dev_leak_vs_tv": ((dis - tv_cf).abs() / tv_cf.clamp_min(1e-300)).max().item(),
                "private_h2_median": h2p.median().item(),
                "ratio_gumbel_over_private_median": (dis / h2p.clamp_min(1e-300)).median().item(),
            }
    return out


def run_e3(ctx, data, out_dir: str, role: str) -> None:
    cfg, log = ctx.cfg["E3"], ctx.log
    dev = ctx.device
    ck = X.checkpoint_grid(cfg["log2_max"])
    if role == "target":
        p_red, tv1, tv2, ids = _contexts_from_e1(out_dir, cfg["n_contexts"])
    else:
        p_red, ids = _contexts_from_olmo(ctx, data, cfg["n_contexts"], cfg["olmo_n_new"], cfg["m"])
        ctx.free("olmo")
        tv1 = tv2 = None
    log(f"E3[{role}] {p_red.shape[0]} contexts; simulating up to {ck[-1]} rounds")
    res = X.run_extraction(p_red, cfg["K"], ck, cfg["lams"], key=ctx.cfg["keys"]["extraction"], device=dev, chunk=cfg["chunk"])
    summ = X.summarize(res, cfg["eps"], n_gaps=cfg["K_primary"] - 1)          # primary: ranks 2..K_primary
    summ["secondary_all_gaps"] = X.summarize(res, cfg["eps"], n_gaps=None)   # secondary: ranks 2..K
    summ["ratio_bootstrap"] = {str(e): {m: X.bootstrap_ratio(res, e, cfg["K_primary"] - 1, method=m)
                                        for m in ["gumbel"] + [f"partial_{l}" for l in cfg["lams"]]}
                               for e in cfg["eps"]}
    summ["n_contexts"] = int(p_red.shape[0])
    summ["context_ids"] = ids
    summ["entropy_reduced_median"] = float((-(p_red * p_red.clamp_min(1e-300).log()).sum(-1)).median())
    summ["top1_prob_median"] = float(p_red[:, 0].median())
    if tv1 is not None:
        summ["dssd_rounds_to_full_reveal"] = {
            "note": "expected number of drafted tokens until the first rejection (= 1/TV per token), at which DSSD sends the full target distribution",
            "d1_median": float((1 / tv1.clamp_min(1e-12)).median()), "d2_median": float((1 / tv2.clamp_min(1e-12)).median()),
            "d1_frac_le_10": float(((1 / tv1.clamp_min(1e-12)) <= 10).double().mean()),
            "d2_frac_le_10": float(((1 / tv2.clamp_min(1e-12)) <= 10).double().mean())}
    summ["e3b"] = _e3b(p_red, cfg["deltas"], [0, 1, 4])
    # per-context error curves (compact) for figures
    write_json(os.path.join(out_dir, "E3", f"summary_{role}.json"), summ)
    torch.save({k: v for k, v in res.items() if k != "checkpoints"} | {"checkpoints": ck},
               os.path.join(out_dir, "E3", f"raw_{role}.pt"))
    log(f"E3[{role}] slopes {summ['slope']} ratios {summ['ratio_private_over']}")
