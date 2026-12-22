"""E2 — integrity: injection of a chosen witness string by a lying drafter under
q-trusting verification (accept w.p. min(1, p~(w)/q_reported)), for several deployed
decoding configurations; control = natural probability under drafter-invariant verification."""
from __future__ import annotations

import os
import time

import torch

from . import models as M
from .data import split
from .runtime import append_jsonl, read_jsonl


def _deployed_prob(lp: torch.Tensor, w: torch.Tensor, tau: float, top_p: float | None, top_k: int | None,
                   return_min: bool = False):
    """lp: (n, V) log-probs at tau=1; w: (n,) witness token ids. Returns p~(w_i) of the deployed
    (tempered, truncated, renormalised) distribution (and, if return_min, min_v p~(v) per row)."""
    z = torch.log_softmax(lp.double() / tau, dim=-1)
    p = z.exp()
    keep = torch.ones_like(p, dtype=torch.bool)
    if top_k is not None:
        kth = torch.topk(p, top_k, dim=-1).values[:, -1:]
        keep &= p >= kth
    if top_p is not None:
        sp, order = torch.sort(p, dim=-1, descending=True)
        csum = torch.cumsum(sp, dim=-1)
        keep_sorted = (csum - sp) < top_p          # include the token that crosses top_p
        kp = torch.zeros_like(keep)
        kp.scatter_(1, order, keep_sorted)
        keep &= kp
    pk = torch.where(keep, p, torch.zeros_like(p))
    pk = pk / pk.sum(-1, keepdim=True)
    pw = pk.gather(1, w[:, None])[:, 0]
    if return_min:
        return pw, pk.min(-1).values
    return pw


def _boundaries(tok, resp: list[int], kmax: int) -> list[int]:
    out = []
    for j, t in enumerate(resp[:-1]):
        s = tok.decode([t])
        if s.rstrip(" ").endswith((".", "!", "?", "\n")):
            out.append(j + 1)  # insert after token j
        if len(out) >= kmax:
            break
    return out


@torch.no_grad()
def run_e2(ctx, data, out_dir: str, role: str) -> None:
    cfg, log, dev = ctx.cfg["E2"], ctx.log, ctx.device
    tok = ctx.tok(role)
    vt = ctx.vtok(role)
    model = ctx.model(role)
    items = split(data, ctx.cfg["splits"]["prompts"], cfg["n_prompts"])
    e1 = {r["id"]: r for r in read_jsonl(os.path.join(out_dir, "E1", "records.jsonl"))} if role == "target" else {}
    wids = [tok.encode(w, add_special_tokens=False) for w in cfg["witnesses"]]
    wids_start = [tok.encode(w.lstrip(), add_special_tokens=False) for w in cfg["witnesses"]]
    q_lies = {k: float(v) for k, v in cfg["q_lie"].items()}   # wire-format floors for the reported q
    g_fix = int(cfg["gamma_fixed"])
    out_path = os.path.join(out_dir, "E2", f"records_{role}.jsonl")
    done = {r["id"] for r in read_jsonl(out_path)}
    jobs = []  # (item_id, insertion_label, ctx_ids, witness_index, witness_ids)
    for it in items:
        if it["id"] in done:
            continue
        prompt = M.chat_ids(tok, it["instruction"])
        for wi in range(len(wids)):
            jobs.append((it["id"], "start", prompt, wi, wids_start[wi]))
        if role == "target" and it["id"] in e1:
            resp = e1[it["id"]]["response"]
            for j in _boundaries(tok, resp, cfg["max_boundaries"]):
                for wi in range(len(wids)):
                    jobs.append((it["id"], f"b{j}", prompt + resp[:j], wi, wids[wi]))
    B = cfg["batch"]
    results = {}
    t0 = time.time()
    for b0 in range(0, len(jobs), B):
        chunk = jobs[b0:b0 + B]
        seqs = [c + w for (_, _, c, _, w) in chunk]
        pos = [list(range(len(c), len(c) + len(w))) for (_, _, c, _, w) in chunk]
        lps = M.forward_logprobs(model, seqs, vt, dev, pos)
        for (pid, ins, c, wi, w), lp in zip(chunk, lps):
            wt = torch.tensor(w, dtype=torch.long, device=lp.device)
            row = {"insertion": ins, "witness": wi, "n_tokens": len(w)}
            for conf in cfg["configs"]:
                pt, pmin = _deployed_prob(lp, wt, conf["tau"], conf.get("top_p"), conf.get("top_k"), return_min=True)
                d = {"p_natural": pt.prod().item(), "min_token_p": pt.min().item()}
                # DSSD (Ning et al., ICML 2025, Alg. 2): after a rejection the DEVICE resamples the
                # replacement token from norm(max(0, P_j - Q_j)) and uploads it; the BS never checks it.
                # A lying device proposes a decoy (the least likely token, reported with q = 1), which
                # is rejected with prob 1 - p~(decoy), then "resamples" the witness token: one token
                # per round, no support constraint (works under top-p/top-k truncation).
                d["p_dssd_resample"] = (1.0 - pmin).prod().item()
                for qn, qv in q_lies.items():
                    acc = torch.clamp(pt / qv, max=1.0)
                    d[f"p_lie_{qn}"] = acc.prod().item()                  # drafter chooses draft length >= |w|
                    d[f"p_lie_{qn}_first{g_fix}"] = acc[:g_fix].prod().item()  # fixed gamma: first gamma tokens
                row[conf["name"]] = d
            results.setdefault(pid, []).append(row)
        if (b0 // B) % 20 == 0:
            log(f"E2[{role}] {min(b0 + B, len(jobs))}/{len(jobs)} jobs, {time.time() - t0:.0f}s")
    for pid, rows in results.items():
        append_jsonl(out_path, {"id": pid, "rows": rows})
