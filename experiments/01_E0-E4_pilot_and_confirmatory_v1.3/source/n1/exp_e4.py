"""E4/E5 — attribution: genuine watermarked generation by the target, spoofing by attacker
models that receive the revealed watermark randomness, negatives, detection, perplexity."""
from __future__ import annotations

import copy
import os
import time

import torch

from . import models as M
from . import prf
from . import watermark as W
from .data import split
from .runtime import append_jsonl, read_jsonl


def _wm(ctx, lam: float) -> W.WMConfig:
    k = ctx.cfg["keys"]
    e4 = ctx.cfg["E4"]
    keys = W.Keys(sample=k["sample"], k0=k["wm_k0"], k1=k["wm_k1"], k2=k["wm_k2"], kk=k["wm_kgw"], attacker=k["attacker"])
    return W.WMConfig(h_g=e4["h_g"], h_k=e4["h_k"], gamma=e4["gamma"], delta=e4["delta"], lam=lam, keys=keys,
                      vocab=ctx.vtok("target"))


def _schemes_target(ctx):
    e4 = ctx.cfg["E4"]
    s = [("plain", None), ("kgw", None)] + [("wmg", l) for l in e4["lams"]]
    return s


def _schemes_attacker(ctx):
    e4 = ctx.cfg["E4"]
    return [("plain", None), ("spoof_kgw", None), ("spoof_kgw_claim", None), ("spoof_wmg_claim", 1.0)] + \
           [("spoof_wmg", l) for l in e4["lams"]]


def _rule(ctx, scheme: str, lam, who: str):
    k = ctx.cfg["keys"]
    if scheme == "plain":
        return W.plain_rule(k["sample"] if who == "target" else k["attacker"])
    if scheme == "kgw":
        return W.kgw_rule(_wm(ctx, 1.0), k["sample"])
    if scheme.startswith("spoof_kgw"):
        return W.kgw_rule(_wm(ctx, 1.0), k["attacker"])
    if scheme == "wmg":
        return W.wmg_rule(_wm(ctx, lam))
    if scheme.startswith("spoof_wmg"):
        return W.wmg_spoof_rule(_wm(ctx, lam))
    raise ValueError(scheme)


def _detect_all(ctx, toks: list[int], lam_of_text) -> dict:
    """Detection statistics under every detector configuration (so that negatives are scored
    with every detector used for positives)."""
    out = {"kgw": W.detect_kgw(toks, _wm(ctx, 1.0), device=ctx.device)}
    for l in ctx.cfg["E4"]["lams"]:
        out[f"wmg_{l}"] = W.detect_wmg(toks, _wm(ctx, l))
    return out


def _revealed_count(ctx, toks_full: list[int], start: int, lam: float, h: int) -> int:
    """Number of oracle queries = revealed positions among generated tokens."""
    if lam >= 1.0:
        return len(toks_full) - start
    cfg = _wm(ctx, lam)
    wins = torch.tensor([toks_full[t - h:t] for t in range(start, len(toks_full))], dtype=torch.int64)
    if wins.numel() == 0:
        return 0
    coin = prf.scalar_uniform(prf.seed_from_window(cfg.keys.k0, wins), 0xA5A5)
    return int((coin < lam).sum())


@torch.no_grad()
def _generate_set(ctx, role: str, items, schemes, who: str, out_path: str, claim_ids=None):
    e4, log, dev = ctx.cfg["E4"], ctx.log, ctx.device
    tok = ctx.tok(role)
    vt = ctx.vtok(role)
    model = ctx.model(role)
    stops = M.suppress_ids(tok)
    done = {(r["id"], r["scheme"], str(r["lam"])) for r in read_jsonl(out_path)}
    B = e4["batch"]
    for scheme, lam in schemes:
        todo = [it for it in items if (it["id"], scheme, str(lam)) not in done]
        t0 = time.time()
        for b0 in range(0, len(todo), B):
            batch = todo[b0:b0 + B]
            prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
            forced = [claim_ids] * len(batch) if scheme.endswith("_claim") else None
            gen = M.generate(model, prompts, e4["n_new"], vt, dev, _rule(ctx, scheme, lam, who),
                             seq_ids=[it["id"] for it in batch], suppress=stops, forced=forced,
                             temperature=e4["temperature"])
            ppl_lp = M.token_logprobs(ctx.model("target"), [p + g for p, g in zip(prompts, gen)],
                                      [len(p) for p in prompts], ctx.vtok("target"), dev)
            for it, p, g, lp in zip(batch, prompts, gen, ppl_lp):
                rec = {"id": it["id"], "role": role, "who": who, "scheme": scheme, "lam": lam, "tokens": g,
                       "instruction": it["instruction"],
                       "ppl_target": float(torch.exp(-lp.mean())),
                       "det": _detect_all(ctx, g, lam)}
                if scheme.startswith("spoof_wmg"):
                    rec["oracle_queries"] = _revealed_count(ctx, p + g, len(p), lam if lam is not None else 1.0, e4["h_g"])
                elif scheme.startswith("spoof_kgw"):
                    rec["oracle_queries"] = len(g)
                append_jsonl(out_path, rec)
        log(f"E4[{role}/{scheme}/{lam}] {len(todo)} texts in {time.time() - t0:.0f}s")


@torch.no_grad()
def run_e4(ctx, data, out_dir: str) -> None:
    e4 = ctx.cfg["E4"]
    sp = ctx.cfg["splits"]
    out = os.path.join(out_dir, "E4")
    tok = ctx.tok("target")
    genuine_items = split(data, sp["prompts"], e4["n_genuine"])
    attacker_items = split(data, sp["attacker"], e4["n_attacker"])
    claim_ids = tok.encode(e4["claim"], add_special_tokens=False)
    # genuine (target) texts
    _generate_set(ctx, "target", genuine_items, _schemes_target(ctx), "target", os.path.join(out, "texts_target.jsonl"))
    # spoofing attackers
    for a in e4["attackers"]:
        _generate_set(ctx, a, attacker_items, _schemes_attacker(ctx), "attacker", os.path.join(out, f"texts_{a}.jsonl"), claim_ids)
        ctx.free(a)
    # human negatives (response only, truncated to n_new tokens)
    hpath = os.path.join(out, "texts_human.jsonl")
    if not read_jsonl(hpath):
        T = ctx.model("target")
        hum = split(data, sp["human"], e4["n_human"])
        B = e4["batch"]
        for b0 in range(0, len(hum), B):
            batch = hum[b0:b0 + B]
            prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
            resp = [tok.encode(it["response"], add_special_tokens=False)[: e4["n_new"]] for it in batch]
            lps = M.token_logprobs(T, [p + r for p, r in zip(prompts, resp)], [len(p) for p in prompts], ctx.vtok("target"), ctx.device)
            for it, r, lp in zip(batch, resp, lps):
                append_jsonl(hpath, {"id": it["id"], "role": "human", "who": "human", "scheme": "human", "lam": None,
                                     "instruction": it["instruction"],
                                     "tokens": r, "ppl_target": float(torch.exp(-lp.mean())), "det": _detect_all(ctx, r, None)})
        ctx.log(f"E4[human] {len(hum)} texts")
    # local quality judge (Qwen2.5-7B-Instruct), cf. Jovanovic et al. who require detection AND quality
    if e4.get("judge", True):
        run_judge(ctx, out)


JUDGE_TEMPLATE = ("You are an expert evaluator. Rate the overall quality of the ANSWER to the QUESTION on a scale "
                  "from 1 (very poor) to 9 (excellent), considering fluency, coherence and relevance. "
                  "Reply with a single integer only.\n\nQUESTION:\n{q}\n\nANSWER:\n{a}")


@torch.no_grad()
def run_judge(ctx, out: str) -> None:
    import re
    tok = ctx.tok("target")
    T = ctx.model("target")
    vt = ctx.vtok("target")
    B = ctx.cfg["E4"]["batch"]
    jpath = os.path.join(out, "judge.jsonl")
    done = {(r["file"], r["idx"]) for r in read_jsonl(jpath)}
    digit_ids = {}
    for d in range(1, 10):   # single-token digits only (Qwen splits "10" into "1","0")
        ids = tok.encode(str(d), add_special_tokens=False)
        if len(ids) == 1:
            digit_ids[d] = ids[0]
    for fn in sorted(os.listdir(out)):
        if not (fn.startswith("texts_") and fn.endswith(".jsonl")):
            continue
        recs = read_jsonl(os.path.join(out, fn))
        todo = [(i, r) for i, r in enumerate(recs) if (fn, i) not in done]
        for b0 in range(0, len(todo), B):
            chunk = todo[b0:b0 + B]
            prompts = [M.chat_ids(tok, JUDGE_TEMPLATE.format(q=r.get("instruction", ""), a=tok.decode(r["tokens"], skip_special_tokens=True)))
                       for _, r in chunk]
            lps = M.forward_logprobs(T, [p + [0] for p in prompts], vt, ctx.device, [[len(p)] for p in prompts])
            for (i, r), lp in zip(chunk, lps):
                # expected score over the single-token answers "1".."9" (robust, no free-text parsing)
                ks = torch.tensor(list(digit_ids.keys()), dtype=torch.float64)
                lpk = lp[0, torch.tensor(list(digit_ids.values()), device=lp.device)].double().cpu()
                w = torch.softmax(lpk, 0)
                append_jsonl(jpath, {"file": fn, "idx": i, "scheme": r["scheme"], "lam": r["lam"], "who": r["who"], "role": r["role"],
                                     "judge_expected": float((w * ks).sum()), "judge_argmax": int(ks[int(torch.argmax(w))]),
                                     "judge_mass_on_digits": float(lp[0, torch.tensor(list(digit_ids.values()), device=lp.device)].exp().sum())})
    ctx.log("E4 judge done")
