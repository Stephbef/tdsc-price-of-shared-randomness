"""E1 (exact acceptance of each verification protocol on real trajectories) and
E1v (end-to-end validation of the speculative-decoding engine)."""
from __future__ import annotations

import os
import time

import torch

from . import coupling as C
from . import models as M
from . import prf
from . import sd_engine
from . import watermark as W
from .data import split
from .runtime import append_jsonl, read_jsonl, write_json


def _ctx_position(pid: int, n_new: int) -> int:
    s = prf.seed_from_ints(0xE3E3, torch.tensor([pid]))
    return int(prf.uniforms(s, 1)[0, 0] * n_new)


@torch.no_grad()
def run_e1(ctx, data, out_dir: str) -> None:
    cfg, log, dev = ctx.cfg["E1"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    items = split(data, ctx.cfg["splits"]["prompts"], cfg["n_prompts"])
    tok = ctx.tok("target")
    vt = ctx.vtok("target")
    T, D1, D2 = ctx.model("target"), ctx.model("d1"), ctx.model("d2")
    stops = M.suppress_ids(tok)
    rec_path = os.path.join(out_dir, "E1", "records.jsonl")
    done = {r["id"] for r in read_jsonl(rec_path)}
    B = cfg["batch"]
    m = ctx.cfg["E3"]["m"]
    lams = cfg["lams"]
    t0 = time.time()
    for b0 in range(0, len(items), B):
        batch = [it for it in items[b0:b0 + B] if it["id"] not in done]
        if not batch:
            continue
        prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
        resp = M.generate(T, prompts, cfg["n_new"], vt, dev, W.plain_rule(keys["sample"]),
                          seq_ids=[it["id"] for it in batch], suppress=stops)
        seqs = [p + r for p, r in zip(prompts, resp)]
        pos = [list(range(len(p), len(p) + len(r))) for p, r in zip(prompts, resp)]
        lpT = M.forward_logprobs(T, seqs, vt, dev, pos)
        lp1 = M.forward_logprobs(D1, seqs, vt, dev, pos)
        lp2 = M.forward_logprobs(D2, seqs, vt, dev, pos)
        for i, it in enumerate(batch):
            p = lpT[i].double().exp()
            rec = {"id": it["id"], "prompt_len": len(prompts[i]), "response": resp[i]}
            ent = -(p * lpT[i].double().clamp_min(-1e30)).nan_to_num(0.0).sum(-1)
            rec["entropy_mean"] = float(ent.mean())
            for name, lq in (("d1", lp1[i]), ("d2", lp2[i])):
                q = lq.double().exp()
                sens = {}
                for tau in cfg.get("tau_sensitivity", []):
                    pt = torch.softmax(lpT[i].double() / tau, -1)
                    qt = torch.softmax(lq.double() / tau, -1)
                    sens[str(tau)] = {"alpha_sd": C.leviathan_acceptance(pt, qt).mean().item(),
                                      "alpha_g": C.gumbel_agreement(pt, qt).mean().item(),
                                      "alpha_p": C.overlap(pt, qt).mean().item()}
                a_sd = C.leviathan_acceptance(p, q)
                a_g = C.gumbel_agreement(p, q)
                a_p = C.overlap(p, q)
                bav = C.bavarian_lower(p, q)
                rec[name] = {
                    "alpha_sd": a_sd.mean().item(), "alpha_g": a_g.mean().item(), "alpha_p": a_p.mean().item(),
                    "alpha_lam": {str(l): (l * a_g + (1 - l) * a_p).mean().item() for l in lams},
                    "viol_bavarian": int((a_g < bav - 1e-9).sum()), "viol_sd_ge_g": int((a_sd < a_g - 1e-9).sum()),
                    "tau_sensitivity": sens,
                    "pos_alpha_sd": [round(x, 6) for x in a_sd.tolist()],
                    "pos_alpha_g": [round(x, 6) for x in a_g.tolist()],
                    "pos_alpha_p": [round(x, 6) for x in a_p.tolist()],
                }
            # E3 context (one position per prompt, PRF-chosen)
            t = _ctx_position(it["id"], len(resp[i]))
            red, idx = C.reduce_topm(p[t:t + 1], m)
            rec["e3_ctx"] = {"t": t, "p_red": red[0].tolist(), "top_idx": idx[0].tolist(),
                             "tv_d1": C.tv(p[t], lp1[i][t].double().exp()).item(),
                             "tv_d2": C.tv(p[t], lp2[i][t].double().exp()).item()}
            append_jsonl(rec_path, rec)
        del lpT, lp1, lp2
        log(f"E1 {min(b0 + B, len(items))}/{len(items)} prompts, {time.time() - t0:.0f}s")


@torch.no_grad()
def run_e1v(ctx, data, out_dir: str) -> None:
    cfg, log, dev = ctx.cfg["E1v"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    items = split(data, "test", cfg["n_prompts"])
    tok = ctx.tok("target")
    vt = ctx.vtok("target")
    T = ctx.model("target")
    stops = M.suppress_ids(tok)
    wtext = ctx.cfg["E2"]["witnesses"][0].lstrip()
    witness = tok.encode(wtext, add_special_tokens=False)
    sdk = {"c": keys["coupling"], "d": keys["drafter"], "t": keys["target_verif"]}
    out_path = os.path.join(out_dir, "E1v", "records.jsonl")
    done = {(r["id"], r["protocol"], r["drafter"]) for r in read_jsonl(out_path)}
    for it in items:
        prompt = M.chat_ids(tok, it["instruction"])
        runs = [("none", None)] + [(pr, d) for d in ("d1", "d2") for pr in ("gumbel", "private", "leviathan", "lying")]
        for proto, drole in runs:
            if (it["id"], proto, str(drole)) in done:
                continue
            dm = ctx.model(drole) if drole else None
            r = sd_engine.run_sd(T, dm, prompt, cfg["n_new"], cfg["gamma"], proto, vt, dev, it["id"], sdk, stops,
                                 witness=witness if proto == "lying" else None,
                                 q_lie=float(ctx.cfg["E2"]["q_lie"]["fp32"]))
            r.update({"id": it["id"], "protocol": proto, "drafter": str(drole)})
            append_jsonl(out_path, r)
        log(f"E1v prompt {it['id']} done")
    # invariance summary
    recs = read_jsonl(out_path)
    by = {}
    for r in recs:
        by.setdefault(r["id"], {})[(r["protocol"], r["drafter"])] = r["tokens"]
    agree, n = 0, 0
    first_div = []
    for pid, d in by.items():
        ref = d.get(("none", "None"))
        for dr in ("d1", "d2"):
            g = d.get(("gumbel", dr))
            if ref is None or g is None:
                continue
            same = [a == b for a, b in zip(ref, g)]
            agree += sum(same); n += len(same)
            first_div.append(next((i for i, s in enumerate(same) if not s), None))
    write_json(os.path.join(out_dir, "E1v", "summary.json"),
               {"gumbel_vs_none_token_agreement": agree / max(n, 1), "first_divergence": first_div,
                "n_sequences": len(first_div)})
