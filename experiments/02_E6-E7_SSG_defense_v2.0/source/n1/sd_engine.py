"""End-to-end speculative decoding loop (E1v validation), single sequence, no KV cache.

Protocols
---------
gumbel   : drafter-invariant; drafter and target use the SAME positional public noise
           u_t = PRF_Kc(seq_id, t). Target token y_t = argmax(log p_t + G(u_t)).
private  : drafter-invariant with independent noises (drafter key Kd, target key Kt).
leviathan: drafter samples x ~ q (key Kd) and REPORTS q(x); target accepts with prob
           min(1, p(x)/q_reported(x)) (uniform from Kt), else resamples (p - q)_+.
lying    : leviathan, but the drafter proposes the witness tokens and reports q = 1e-30.
none     : no drafter, target alone with public noise (reference for invariance).
"""
from __future__ import annotations

import torch

from . import prf
from .models import forward_logprobs


def _u(key: int, sid: int, t: int, V: int, salt: int = 0) -> torch.Tensor:
    s = prf.seed_from_ints(key ^ salt, torch.tensor([sid]), torch.tensor([t]))
    return prf.uniforms(s, V)[0]


def _g(u):
    return -torch.log(-torch.log(u))


@torch.no_grad()
def run_sd(target, drafter, prompt: list[int], n_new: int, gamma: int, protocol: str, vtok: int, device: str,
           sid: int, keys: dict, suppress: list[int], witness: list[int] | None = None, q_lie: float = 1e-30) -> dict:
    seq = list(prompt)
    P0 = len(prompt)
    rounds = 0
    accepted_total = 0
    proposed_total = 0
    injected = 0
    sup = torch.tensor(suppress, dtype=torch.long)

    def lp_of(model, s, positions):
        lp = forward_logprobs(model, [s], vtok, device, positions=[positions])[0].double().cpu()
        if sup.numel():
            lp[:, sup] = float("-inf")
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        return lp

    while len(seq) - P0 < n_new:
        t0 = len(seq) - P0
        gam = max(gamma, len(witness)) if (protocol == "lying" and witness is not None and t0 == 0) else gamma
        g = min(gam, n_new - t0) if protocol != "none" else 0
        drafts, qrep = [], []
        cur = list(seq)
        for j in range(g):
            t = t0 + j
            if protocol == "lying" and witness is not None and t < len(witness):
                x = witness[t]
                drafts.append(x); qrep.append(q_lie); cur.append(x)
                continue
            lq = lp_of(drafter, cur, [len(cur)])[0]
            if protocol == "gumbel":
                x = int(torch.argmax(lq + _g(_u(keys["c"], sid, t, vtok))))
            else:
                x = int(torch.argmax(lq + _g(_u(keys["d"], sid, t, vtok))))
            drafts.append(x); qrep.append(float(lq[x].exp())); cur.append(x)
        # target scores prefix + drafts at g+1 positions
        lp = lp_of(target, seq + drafts, list(range(len(seq), len(seq) + g + 1)))
        rounds += 1
        proposed_total += g
        out = []
        for j in range(g + 1):
            t = t0 + j
            p = lp[j].exp()
            if protocol in ("gumbel", "none"):
                y = int(torch.argmax(lp[j] + _g(_u(keys["c"], sid, t, vtok))))
                if j < g and y == drafts[j]:
                    out.append(y); continue
                out.append(y); break
            if protocol == "private":
                y = int(torch.argmax(lp[j] + _g(_u(keys["t"], sid, t, vtok))))
                if j < g and y == drafts[j]:
                    out.append(y); continue
                out.append(y); break
            # leviathan / lying
            if j == g:
                y = int(torch.argmax(lp[j] + _g(_u(keys["t"], sid, t, vtok, salt=0x77))))
                out.append(y); break
            x = drafts[j]
            a = float(_u(keys["t"], sid, t, 1, salt=0x55)[0])
            if a <= min(1.0, float(p[x]) / max(qrep[j], 1e-300)):
                out.append(x)
                if protocol == "lying" and witness is not None and t < len(witness):
                    injected += 1
                continue
            # residual (p - q)_+ ; q of the drafter = its true distribution for honest drafts.
            if protocol == "lying" and witness is not None and t < len(witness):
                resid = p.clone(); resid[x] = max(0.0, float(p[x]) - qrep[j])
            else:
                lq = lp_of(drafter, seq + out, [len(seq) + len(out)])[0].exp()
                resid = (p - lq).clamp_min(0.0)
            resid = resid / resid.sum()
            y = int(torch.argmax(torch.log(resid.clamp_min(1e-300)) + _g(_u(keys["t"], sid, t, vtok, salt=0x99))))
            out.append(y); break
        n_acc = len(out) - 1 if len(out) <= g else g
        accepted_total += n_acc
        seq.extend(out)
    gen = seq[P0:P0 + n_new]
    return {"tokens": gen, "rounds": rounds, "accepted": accepted_total, "proposed": proposed_total,
            "tokens_per_call": len(gen) / max(rounds, 1), "injected": injected,
            "witness_ok": (witness is not None and gen[:min(len(witness), n_new)] == list(witness)[:min(len(witness), n_new)])}
