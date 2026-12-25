"""E13 tasks (pre-registered in PREREGISTRATION_E13.md).

An *arm* fixes the target, the drafters, the temperature, the truncation (top-p), the numerical precision, the prices
and the prompts. Tasks of an arm, in order:
  <arm>.gen        the target writes the committed texts (calibration and test prompts)
  <arm>.cal        maximum-likelihood calibration of each drafter's score, per sharing rule
  <arm>.one        exact one-token statistics, per-position Gini index, exchange-rate identity on real pairs of models
  <arm>.tree.<d>   exact top-N draft trees of drafter d at every position, every rule
  <arm>.std.<d>    reference that trusts the drafter: standard accept/reject test on a sampled chain (not robust)
Other tasks:
  TIM              component times on this hardware, for the throughput model
  X12              second family, price side: the E6b extraction-cost simulation, unchanged, on OLMo-2 contexts
"""
from __future__ import annotations

import copy
import math
import os
import time

import torch

from . import e9_core as C
from . import models as M
from . import prf
from .data import split
from .runtime import append_jsonl, read_json, read_jsonl, write_json

NEG = float("-inf")


def arm_of(cfg: dict, name: str) -> dict:
    """Arm `name`, completed from its source arm when it has one (`src`: same texts, same noise, same calibration)."""
    arms = cfg["E13"]["arms"]
    A = dict(arms[name])
    if "src" in A:
        A = {**arms[A["src"]], **A}
    A["name"] = name
    A["src"] = A.get("src", name)
    return A


def setup(ctx, A):
    tok = ctx.tok(A["target"])
    vt = ctx.vtok(A["target"])
    sup = set(M.suppress_ids(tok))
    allowed = torch.tensor([i for i in range(vt) if i not in sup], dtype=torch.long, device=ctx.device)
    inv = torch.full((vt,), -1, dtype=torch.long, device=ctx.device)
    inv[allowed] = torch.arange(len(allowed), device=ctx.device)
    return tok, vt, allowed, inv


def adir(out: str, A) -> str:
    return os.path.join(out, "E13", A if isinstance(A, str) else A["name"])


def items(data, A, part):
    name, a, b = A[part]
    its = split(data, name)[a:b]
    return its[: A["n_test"]] if part == "test" and A.get("n_test") else its


def load_texts(out, data, A, part) -> list[dict]:
    want = [int(it["id"]) for it in items(data, A, part)]
    got = {r["id"]: r for r in read_jsonl(os.path.join(adir(out, A["src"]), f"texts_{part}.jsonl"))}
    missing = [i for i in want if i not in got]
    if missing:
        raise RuntimeError(f"{len(missing)} committed texts missing for arm {A['name']} ({part}): run {A['src']}.gen first")
    return [got[i] for i in want]


def arm_rules(A) -> list[str]:
    names = C.rule_names(A["alphas"])
    rules = A.get("rules") or names
    assert all(r in names for r in rules), f"unknown rule in arm {A['name']}"
    return list(rules)


def check_wy(W: torch.Tensor, y: torch.Tensor, rec: dict, pos=None) -> None:
    """The regenerated noise at the committed tokens must equal, bit for bit, the values stored when the text was written."""
    got = W.gather(-1, y[:, None])[:, 0].cpu()
    ref = torch.tensor(rec["wy"], dtype=torch.float32)
    ref = ref if pos is None else ref[pos]
    if not torch.equal(got, ref[: got.shape[0]]):
        raise AssertionError(f"noise of text {rec['id']} is not reproduced exactly (max diff {float((got - ref[: got.shape[0]]).abs().max())})")


def nucleus(lp: torch.Tensor, top_p) -> torch.Tensor:
    """Top-p truncation of log-probabilities: the smallest set of most likely tokens whose mass reaches top_p is kept
    and renormalised; the other tokens get -inf. top_p None or >= 1: unchanged."""
    if top_p is None or top_p >= 1.0:
        return lp
    s, idx = lp.sort(-1, descending=True)
    ps = s.exp()
    keep = (ps.cumsum(-1) - ps) < top_p
    s = torch.where(keep, s, torch.full_like(s, NEG))
    s = s - torch.logsumexp(s, -1, keepdim=True)
    return torch.empty_like(lp).scatter_(-1, idx, s)


def _seed(key: int, *ints: int) -> int:
    s = prf.seed_from_ints(key, *[torch.tensor([int(i)]) for i in ints])
    return int(s[0]) & ((1 << 62) - 1)


# =========================================================================== gen
@torch.no_grad()
def run_gen(ctx, data, out, A) -> None:
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    temp, code, top_p = float(A["temp"]), int(A["code"]), A.get("top_p")
    tok, vt, allowed, _ = setup(ctx, A)
    Vp = len(allowed)
    T = ctx.model(A["target"])
    stops = M.suppress_ids(tok)
    alphas, n_new, B = A["alphas"], e["n_new"], e["gen_batch"]
    os.makedirs(adir(out, A), exist_ok=True)
    for part in ("cal", "test"):
        its = items(data, A, part)
        path = os.path.join(adir(out, A), f"texts_{part}.jsonl")
        done = {r["id"] for r in read_jsonl(path)}
        t0 = time.time()
        for b0 in range(0, len(its), B):
            batch = [it for it in its[b0:b0 + B] if int(it["id"]) not in done]
            if not batch:
                continue
            prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
            tids = [int(it["id"]) for it in batch]
            state, wy = {"W": None}, []

            def rule(lp, full, sid, step, tids=tids, state=state, wy=wy):
                blk, off = divmod(step, C.BLK)
                if off == 0:
                    state["W"] = torch.stack([C.noise_block(key, code, i, blk, alphas, Vp, dev)[1] for i in tids])
                Wt = state["W"][:, off]
                j = (nucleus(lp[:, allowed], top_p) + Wt).argmax(-1)
                wy.append(Wt.gather(1, j[:, None])[:, 0].cpu())
                return allowed[j]

            gen = M.generate(T, prompts, n_new, vt, dev, rule, seq_ids=tids, suppress=stops, temperature=temp)
            wyt = torch.stack(wy, 1)
            for i in range(len(batch)):
                append_jsonl(path, {"id": tids[i], "prompt": prompts[i], "gen": gen[i], "wy": wyt[i].tolist()})
                done.add(tids[i])
            log(f"{A['name']}.gen {part}: {len(done)}/{len(its)} texts, {time.time() - t0:.0f}s")


# =========================================================================== cal
@torch.no_grad()
def run_cal(ctx, data, out, A) -> None:
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    temp, code = float(A["temp"]), int(A["code"])
    _, _, allowed, inv = setup(ctx, A)
    Vp = len(allowed)
    alphas, n_new = A["alphas"], e["n_new"]
    names = C.rule_names(alphas)
    recs = load_texts(out, data, A, "cal")
    blocks = [b for b in e["cal_blocks"] if (b + 1) * C.BLK <= n_new]
    pos = torch.tensor([b * C.BLK + i for b in blocks for i in range(C.BLK)], device=dev)
    npos = int(pos.shape[0])
    # filled in place: with six prices, lists and their concatenation would hold twice 27 GB at the real vocabulary size
    noise = {r: torch.empty((len(recs) * npos, Vp), dtype=torch.float32, device=dev) for r in names[1:]}
    ys = []
    for i, r in enumerate(recs):
        nz = C.text_noise(key, code, r["id"], alphas, Vp, dev, n_new, blocks=blocks)
        yy = inv[torch.tensor(r["gen"], device=dev)][pos]
        check_wy(nz["full"], yy, r, pos.cpu())
        for k in noise:
            noise[k][i * npos:(i + 1) * npos] = nz[k]
        ys.append(yy)
        del nz
    y = torch.cat(ys)
    res = {"positions": int(y.shape[0]), "blocks": blocks}
    B = e["one_batch"]
    for d in A["drafters"]:
        model = ctx.model(d)
        lq = []
        for b0 in range(0, len(recs), B):
            rb = recs[b0:b0 + B]
            lq.append(C.tf_logprobs(model, [r["prompt"] for r in rb], [r["gen"] for r in rb], allowed, temp, dev)[:, pos].reshape(-1, Vp))
        lq = torch.cat(lq)
        res[d] = {}
        for r in names:
            u, w, ll, it = C.fit_uw(lq, noise.get(r), y)
            res[d][r] = {"u": u, "w": w, "loglik": ll, "iterations": it}
            log(f"{A['name']}.cal {d} {r}: u={u:.4f} w={w:.4f} mean log-likelihood {ll:.4f} ({it} iterations)")
        del lq
        ctx.free(d)
    write_json(os.path.join(adir(out, A), "calib.json"), res)


def load_calib(out, A, names) -> dict:
    if A.get("ideal_scores"):
        # ideal drafter (the target itself): its best score is known in closed form, nothing is fitted.
        # nothing shared: ln p; SSG: ln P_S = (ln p + pub) / alpha + const; everything shared: the committed token itself.
        sc = {r: (1.0, 0.0) if r == "none" else (float(A["ideal_scores"]),) * 2 if r == "full" else (1.0 / float(r[3:]),) * 2 for r in names}
        return {d: dict(sc) for d in A["drafters"]}
    c = read_json(os.path.join(adir(out, A["src"]), "calib.json"))
    return {d: {r: (c[d][r]["u"], c[d][r]["w"]) for r in names} for d in A["drafters"]}


# =========================================================================== one-token statistics
@torch.no_grad()
def one_step13(lp: torch.Tensor, lqs: dict, noise: dict, alphas, calib: dict, y: torch.Tensor, ks, with_kl: bool):
    """Exact one-token statistics, per text (mean over positions), and the Gini index of every position.
    lp (B, n, Vp) target log-probabilities, possibly truncated (-inf outside the nucleus); lqs {drafter: (B, n, Vp)},
    never truncated; noise {rule: (B, n, Vp) or None}; calib {drafter: {rule: (u, w)}}; y (B, n).
    with_kl: also the divergences of the exchange-rate identity, D(P || Q) and E-over-noise D(P_S || Q_S), per drafter."""
    kmax = max(ks)
    names = C.rule_names(alphas)
    out = {}

    def put(name, v):
        out[name] = v.double().mean(-1)

    def topk_mass(score, mass):
        return mass.gather(-1, score.topk(kmax, -1).indices).cumsum(-1)

    P = lp.exp()
    safe = lp.clamp_min(-1e30)                                   # P = 0 exactly where lp = -inf: 0 * (-1e30) = 0
    gini = 1 - (P * P).sum(-1)
    put("max_p", P.max(-1).values)
    put("gini", gini)
    put("entropy", -(P * safe).sum(-1))
    put("support", (P > 0).float().sum(-1))
    put("tf_match", ((lp + noise["full"]).argmax(-1) == y).float())
    ideal = topk_mass(lp, P)
    for k in ks:
        put(f"ideal|none|k{k}", ideal[..., k - 1])
    for d, lq in lqs.items():
        Q = lq.exp()
        put(f"{d}|private_random", (P * Q).sum(-1))
        put(f"{d}|standard", torch.minimum(P, Q).sum(-1))
        cm = topk_mass(calib[d]["none"][0] * lq, P)
        for k in ks:
            put(f"{d}|none|k{k}", cm[..., k - 1])
        if with_kl:
            put(f"kl|{d}", (P * (safe - lq)).sum(-1))
        del Q
    for j, a in enumerate(alphas):
        r = names[1 + j]
        pub = noise[r]
        lps = torch.log_softmax((lp + pub) / a, -1)
        PS = lps.exp()
        safes = lps.clamp_min(-1e30)
        put(f"entropy|{r}", -(PS * safes).sum(-1))
        put(f"self_agreement|{r}", (PS * PS).sum(-1))
        ideal = topk_mass(lps, PS)
        for k in ks:
            put(f"ideal|{r}|k{k}", ideal[..., k - 1])
        for d, lq in lqs.items():
            u, w = calib[d][r]
            cm = topk_mass(u * lq + w * pub, PS)
            for k in ks:
                put(f"{d}|{r}|k{k}", cm[..., k - 1])
            if with_kl:
                lqs_ = torch.log_softmax((lq + pub) / a, -1)
                put(f"kl|{d}|{r}", (PS * (safes - lqs_)).sum(-1))
                del lqs_
        del lps, PS, safes
    W = noise["full"]
    for d, lq in lqs.items():
        u, w = calib[d]["full"]
        idx = (u * lq + w * W).topk(kmax, -1).indices
        hit = (idx == y[..., None]).float().cumsum(-1)
        for k in ks:
            put(f"{d}|full|k{k}", hit[..., k - 1])
    return out, gini


@torch.no_grad()
def run_one(ctx, data, out, A) -> None:
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    temp, code, top_p = float(A["temp"]), int(A["code"]), A.get("top_p")
    _, _, allowed, inv = setup(ctx, A)
    Vp = len(allowed)
    alphas, n_new, B = A["alphas"], e["n_new"], A.get("one_batch", e["one_batch"])
    names = C.rule_names(alphas)
    calib = load_calib(out, A, names)
    recs = load_texts(out, data, A, "test")
    path = os.path.join(adir(out, A), "one.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    T = ctx.model(A["target"])
    D = {d: ctx.model(d) for d in A["drafters"]}
    with_kl = top_p is None or top_p >= 1.0
    t0 = time.time()
    for b0 in range(0, len(recs), B):
        rb = [r for r in recs[b0:b0 + B] if r["id"] not in done]
        if not rb:
            continue
        Pp, G = [r["prompt"] for r in rb], [r["gen"] for r in rb]
        lp = nucleus(C.tf_logprobs(T, Pp, G, allowed, temp, dev), top_p)
        lqs = {d: C.tf_logprobs(m, Pp, G, allowed, temp, dev) for d, m in D.items()}
        nz = [C.text_noise(key, code, r["id"], alphas, Vp, dev, n_new) for r in rb]
        noise = {k: (None if k == "none" else torch.stack([z[k] for z in nz])) for k in names}
        del nz
        y = torch.stack([inv[torch.tensor(g, device=dev)] for g in G])
        for i, r in enumerate(rb):
            check_wy(noise["full"][i], y[i], r)
        o, gini = one_step13(lp, lqs, noise, alphas, calib, y, e["ks"], with_kl)
        for i, r in enumerate(rb):
            append_jsonl(path, {"id": r["id"], **{k: float(v[i]) for k, v in o.items()}, "gini_pos": [round(float(x), 5) for x in gini[i].tolist()]})
            done.add(r["id"])
        del lp, lqs, noise, o, gini
        log(f"{A['name']}.one: {len(done)}/{len(recs)} texts, {time.time() - t0:.0f}s")


# =========================================================================== trees
def _is_oom(e: Exception) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@torch.no_grad()
def _tree_batch(model, rb, e, A, key, allowed, inv, calib_d, dev):
    alphas, n_new, nmax, Qr = A["alphas"], e["n_new"], e["nmax"], e["q_per_row"]
    temp, code = float(A["temp"]), int(A["code"])
    names = arm_rules(A)
    Vp = len(allowed)
    NT, rpt = len(rb), n_new // Qr
    ids, am = C.pad_right([r["prompt"] + r["gen"] for r in rb], dev)
    plen = torch.tensor([len(r["prompt"]) for r in rb], device=dev)
    y = torch.stack([inv[torch.tensor(r["gen"], device=dev)] for r in rb])
    nz = [C.text_noise(key, code, r["id"], alphas, Vp, dev, n_new + nmax) for r in rb]
    for i, r in enumerate(rb):
        check_wy(nz[i]["full"][:n_new], y[i], r)
    row_text = torch.arange(NT, device=dev).repeat_interleave(rpt)
    starts = (torch.arange(rpt, device=dev)[:, None] * Qr + torch.arange(Qr, device=dev)[None, :]).repeat(NT, 1)
    ids_r, am_r, plen_r = ids[row_text], am[row_text], plen[row_text]
    out = torch.zeros((NT, len(names), n_new, len(e["sizes"])), dtype=torch.uint8)
    for ri, r in enumerate(names):
        pub = None if r == "none" else torch.stack([z[r] for z in nz])
        u, w = calib_d[r]
        m = C.build_trees(model, ids_r, am_r, plen_r, starts, y, pub, row_text, u, w, temp, allowed, nmax, e["sizes"])
        out[:, ri] = m.reshape(NT, n_new, -1).cpu()
        del pub, m
    return out


@torch.no_grad()
def run_tree(ctx, data, out, A, d) -> None:
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    _, _, allowed, inv = setup(ctx, A)
    n_new, Qr = e["n_new"], e["q_per_row"]
    if n_new % Qr or n_new % C.BLK:
        raise ValueError("n_new must be a multiple of q_per_row and of the noise block size")
    names = arm_rules(A)
    calib = load_calib(out, A, names)[d]
    recs = load_texts(out, data, A, "test")
    pdir = os.path.join(adir(out, A), f"tree_{d}")
    os.makedirs(pdir, exist_ok=True)
    parts = {}
    for fn in sorted(os.listdir(pdir)):
        if fn.endswith(".pt"):
            p = torch.load(os.path.join(pdir, fn))
            for i, tid in enumerate(p["ids"]):
                parts[tid] = p["m"][i]
    model = ctx.model(d)
    ntb = max(1, e["tree_rows"] // (n_new // Qr))
    todo = [r for r in recs if r["id"] not in parts]
    t0, n0 = time.time(), len(parts)
    log(f"{A['name']}.tree.{d}: {len(todo)} texts to do ({len(parts)} already done), {ntb} texts per batch, {len(names)} rules")
    while todo:
        rb = todo[:ntb]
        try:
            m = _tree_batch(model, rb, e, A, key, allowed, inv, calib, dev)
        except Exception as ex:  # GPU memory: halve the batch and go on
            if not _is_oom(ex) or ntb == 1:
                raise
            ntb = max(1, ntb // 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f"{A['name']}.tree.{d}: out of GPU memory, batch reduced to {ntb} texts")
            continue
        fn = os.path.join(pdir, f"part_{rb[0]['id']}_{len(rb)}.pt")
        torch.save({"ids": [r["id"] for r in rb], "m": m}, fn + ".tmp")
        os.replace(fn + ".tmp", fn)
        for i, r in enumerate(rb):
            parts[r["id"]] = m[i]
        todo = todo[len(rb):]
        el = time.time() - t0
        rate = el / max(1, len(parts) - n0)
        log(f"{A['name']}.tree.{d}: {len(parts)}/{len(recs)} texts, {el / 60:.1f} min elapsed, {rate:.1f} s per text, "
            f"about {rate * len(todo) / 60:.1f} min left")
    torch.save({"ids": [r["id"] for r in recs], "m": torch.stack([parts[r["id"]] for r in recs]), "rules": names,
                "sizes": e["sizes"], "n_new": n_new, "seconds": time.time() - t0},
               os.path.join(adir(out, A), f"tree_{d}.pt"))


# =========================================================================== reference that trusts the drafter
def std_expected(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
    """Expected number of accepted draft tokens of the standard test, for chain lengths 1..gamma, given the chain.
    lp, lq (rows, gamma): log-probabilities of the drafted tokens under the target and under the drafter.
    Token i is accepted with probability min(1, p_i/q_i) if all earlier ones were: E = sum_k prod_{i<=k} min(1, p_i/q_i)."""
    beta = torch.exp(torch.clamp(lp.double() - lq.double(), max=0.0))
    return beta.cumprod(1).cumsum(1)


@torch.no_grad()
def run_std(ctx, data, out, A, d) -> None:
    """Reference that trusts the drafter (NOT robust): standard speculative sampling on a chain. The drafter samples
    gamma tokens from its own law q; the target accepts token i with probability min(1, p_i/q_i) and stops at the first
    rejection. No acceptance coin is drawn: the expectation given the chain is exact (std_expected). The round starts
    are every `every` positions of the committed text, up to n_new - gamma - every, so that no round meets the end."""
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    sc = e["std"]
    temp, code, top_p = float(A["temp"]), int(A["code"]), A.get("top_p")
    tok, vt, allowed, inv = setup(ctx, A)
    n_new, gam = e["n_new"], sc["gamma"]
    starts = list(range(0, n_new - gam - sc["every"] + 1, sc["every"]))
    if not starts:
        raise ValueError("texts too short for the standard-test reference")
    recs = load_texts(out, data, A, "test")
    path = os.path.join(adir(out, A), f"std_{d}.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    T, Dm = ctx.model(A["target"]), ctx.model(d)
    stops = M.suppress_ids(tok)
    skey = _seed(key, code, 0x57D, A["drafters"].index(d))
    tb = max(1, sc["rows"] // len(starts))
    t0 = time.time()
    for b0 in range(0, len(recs), tb):
        rb = [r for r in recs[b0:b0 + tb] if r["id"] not in done]
        if not rb:
            continue
        pref = [r["prompt"] + r["gen"][:t] for r in rb for t in starts]
        rows = [int(r["id"]) * 1024 + t for r in rb for t in starts]
        lqs = []

        def rule(lp, full, sid, step, lqs=lqs):
            u = prf.uniforms(prf.seed_from_ints(skey, sid, torch.full_like(sid, step)), lp.shape[1]).to(lp.device)
            g = -torch.log(-torch.log(u.clamp(1e-300, 1 - 1e-16)))
            j = (lp.double() + g).argmax(-1)                                         # Gumbel-max sample from q (suppressed tokens: -inf)
            lqs.append(lp.gather(1, j[:, None])[:, 0])
            return j

        chain = M.generate(Dm, pref, gam, vt, dev, rule, seq_ids=rows, suppress=stops, temperature=temp)
        lq = torch.stack(lqs, 1)                                                       # (rows, gamma)
        lpT = nucleus(C.tf_logprobs(T, pref, chain, allowed, temp, dev), top_p)
        ci = torch.stack([inv[torch.tensor(c, device=dev)] for c in chain])
        lp = lpT.gather(-1, ci[..., None])[..., 0]
        del lpT
        acc = std_expected(lp, lq).reshape(len(rb), len(starts), gam).cpu()
        b1 = torch.exp(torch.clamp(lp[:, 0].double() - lq[:, 0].double(), max=0.0)).reshape(len(rb), len(starts)).cpu()
        for i, r in enumerate(rb):
            append_jsonl(path, {"id": r["id"], "starts": starts, "accept_first": [round(float(x), 5) for x in b1[i]],
                                **{f"acc{k}": [round(float(x), 5) for x in acc[i, :, k - 1]] for k in sc["report"] if k <= gam}})
            done.add(r["id"])
        log(f"{A['name']}.std.{d}: {len(done)}/{len(recs)} texts, {time.time() - t0:.0f}s")


# =========================================================================== checks on the real drafters
@torch.no_grad()
def mask_checks(ctx, data, A, out_path: str) -> dict:
    """Before any long run: on each real drafter of the arm, the cached masked tree pass must reproduce plain passes."""
    e, dev, key, log = ctx.cfg["E13"], ctx.device, ctx.cfg["keys"]["e13"], ctx.log
    ck = e["chk"]
    tok, _, allowed, inv = setup(ctx, A)
    Vp = len(allowed)
    n_new, nmax = e["n_new"], min(e["nmax"], ck["nmax"])
    it = items(data, A, "cal")[0]
    prompt = M.chat_ids(tok, it["instruction"])
    filler = [i for i in tok.encode(ck["text"] * 40, add_special_tokens=False) if int(inv[i]) >= 0][:n_new]
    if len(filler) < n_new:
        raise RuntimeError("check text too short")
    y = inv[torch.tensor(filler, device=dev)]
    al = [0.5, 0.2]
    pub = C.text_noise(key, 1, 0, al, Vp, dev, n_new + nmax)["ssg0.2"]
    qs = [q for q in ck["starts"] if q < n_new]
    res = {}
    for d in A["drafters"]:
        r = C.mask_check(ctx.model(d), prompt, filler, y, pub, 5.0, 5.0, float(A["temp"]), allowed, nmax, qs, dev)
        # numerical noise (half precision, cache) is far below the effect of one missing context token; a masking error is not
        r["ok"] = bool(r["median"] <= ck["rel"] * r["control_median"] and r["p95"] <= r["control_p95"])
        res[d] = r
        log(f"mask check {A['name']} {d}: {r}")
        ctx.free(d)
    write_json(out_path, res)
    bad = [d for d in res if not res[d]["ok"]]
    if bad:
        raise AssertionError(f"mask check failed for {bad}: the tree pass does not reproduce plain forward passes")
    return res


# =========================================================================== component times (throughput model)
@torch.no_grad()
def run_tim(ctx, data, out) -> None:
    """Median wall-clock time of the components of one verification round on this hardware, batch size 1:
    a pass of N new tokens over a cached context of `context` generated tokens, for the target and for each drafter
    (N = 1 is one decoding step), and the generation of the public noise of one position."""
    e, dev, log = ctx.cfg["E13"], ctx.device, ctx.log
    tc, ck = e["tim"], e["chk"]
    A = arm_of(ctx.cfg, tc["arm"])
    tok, vt, allowed, inv = setup(ctx, A)
    Vp = len(allowed)
    cuda = torch.cuda.is_available()
    filler = [i for i in tok.encode(ck["text"] * 60, add_special_tokens=False) if int(inv[i]) >= 0]
    need = tc["context"] + max(tc["sizes"])
    if len(filler) < need:
        raise RuntimeError("timing text too short")
    prompts = [M.chat_ids(tok, it["instruction"]) for it in items(data, A, "cal")[: tc["texts"]]]

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def med(v):
        s = sorted(v)
        return 1000.0 * s[len(s) // 2]

    res = {"device": torch.cuda.get_device_name(0) if cuda else "cpu", "dtype": ctx.cfg.get("dtype", "bf16"), "texts": len(prompts),
           "reps": tc["reps"], "context_tokens": tc["context"], "ms": {}}
    for role in [A["target"]] + list(A["drafters"]):
        model = ctx.model(role)
        times = {n: [] for n in tc["sizes"]}
        for p in prompts:
            past = model(input_ids=torch.tensor([p + filler[: tc["context"]]], device=dev), use_cache=True).past_key_values
            for n in tc["sizes"]:
                x = torch.tensor([filler[tc["context"]: tc["context"] + n]], device=dev)
                for rep in range(tc["reps"] + 1):
                    pk = copy.deepcopy(past)
                    sync()
                    t0 = time.perf_counter()
                    lg = model(input_ids=x, past_key_values=pk, use_cache=True).logits
                    torch.log_softmax(lg[0][:, allowed].float(), -1).max()
                    sync()
                    if rep:                                                       # the first call warms up
                        times[n].append(time.perf_counter() - t0)
                    del pk, lg
            del past
        res["ms"][role] = {str(n): med(v) for n, v in times.items()}
        log(f"TIM {role}: ms per pass of N new tokens {res['ms'][role]}")
        ctx.free(role)
    ns = {}
    for name, al in (("one_price", [0.5]), ("two_prices", [0.5, 0.2]), ("arm_prices", A["alphas"])):
        v = []
        for rep in range(tc["reps"] + 1):
            sync()
            t0 = time.perf_counter()
            C.noise_block(1, 1, rep, 0, al, Vp, dev)
            sync()
            if rep:
                v.append((time.perf_counter() - t0) / C.BLK)
        ns[name] = med(v)
    res["ms"]["noise_per_position"] = ns
    log(f"TIM noise per position (ms): {ns}")
    write_json(os.path.join(out, "E13", "timing.json"), res)


# =========================================================================== second family, price side
@torch.no_grad()
def run_x12(ctx, data, out, fam: str) -> None:
    """The E6b extraction-cost simulation (frozen module exp_e6, unchanged) on next-token laws of one model family.
    Contexts are built exactly as E6a built them: one PRF-chosen position per prompt, the target's law reduced to its
    `m` most likely tokens plus a tail. Only the horizon and the number of contexts differ from E6 (configuration)."""
    from . import coupling as CP
    from . import exp_e6 as E6
    from . import watermark as W
    cfg, dev, log = ctx.cfg, ctx.device, ctx.log
    c6, x = cfg["E6"], cfg["E13"]["x12"]
    xdir = os.path.join(out, "X12", fam)
    os.makedirs(os.path.join(xdir, "E6"), exist_ok=True)
    role = x["families"][fam]
    tok, vt = ctx.tok(role), ctx.vtok(role)
    T = ctx.model(role)
    stops = M.suppress_ids(tok)
    its = split(data, x["split"], c6["n_contexts_e6b"])
    path = os.path.join(xdir, "E6", "acceptance.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    B = c6["batch"]
    for b0 in range(0, len(its), B):
        batch = [it for it in its[b0:b0 + B] if it["id"] not in done]
        if not batch:
            continue
        prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
        resp = M.generate(T, prompts, c6["n_new"], vt, dev, W.plain_rule(cfg["keys"]["sample"]), seq_ids=[it["id"] for it in batch], suppress=stops)
        seqs = [p + r for p, r in zip(prompts, resp)]
        poss = [E6._positions(it["id"], len(r), c6["positions_per_prompt"]) for it, r in zip(batch, resp)]
        lpT = M.forward_logprobs(T, seqs, vt, dev, [[len(p) + ps[0]] for p, ps in zip(prompts, poss)])
        for i, it in enumerate(batch):
            red, _ = CP.reduce_topm(lpT[i][0:1].double().exp(), c6["m"])
            append_jsonl(path, {"id": it["id"], "ctx_red": red[0].tolist(), "ctx_t": poss[i][0]})
            done.add(it["id"])
        log(f"X12 {fam}: contexts {len(done)}/{len(its)}")
    ctx.free(role)
    E6.run_e6b(ctx, data, xdir)


# =========================================================================== known-truth tests (CPU, no weights)
def cpu_tests(out_path: str, log, cfg: dict) -> dict:
    """Any failure aborts the run before a GPU is used."""
    res = {"prf": prf.selftest("cpu")}
    log("E0.1 PRF ok", res["prf"])

    # 2. nested noise, every list of prices used by an arm: marginal law, conditional laws, self-agreement 1 - alpha * Gini
    lists = sorted({tuple(arm_of(cfg, a)["alphas"]) for a in cfg["E13"]["arms"]}, key=len)
    res["coupling"] = {}
    for alphas in lists:
        c = C.coupling_selftest(list(alphas))
        assert c["z_marginal"] < 4.5, f"committed token does not follow the target law: z={c['z_marginal']}"
        for a in alphas:
            assert c[f"z_conditional_{a:g}"] < 4.5, f"conditional law given the public part is wrong for alpha={a}"
            assert abs(c[f"self_agreement_{a:g}"] - c[f"self_agreement_theory_{a:g}"]) < 0.01, f"self-agreement mismatch for alpha={a}"
        res["coupling"][",".join(f"{a:g}" for a in alphas)] = c
        log(f"E0.2 nested public noise ok for prices {[round(1 / a, 2) for a in alphas]}", {k: round(v, 4) for k, v in c.items()})
    alphas = list(lists[-1])

    # 3. calibration recovers known parameters
    g = torch.Generator().manual_seed(11)
    n, V = 6000, 40
    lq = torch.log_softmax(torch.randn(n, V, generator=g) * 1.5, -1)
    pub = torch.randn(n, V, generator=g)
    worst = 0.0
    for u0, w0 in ((1.7, 0.6), (4.0, 3.5)):
        y = torch.multinomial(torch.softmax(u0 * lq + w0 * pub, -1), 1, generator=g)[:, 0]
        u, w, _, _ = C.fit_uw(lq, pub, y)
        worst = max(worst, abs(u - u0) / u0, abs(w - w0) / w0)
    y = torch.multinomial(torch.softmax(1.4 * lq, -1), 1, generator=g)[:, 0]
    u, w, _, _ = C.fit_uw(lq, None, y)
    worst = max(worst, abs(u - 1.4) / 1.4)
    assert w == 0.0 and worst < 0.08, f"calibration does not recover known parameters (relative error {worst})"
    res["calibration_max_rel_err"] = worst
    log("E0.3 calibration ok, largest relative error", round(worst, 4))

    # 4. batched cached trees == brute-force best-first search, on random tiny models of both architectures (built in memory)
    from transformers import Olmo2Config, Olmo2ForCausalLM, Qwen2Config, Qwen2ForCausalLM
    Vt = 300
    kw = dict(vocab_size=Vt + 20, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True)
    allowed = torch.arange(3, Vt)
    Vp, n_new, nmax, sizes, temp = len(allowed), 32, 8, [1, 2, 4, 8], 0.8
    gq = torch.Generator().manual_seed(3)
    prompts = [torch.randint(3, Vt, (L,), generator=gq).tolist() for L in (7, 12)]
    gens = [allowed[torch.randint(0, Vp, (n_new,), generator=gq)].tolist() for _ in prompts]
    y = torch.stack([torch.tensor(gg) - 3 for gg in gens])
    names = C.rule_names(alphas)
    nz = [C.text_noise(77, 800, b, alphas, Vp, "cpu", n_new + nmax) for b in range(2)]
    ids, am = C.pad_right([p + gg for p, gg in zip(prompts, gens)], "cpu")
    plen = torch.tensor([len(p) for p in prompts])
    starts = torch.arange(n_new)[None].expand(2, n_new).contiguous()
    res["trees"] = {}
    for arch, mk in (("qwen2", lambda: Qwen2ForCausalLM(Qwen2Config(**kw))), ("olmo2", lambda: Olmo2ForCausalLM(Olmo2Config(**kw)))):
        torch.manual_seed(5)
        model = mk().eval()
        with torch.no_grad():
            model.model.embed_tokens.weight.mul_(3.0)
        n_cmp = bad = 0
        for r in (names if arch == "qwen2" else [names[0], names[-2]]):
            pub = None if r == "none" else torch.stack([z[r] for z in nz])
            u, w = (1.2, 0.0) if r == "none" else (1.5, 1.3)
            m = C.build_trees(model, ids, am, plen, starts, y, pub, torch.arange(2), u, w, temp, allowed, nmax, sizes)
            for b in range(2):
                for q in range(0, n_new, 5):
                    ref, _ = C.brute_tree(model, prompts[b], gens[b], y[b], q, None if pub is None else pub[b], u, w, temp,
                                          allowed, nmax, sizes, "cpu")
                    n_cmp += 1
                    bad += int(ref != m[b, q].tolist())
        # a real error makes most trees differ; one or two differences can only come from a numerical near-tie
        assert bad <= 2, f"{arch}: batched trees differ from the brute-force reference in {bad}/{n_cmp} cases"
        mc = C.mask_check(model, prompts[0], gens[0], y[0], nz[0][names[-2]], 1.5, 1.3, temp, allowed, nmax, [0, 9, 20, 31], "cpu")
        assert mc["max"] < 1e-3 and mc["control_median"] > 10 * max(mc["median"], 1e-6), f"{arch}: mask check failed: {mc}"
        res["trees"][arch] = {"compared": n_cmp, "mismatches": bad, "mask_check": mc}
        log(f"E0.4 {arch}: batched trees == brute force on {n_cmp} trees ({bad} near-tie differences); mask check", mc)
        if arch == "qwen2":
            qmodel = model
    model = qmodel

    # 5. end-to-end known truth: text committed by Gumbel-max with the shared noise; the same model as drafter,
    #    with a sharp score, must have every drafted token accepted: tree of size n accepts min(n, tokens left).
    with torch.no_grad():
        gens2, nz2 = [], []
        for b_, p in enumerate(prompts):
            z = C.text_noise(78, 800, 10 + b_, alphas, Vp, "cpu", n_new + nmax)
            seq, gg = list(p), []
            for t_ in range(n_new):
                lp_ = torch.log_softmax(model(input_ids=torch.tensor([seq])).logits[0, -1][allowed].float() / temp, -1)
                j = int((lp_ + z["full"][t_]).argmax())
                gg.append(int(allowed[j]))
                seq.append(int(allowed[j]))
            gens2.append(gg)
            nz2.append(z)
    y2 = torch.stack([torch.tensor(gg) - 3 for gg in gens2])
    ids2, am2 = C.pad_right([p + gg for p, gg in zip(prompts, gens2)], "cpu")
    m2 = C.build_trees(model, ids2, am2, plen, starts, y2, torch.stack([z["full"] for z in nz2]), torch.arange(2),
                       60.0, 60.0, temp, allowed, nmax, sizes)
    want = torch.minimum(torch.tensor(sizes)[None, None, :], (n_new - starts)[..., None])
    share = float((m2.long() != want).float().mean())
    assert share <= 0.10, f"full sharing with the target as drafter is not accepted everywhere (mismatch share {share})"
    res["self_drafter_full_sharing_mismatch_share"] = share
    log("E0.5 target as its own drafter, everything shared: accepted everywhere, mismatch share", share)

    # 6. round counter
    assert C.walk_rounds([0] * 10, 10) == 10 and C.walk_rounds([4] * 10, 10) == 2 and C.walk_rounds([9] + [0] * 9, 10) == 1
    res["walk"] = "ok"

    # 7. truncation: the smallest set of most likely tokens whose mass reaches top_p, renormalised
    pr = torch.tensor([[0.5, 0.3, 0.17, 0.02, 0.01], [0.96, 0.02, 0.01, 0.005, 0.005]])
    nu = nucleus(pr.log(), 0.95).exp()
    assert torch.allclose(nu[0], torch.tensor([0.5, 0.3, 0.17, 0.0, 0.0]) / 0.97, atol=1e-6) and torch.allclose(nu[1], torch.tensor([1.0, 0, 0, 0, 0]), atol=1e-6)
    assert torch.equal(nucleus(pr.log(), None), pr.log())
    perm = torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(nucleus(pr.log()[:, perm], 0.95).exp(), nu[:, perm], atol=1e-6)
    res["nucleus"] = "ok"
    log("E0.7 top-p truncation ok")

    # 8. one-token statistics on synthetic laws: exchange-rate identity E_S KL(P_S || Q_S) = KL(P || Q) / alpha,
    #    self-agreement identity, and a truncated target (no NaN, zero mass outside the kept set)
    g = torch.Generator().manual_seed(21)
    Bn, nn, V8 = 250, 16, 60
    lp = torch.log_softmax(torch.randn(Bn, nn, V8, generator=g) * 2.5, -1)
    lqd = torch.log_softmax(lp + 0.8 * torch.randn(Bn, nn, V8, generator=g), -1)
    nz = [C.text_noise(91, 1, b, alphas, V8, "cpu", nn) for b in range(Bn)]
    noise = {k: (None if k == "none" else torch.stack([z[k] for z in nz])) for k in names}
    yy = (lp + noise["full"]).argmax(-1)
    cal = {"d": {r: (1.0, 0.0 if r == "none" else 1.0) for r in names}}
    o, gi = one_step13(lp, {"d": lqd}, noise, alphas, cal, yy, [1, 2], True)
    assert float(o["tf_match"].mean()) == 1.0 and gi.shape == (Bn, nn)
    res["exchange_rate"] = {}
    for a in alphas:
        r = f"ssg{a:g}"
        dv = o[f"kl|d|{r}"] - o["kl|d"] / a
        zz = float(dv.mean() / (dv.std() / math.sqrt(Bn)))
        ratio = float(o[f"kl|d|{r}"].mean() / (o["kl|d"].mean() / a))
        ds = o[f"self_agreement|{r}"] - (1 - a * o["gini"])
        zs = float(ds.mean() / (ds.std() / math.sqrt(Bn)))
        assert abs(zz) < 4.5 and abs(zs) < 4.5, f"identity check failed for alpha={a}: z_kl={zz}, z_self={zs}"
        res["exchange_rate"][f"{a:g}"] = {"ratio": ratio, "z": zz, "z_self_agreement": zs}
    log("E0.8 exchange rate and self-agreement identities ok", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res["exchange_rate"].items()})
    lpt = nucleus(lp, 0.9)
    yt = (lpt + noise["full"]).argmax(-1)
    ot, _ = one_step13(lpt, {"d": lqd}, noise, alphas, cal, yt, [1, 2], False)
    assert all(bool(torch.isfinite(v).all()) for v in ot.values()), "a statistic is not finite under truncation"
    assert float(ot["tf_match"].mean()) == 1.0 and float(ot["support"].mean()) < V8 and bool((lpt.gather(-1, yt[..., None]) > -1e30).all())
    res["truncated_one_step"] = {"mean_support": float(ot["support"].mean())}
    log("E0.9 truncated target: statistics finite, committed tokens inside the kept set, mean support", round(float(ot["support"].mean()), 2))

    # 10. standard test on a chain: closed form against a simulation with acceptance coins
    g = torch.Generator().manual_seed(33)
    R, gam = 20000, 6
    lpc = torch.log(torch.rand(R, gam, generator=g) * 0.9 + 0.05)
    lqc = torch.log(torch.rand(R, gam, generator=g) * 0.9 + 0.05)
    ex = std_expected(lpc, lqc)
    coins = torch.rand(R, gam, generator=g, dtype=torch.float64) < torch.exp(torch.clamp(lpc.double() - lqc.double(), max=0.0))
    sim = coins.long().cumprod(1).cumsum(1).double()
    dz = (sim[:, -1] - ex[:, -1])
    z10 = float(dz.mean() / (dz.std() / math.sqrt(R)))
    assert abs(z10) < 4.5 and bool((ex[:, 1:] >= ex[:, :-1]).all()), f"standard-test expectation is wrong (z={z10})"
    res["std_expected_z"] = z10
    log("E0.10 standard test: closed form == simulation, z", round(z10, 2))
    write_json(out_path, res)
    return res
