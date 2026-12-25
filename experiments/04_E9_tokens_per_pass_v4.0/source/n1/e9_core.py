"""E9 core: nested public noise, drafter calibration, exact one-step statistics, batched best-first draft trees.

One committed text serves every sharing rule (paired design). For alphas a_1 > a_2 > ... and i.i.d. noise per token:
    Z_1 ~ positive stable(a_1),  Z_j ~ positive stable(a_j / a_{j-1}),  G ~ Gumbel,
    pub_j = a_1 log Z_1 + ... + a_j log Z_j          (public part of rule SSG_{a_j})
    W     = pub_last + a_last * G                      (standard Gumbel noise; public part of rule "full")
    y     = argmax(log p + W)                          (the committed token; law p for every rule)
Given pub_j, the private remainder W - pub_j is a_j times a standard Gumbel, so y has conditional law
softmax((log p + pub_j) / a_j): exactly rule SSG_{a_j}. Rule "none" publishes nothing.
"""
from __future__ import annotations

import math

import torch

from . import prf, ssg

BLK = 16


def rule_names(alphas) -> list[str]:
    return ["none"] + [f"ssg{a:g}" for a in alphas] + ["full"]


def _seed(key: int, *ints: int) -> int:
    s = prf.seed_from_ints(key, *[torch.tensor([int(i)]) for i in ints])
    return int(s[0]) & ((1 << 62) - 1)


def noise_block(key: int, tcode: int, text_id: int, blk: int, alphas, Vp: int, dev):
    """Noise of positions [blk*BLK, (blk+1)*BLK) of one text. Returns ([pub_j (BLK,Vp) float32], W (BLK,Vp) float32).
    Always called with the same shapes, so that every stage regenerates exactly the same values."""
    g = torch.Generator(device=dev).manual_seed(_seed(key, tcode, text_id, blk))
    pub, prev, pubs = None, 1.0, []
    for a in alphas:
        U = torch.rand((BLK, Vp), generator=g, device=dev, dtype=torch.float64)
        E = torch.empty((BLK, Vp), device=dev, dtype=torch.float64).exponential_(generator=g).clamp_min(1e-300)
        lz = ssg.log_stable_from_ue(a / prev, U, E)
        pub = a * lz if pub is None else pub + a * lz
        pubs.append(pub.float())
        prev = a
    U = torch.rand((BLK, Vp), generator=g, device=dev, dtype=torch.float64).clamp(1e-300, 1 - 1e-16)
    W = (pub + prev * (-torch.log(-torch.log(U)))).float()
    return pubs, W


def text_noise(key: int, tcode: int, text_id: int, alphas, Vp: int, dev, n_pos: int, blocks=None) -> dict:
    """Public parts of one text: {rule: (n, Vp) float32 or None}. `blocks` selects whole blocks (calibration)."""
    blks = list(range((n_pos + BLK - 1) // BLK)) if blocks is None else list(blocks)
    parts = [noise_block(key, tcode, text_id, b, alphas, Vp, dev) for b in blks]
    names = rule_names(alphas)
    out = {"none": None}
    for j in range(len(alphas)):
        out[names[1 + j]] = torch.cat([p[0][j] for p in parts], 0)
    out["full"] = torch.cat([p[1] for p in parts], 0)
    if blocks is None:
        out = {k: (v if v is None else v[:n_pos]) for k, v in out.items()}
    return out


# --------------------------------------------------------------------------- model helpers
def pad_right(seqs, dev):
    B, L = len(seqs), max(len(s) for s in seqs)
    ids = torch.zeros((B, L), dtype=torch.long)
    am = torch.zeros((B, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1
    return ids.to(dev), am.to(dev)


def head(model, h: torch.Tensor, allowed: torch.Tensor, temp: float) -> torch.Tensor:
    """Log-probabilities over the allowed tokens (float32) from hidden states."""
    x = model.lm_head(h)[..., allowed].float()
    if temp != 1.0:
        x.div_(temp)
    return torch.log_softmax(x, dim=-1)


@torch.no_grad()
def tf_logprobs(model, prompts, gens, allowed, temp, dev) -> torch.Tensor:
    """Teacher-forced laws of the generated tokens: (B, n_new, Vp); row t is the law of gens[b][t]."""
    n_new = len(gens[0])
    ids, am = pad_right([p + g for p, g in zip(prompts, gens)], dev)
    h = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
    plen = torch.tensor([len(p) for p in prompts], device=dev)
    idx = plen[:, None] + torch.arange(n_new, device=dev)[None, :] - 1
    hh = h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1]))
    del h
    return head(model, hh, allowed, temp)


# --------------------------------------------------------------------------- calibration of the drafter's score
@torch.no_grad()
def fit_uw(lq: torch.Tensor, pub, y: torch.Tensor, chunk: int = 256, iters: int = 60):
    """Maximum likelihood for the score law softmax(u*lq + w*pub)[y] (concave in (u, w)); pub None: u only.
    lq, pub (n, Vp) float32; y (n,). Damped Newton with backtracking. Returns (u, w, mean log-likelihood, iterations)."""
    n = lq.shape[0]
    two = pub is not None
    ar = torch.arange(n, device=lq.device)

    def stats(u, w, need_hess=True):
        ll = 0.0
        g = torch.zeros(2, dtype=torch.float64)
        H = torch.zeros((2, 2), dtype=torch.float64)
        for c0 in range(0, n, chunk):
            sl = slice(c0, min(n, c0 + chunk))
            a = lq[sl]
            z = u * a if not two else u * a + w * pub[sl]
            lp = torch.log_softmax(z, -1)
            yy = y[sl]
            rows = ar[: yy.shape[0]]
            ll += float(lp[rows, yy].double().sum())
            if not need_hess:
                continue
            p = lp.exp()
            m1 = (p * a).sum(-1).double()
            g[0] += float((a[rows, yy].double() - m1).sum())
            H[0, 0] -= float(((p * a * a).sum(-1).double() - m1 * m1).sum())
            if two:
                b = pub[sl]
                m2 = (p * b).sum(-1).double()
                g[1] += float((b[rows, yy].double() - m2).sum())
                H[1, 1] -= float(((p * b * b).sum(-1).double() - m2 * m2).sum())
                c = float(((p * a * b).sum(-1).double() - m1 * m2).sum())
                H[0, 1] -= c
                H[1, 0] -= c
        return ll / n, g / n, H / n

    u, w = 1.0, (1.0 if two else 0.0)
    f, g, H = stats(u, w)
    it = 0
    for it in range(1, iters + 1):
        if two:
            step = torch.linalg.solve(-(H - 1e-10 * torch.eye(2, dtype=torch.float64)), g)
        else:
            step = torch.tensor([g[0] / max(-H[0, 0], 1e-12), 0.0], dtype=torch.float64)
        t = 1.0
        for _ in range(40):
            fu, fw = u + t * float(step[0]), w + t * float(step[1])
            fc = stats(fu, fw, need_hess=False)[0]
            if fc >= f + 1e-4 * t * float((g * step).sum()):
                break
            t *= 0.5
        gain, move = fc - f, t * float(step.abs().max())
        if gain <= 0:                                        # no further ascent within float32 accuracy
            break
        u, w = fu, fw
        f, g, H = stats(u, w)
        if gain < 1e-7 or move < 1e-5 * max(1.0, abs(u), abs(w)):
            break
    return u, w, f, it


# --------------------------------------------------------------------------- exact one-step statistics (E9a)
@torch.no_grad()
def one_step(lp: torch.Tensor, lqs: dict, noise: dict, alphas, calib: dict, y: torch.Tensor, ks) -> dict:
    """Exact acceptance probabilities of one drafted token (or the best k), per text (mean over positions).
    lp (B, n, Vp) target log-probabilities; lqs {drafter: (B, n, Vp)}; noise {rule: (B, n, Vp) or None};
    calib {drafter: {rule: (u, w)}}; y (B, n) committed tokens (allowed index). Returns {name: (B,) float64}."""
    kmax = max(ks)
    names = rule_names(alphas)
    out = {}

    def put(name, v):
        out[name] = v.double().mean(-1)

    def topk_mass(score, mass):
        idx = score.topk(kmax, -1).indices
        return mass.gather(-1, idx).cumsum(-1)

    P = lp.exp()
    put("max_p", P.max(-1).values)
    put("gini", 1 - (P * P).sum(-1))
    put("entropy", -(P * lp).sum(-1))
    put("tf_match", ((lp + noise["full"]).argmax(-1) == y).float())
    ideal = topk_mass(lp, P)
    for k in ks:
        put(f"ideal|none|k{k}", ideal[..., k - 1])
    for d, lq in lqs.items():
        Q = lq.exp()
        put(f"{d}|private_random", (P * Q).sum(-1))
        put(f"{d}|standard", torch.minimum(P, Q).sum(-1))
        u = calib[d]["none"][0]
        cm = topk_mass(u * lq, P)
        for k in ks:
            put(f"{d}|none|k{k}", cm[..., k - 1])
        del Q
    for j, a in enumerate(alphas):
        r = names[1 + j]
        pub = noise[r]
        lps = torch.log_softmax((lp + pub) / a, -1)
        PS = lps.exp()
        put(f"entropy|{r}", -(PS * lps).sum(-1))
        put(f"self_agreement|{r}", (PS * PS).sum(-1))
        ideal = topk_mass(lps, PS)
        for k in ks:
            put(f"ideal|{r}|k{k}", ideal[..., k - 1])
        for d, lq in lqs.items():
            u, w = calib[d][r]
            cm = topk_mass(u * lq + w * pub, PS)
            for k in ks:
                put(f"{d}|{r}|k{k}", cm[..., k - 1])
        del lps, PS
    W = noise["full"]
    for d, lq in lqs.items():
        u, w = calib[d]["full"]
        idx = (u * lq + w * W).topk(kmax, -1).indices
        hit = (idx == y[..., None]).float().cumsum(-1)
        for k in ks:
            put(f"{d}|full|k{k}", hit[..., k - 1])
    return out


# --------------------------------------------------------------------------- batched best-first draft trees (E9b)
@torch.no_grad()
def build_trees(model, ids, am, plen, starts, y, pub, row_text, u: float, w: float, temp: float, allowed,
                nmax: int, sizes, trace: bool = False):
    """Exact top-`nmax` draft trees (by cumulative score) for RB rows x Q round starts, in nmax-1 model calls.

    Row r holds one text (ids[r], right padded, prompt length plen[r]) and Q round starts `starts[r]` (indices into the
    generated tokens). The node expanded at call s is the (s+1)-th best node of its tree: children score less than
    their parent, so a best-first search expands the nodes in decreasing order of score, and after nmax-1 calls the
    pool is the exact set of the nmax best nodes, sorted. All Q trees of a row share the row's key/value cache; a
    4-D attention mask lets each query see its context and its own ancestors only.

    y (NT, n_new) committed tokens (allowed index) and pub (NT, P, Vp) or None are per text; row_text (RB,) maps rows.
    Score of a child token at generated position `pos`: log_softmax(u * log q + w * pub[pos]).
    Returns m (RB, Q, len(sizes)) uint8: accepted draft tokens for each tree size; with trace, also a dict."""
    dev = ids.device
    RB, L = ids.shape
    Q = starts.shape[1]
    n_new = y.shape[1]
    S = nmax - 1
    bi = torch.arange(RB, device=dev)[:, None].expand(RB, Q)
    qi = torch.arange(Q, device=dev)[None, :].expand(RB, Q)
    rt = row_text[:, None].expand(RB, Q)

    def score(lq, pos):
        z = lq * u
        if pub is not None:
            z.add_(pub[rt, pos], alpha=w)
        return torch.log_softmax(z, -1)

    def truth(pos):
        return y[rt, pos.clamp_max(n_new - 1)], pos < n_new

    out = model.model(input_ids=ids, attention_mask=am, use_cache=True)
    past = out.past_key_values
    h = out.last_hidden_state
    dtype = h.dtype
    neg = torch.finfo(dtype).min
    idx = plen[:, None] + starts - 1
    lq = head(model, h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1])), allowed, temp)
    del out, h
    ps, ptok = score(lq, starts).topk(nmax, -1)
    del lq
    ty, ok = truth(starts)
    pmat = (ptok == ty[..., None]) & ok[..., None]
    pdep = torch.ones_like(ptok)
    ppar = torch.full_like(ptok, -1)
    anc = torch.zeros((RB, Q, S, S), dtype=torch.bool, device=dev)
    ctx_ok = torch.arange(L, device=dev)[None, None, :] < (plen[:, None] + starts)[..., None]
    eye = torch.eye(Q, dtype=torch.bool, device=dev)
    tr = {"tok": [], "par": [], "top": []} if trace else None
    for s in range(S):
        tok, d, p, sc_s, mt = ptok[..., s], pdep[..., s], ppar[..., s], ps[..., s], pmat[..., s]
        has = p >= 0
        pa = p.clamp_min(0)
        a_s = anc[bi, qi, pa] & has[..., None]
        a_s.scatter_(-1, pa[..., None], has[..., None])
        anc[:, :, s] = a_s
        prev = (a_s[..., :s, None] & eye[None, :, None, :]).reshape(RB, Q, s * Q)
        allow = torch.cat([ctx_ok, prev, eye[None].expand(RB, Q, Q)], -1)
        mask = torch.zeros((RB, 1, Q, allow.shape[-1]), dtype=dtype, device=dev).masked_fill_(~allow[:, None], neg)
        del allow, prev
        o = model.model(input_ids=allowed[tok], attention_mask=mask, position_ids=plen[:, None] + starts + d - 1,
                        past_key_values=past, use_cache=True)
        past = o.past_key_values
        lq = head(model, o.last_hidden_state, allowed, temp)
        del o, mask
        cpos = starts + d
        sc = score(lq, cpos)
        if trace:
            tr["tok"].append(tok.clone())
            tr["par"].append(p.clone())
            tr["top"].append(lq.topk(min(20, lq.shape[-1]), -1))
        del lq
        cs, ctok = sc.topk(nmax, -1)
        del sc
        cs = cs + sc_s[..., None]
        ty, ok = truth(cpos)
        cm = mt[..., None] & ok[..., None] & (ctok == ty[..., None])
        order = torch.argsort(torch.cat([ps, cs], -1), dim=-1, descending=True, stable=True)[..., :nmax]
        ps = torch.cat([ps, cs], -1).gather(-1, order)
        ptok = torch.cat([ptok, ctok], -1).gather(-1, order)
        pdep = torch.cat([pdep, (d + 1)[..., None].expand_as(ctok)], -1).gather(-1, order)
        ppar = torch.cat([ppar, torch.full_like(ctok, s)], -1).gather(-1, order)
        pmat = torch.cat([pmat, cm], -1).gather(-1, order)
    del past
    cum = pmat.long().cumsum(-1)
    m = torch.stack([cum[..., n - 1] for n in sizes], -1).to(torch.uint8)
    if trace:
        tr.update(score=ps, tok_final=ptok, dep_final=pdep, par_final=ppar, mat_final=pmat)
        return m, tr
    return m


@torch.no_grad()
def brute_tree(model, prompt, gen_full, y_row, t: int, pub_text, u, w, temp, allowed, nmax: int, sizes, dev):
    """Slow reference for one tree: best-first search with plain forward passes (no cache, no custom mask).
    Returns (accepted counts per size, sorted list of (score, path))."""
    n_new = len(gen_full)

    def children(path):
        seq = prompt + gen_full[:t] + [int(allowed[i]) for i in path]
        logits = model(input_ids=torch.tensor([seq], device=dev)).logits[0, -1]
        lq = torch.log_softmax(logits[allowed].float() / temp, -1)
        z = u * lq if pub_text is None else u * lq + w * pub_text[t + len(path)]
        v, i = torch.log_softmax(z, -1).topk(nmax)
        return list(zip(v.tolist(), i.tolist()))

    pool = [(v, (i,)) for v, i in children(())]
    for s in range(nmax - 1):
        pool = sorted(pool, key=lambda x: -x[0])[:nmax]
        sc, path = pool[s]
        pool += [(sc + v, path + (i,)) for v, i in children(path)]
    pool = sorted(pool, key=lambda x: -x[0])[:nmax]
    truth = [int(v) for v in y_row.tolist()]
    hit = [t + len(p) <= n_new and list(p) == truth[t:t + len(p)] for _, p in pool]
    return [sum(hit[:n]) for n in sizes], pool


def paths_from_trace(tr, r: int, q: int):
    """Paths (allowed-index tuples) of the expanded nodes of tree (r, q), from a trace."""
    paths = []
    for s in range(len(tr["tok"])):
        p = int(tr["par"][s][r, q])
        paths.append((paths[p] if p >= 0 else ()) + (int(tr["tok"][s][r, q]),))
    return paths


@torch.no_grad()
def mask_check(model, prompt, gen_full, y_text, pub_text, u, w, temp, allowed, nmax, q_starts, dev, n_probe: int = 24):
    """Does the cached, masked tree pass give the same next-token laws as plain forward passes on the same paths?
    Returns the absolute differences of the top-20 log-probabilities, and a negative control (context one token short)."""
    ids, am = pad_right([prompt + gen_full], dev)
    plen = torch.tensor([len(prompt)], device=dev)
    starts = torch.tensor([q_starts], device=dev)
    pub = None if pub_text is None else pub_text[None]
    _, tr = build_trees(model, ids, am, plen, starts, y_text[None], pub, torch.zeros(1, dtype=torch.long, device=dev),
                        u, w, temp, allowed, nmax, [nmax], trace=True)
    diffs, ctrl = [], []
    S = len(tr["tok"])
    probes = [(q, s) for s in range(S) for q in range(len(q_starts))]
    step = max(1, len(probes) // n_probe)
    for q, s in probes[::step][:n_probe]:
        t = q_starts[q]
        path = paths_from_trace(tr, 0, q)[s]
        vals, idx = tr["top"][s][0][0, q], tr["top"][s][1][0, q]
        for shift, store in ((0, diffs), (1, ctrl)):
            if t - shift < 0:
                continue
            seq = prompt + gen_full[:t - shift] + [int(allowed[i]) for i in path]
            lq = torch.log_softmax(model(input_ids=torch.tensor([seq], device=dev)).logits[0, -1][allowed].float() / temp, -1)
            store.append((lq[idx] - vals).abs().cpu())
    d, c = torch.cat(diffs), torch.cat(ctrl)
    return {"n_probes": len(diffs), "median": float(d.median()), "p95": float(d.quantile(0.95)), "max": float(d.max()),
            "control_median": float(c.median()), "control_p95": float(c.quantile(0.95))}


def walk_rounds(m_row, n_new: int) -> int:
    """Number of verification rounds needed to write n_new tokens when a round starting at t accepts m_row[t]
    draft tokens and the target adds one token."""
    t = rounds = 0
    while t < n_new:
        t += min(int(m_row[t]) + 1, n_new - t)
        rounds += 1
    return rounds


def coupling_selftest(alphas, V: int = 6, n_blocks: int = 4000, key: int = 12345) -> dict:
    """Known-truth test of the nested noise on a small vocabulary (CPU): the committed token has law p, and for every
    rule its conditional law given the public part is the announced one (calibration identity)."""
    g = torch.Generator().manual_seed(7)
    lp = torch.log_softmax(torch.randn(V, generator=g, dtype=torch.float64) * 1.5, -1)
    p = lp.exp()
    pubs, Ws = [[] for _ in alphas], []
    for b in range(n_blocks):
        pb, W = noise_block(key, 1000, 1, b, alphas, V, "cpu")
        for j in range(len(alphas)):
            pubs[j].append(pb[j])
        Ws.append(W)
    W = torch.cat(Ws).double()
    n = W.shape[0]
    y = (lp[None] + W).argmax(-1)
    freq = torch.bincount(y, minlength=V).double() / n
    res = {"n": n, "z_marginal": float(((freq - p).abs() / (p * (1 - p) / n).sqrt()).max())}
    oh = torch.nn.functional.one_hot(y, V).double()
    for j, a in enumerate(alphas):
        PS = torch.softmax((lp[None] + torch.cat(pubs[j]).double()) / a, -1)
        d = (oh - PS) * PS                      # E[(1{y=v} - P_S(v)) P_S(v)] = 0 for every v
        res[f"z_conditional_{a:g}"] = float((d.mean(0).abs() / (d.std(0) / math.sqrt(n))).max())
        res[f"self_agreement_{a:g}"] = float((PS * PS).sum(-1).mean())
        res[f"self_agreement_theory_{a:g}"] = float(1 - a * (1 - (p * p).sum()))
    return res
