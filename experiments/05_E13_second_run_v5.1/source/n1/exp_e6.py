"""E6 (SSG defence on real models) and E7 (seeded-sampler emulation).

E6a — acceptance of SSG_alpha on real target/drafter pairs (exact for Gumbel/private/TS,
      Rao-Blackwellised Monte Carlo for SSG), and the stored E6b contexts.
E6b — logit extraction from SSG transcripts (conditional MLE), against time-sharing and Gumbel.
E6c — compute cost of SSG sampling over the full vocabulary (descriptive).
E7s — 'server': vLLM-style seeded sampling  q = Exp(1) noise from torch.Generator(seed),
      y = argmax(probs / q)  (exact copy of vLLM's documented random_sample for seeded requests).
E7a — 'attacker' (other process, other GPU): regenerates q from the seed, checks bit-exactness,
      and extracts logit gaps from (q, y) transcripts; unseeded transcripts are the baseline.
"""
from __future__ import annotations

import math
import os
import time

import torch

from . import coupling as C
from . import extraction as X
from . import models as M
from . import prf
from . import ssg
from . import watermark as W
from .data import split
from .runtime import append_jsonl, read_jsonl, write_json


def _positions(pid: int, n_new: int, k: int) -> list[int]:
    """k distinct PRF-chosen positions in [0, n_new) for prompt pid (fixed before any run)."""
    s = prf.seed_from_ints(0xE6E6, torch.tensor([pid]))
    u = prf.uniforms(s, 4 * k)[0].tolist()
    out = []
    for x in u:
        t = int(x * n_new)
        if t not in out:
            out.append(t)
        if len(out) == k:
            break
    return sorted(out)


def _gen_seed(*ints: int) -> int:
    s = prf.seed_from_ints(0x5EED, *[torch.tensor([int(i)]) for i in ints])
    return int(s[0]) & ((1 << 62) - 1)


# =========================================================================== E6a
@torch.no_grad()
def run_e6a(ctx, data, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "E6"), exist_ok=True)
    cfg, log, dev = ctx.cfg["E6"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    items = split(data, ctx.cfg["splits"]["prompts"], cfg["n_prompts"])
    tok = ctx.tok("target")
    vt = ctx.vtok("target")
    T, D1, D2 = ctx.model("target"), ctx.model("d1"), ctx.model("d2")
    stops = M.suppress_ids(tok)
    rec_path = os.path.join(out_dir, "E6", "acceptance.jsonl")
    done = {r["id"] for r in read_jsonl(rec_path)}
    alphas = cfg["alphas"]
    Mdraw = cfg["mc_draws"]
    B = cfg["batch"]
    m = cfg["m"]
    t0 = time.time()
    for b0 in range(0, len(items), B):
        batch = [it for it in items[b0:b0 + B] if it["id"] not in done]
        if not batch:
            continue
        prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
        resp = M.generate(T, prompts, cfg["n_new"], vt, dev, W.plain_rule(keys["sample"]),
                          seq_ids=[it["id"] for it in batch], suppress=stops)
        seqs = [p + r for p, r in zip(prompts, resp)]
        poss = [_positions(it["id"], len(r), cfg["positions_per_prompt"]) for it, r in zip(batch, resp)]
        abspos = [[len(p) + t for t in ps] for p, ps in zip(prompts, poss)]
        lpT = M.forward_logprobs(T, seqs, vt, dev, abspos)
        lp1 = M.forward_logprobs(D1, seqs, vt, dev, abspos)
        lp2 = M.forward_logprobs(D2, seqs, vt, dev, abspos)
        for i, it in enumerate(batch):
            rec = {"id": it["id"], "positions": poss[i], "pos": []}
            for j in range(len(poss[i])):
                lp = lpT[i][j].double()
                lq = [lp1[i][j].double(), lp2[i][j].double()]
                P = lp.exp()
                Qs = [l.exp() for l in lq]
                g = torch.Generator(device=dev).manual_seed(_gen_seed(keys["ssg"], it["id"], poss[i][j]))
                U = torch.rand((Mdraw, vt), generator=g, device=dev, dtype=torch.float64)
                E = torch.empty((Mdraw, vt), device=dev, dtype=torch.float64).exponential_(generator=g)
                sigP = float(1 - (P * P).sum())
                d = {"t": poss[i][j], "sigma_P": sigP, "H_P": float(-(P * lp.clamp_min(-1e30)).nan_to_num(0.0).sum())}
                for name, Q in zip(["d1", "d2"], Qs):
                    d[name] = {"private": float((P * Q).sum()),
                               "gumbel": float(C.gumbel_agreement(P[None], Q[None])[0]),
                               "leviathan": float(C.leviathan_acceptance(P[None], Q[None])[0]),
                               "sigma_Q": float(1 - (Q * Q).sum())}
                d["ssg"] = {}
                for a in alphas:
                    mns, ses, s_m, s_se = ssg.agreement_mc(lp, lq, a, U, E, chunk=cfg["mc_chunk"])
                    d["ssg"][str(a)] = {"d1": mns[0], "d1_se": ses[0], "d2": mns[1], "d2_se": ses[1],
                                        "self": s_m, "self_se": s_se, "self_theory": 1 - a * sigP}
                rec["pos"].append(d)
                del U, E
            if len(done) < cfg["n_contexts_e6b"]:
                t_ctx = poss[i][0]
                red, idx = C.reduce_topm(lpT[i][0:1].double().exp(), m)
                rec["ctx_red"] = red[0].tolist()
                rec["ctx_t"] = t_ctx
            append_jsonl(rec_path, rec)
            done.add(it["id"])
        log(f"E6a {len(done)}/{len(items)} prompts, {time.time() - t0:.0f}s")


# =========================================================================== E6b
@torch.no_grad()
def run_e6b(ctx, data, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "E6"), exist_ok=True)
    cfg, log, dev = ctx.cfg["E6"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    recs = [r for r in read_jsonl(os.path.join(out_dir, "E6", "acceptance.jsonl")) if "ctx_red" in r]
    recs = sorted(recs, key=lambda r: r["id"])[: cfg["n_contexts_e6b"]]
    if not recs:
        raise RuntimeError("E6b needs E6a contexts (run E6a first)")
    p_red = torch.tensor([r["ctx_red"] for r in recs], dtype=torch.float64)
    Cn, m1 = p_red.shape
    K = cfg["K"]
    ck = X.checkpoint_grid(cfg["log2_max"])
    n_max = max(ck)
    theta = torch.log(p_red.clamp_min(1e-300))
    true_gap = theta[:, 1:K] - theta[:, :1]
    log(f"E6b {Cn} contexts, up to {n_max} rounds, alphas {cfg['ssg_alphas_extraction']}")
    err, fb = {}, {}
    used_frac = {}
    for a in cfg["ssg_alphas_extraction"]:
        name = "private_mle" if a >= 1.0 else f"ssg_{a}"
        e = torch.full((Cn, len(ck), K - 1), float("nan"), dtype=torch.float64)
        uf = []
        for c0 in range(0, Cn, cfg["mle_chunk"]):
            c1 = min(Cn, c0 + cfg["mle_chunk"])
            g = torch.Generator(device=dev).manual_seed(_gen_seed(keys["ssg"], 0xB0B, int(a * 1e6), c0))
            logS, Y = ssg.simulate_rounds(p_red[c0:c1], a, n_max, g, dev)
            phi = None
            for ci, n in enumerate(ck):
                gaps, phi, used = ssg.mle_gaps(logS[:, :n], Y[:, :n], a, K, phi0=phi, ridge=cfg["ridge"])
                e[c0:c1, ci] = (gaps.cpu() - true_gap[c0:c1]).abs()
                if n == n_max:
                    uf.append(used / ((c1 - c0) * n))
            del logS, Y
        err[name] = e
        used_frac[name] = sum(uf) / len(uf)
        log(f"E6b {name} done")
    # Gumbel and time-sharing (pilot estimator, unchanged) on the same contexts
    lams = cfg["ts_lams"]
    res_g = X.run_extraction(p_red, K, ck, lams, key=keys["extraction"] ^ 0xE6B, device=dev, chunk=cfg["chunk"])
    err["private_jeffreys"] = res_g["err"]["private"]
    err["gumbel"] = res_g["err"]["gumbel"]
    for l in lams:
        err[f"ts_{l}"] = res_g["err"][f"partial_{l}"]
        fb[f"ts_{l}"] = res_g["fallback"][f"partial_{l}"]
    fb["gumbel"] = res_g["fallback"]["gumbel"]
    res = {"err": dict(err), "fallback": fb, "checkpoints": ck}
    res_mle = {"err": {("private" if k == "private_mle" else k): v for k, v in err.items()}, "fallback": fb, "checkpoints": ck}
    summ = {
        "primary": X.summarize(res_mle, cfg["eps"], n_gaps=cfg["K_primary"] - 1),
        "secondary_all_gaps": X.summarize(res_mle, cfg["eps"], n_gaps=None),
        "note": "'private' in these summaries is the SSG code path at alpha=1 (conditional MLE); "
                "'private_jeffreys' is the pilot's estimator; 'ts_l' = time-sharing (pilot 'partial_l').",
        "used_round_fraction_at_max": used_frac,
        "n_contexts": Cn, "context_ids": [r["id"] for r in recs],
        "top1_prob_median": float(p_red[:, 0].median()),
    }
    write_json(os.path.join(out_dir, "E6", "extraction_summary.json"), summ)
    torch.save(res, os.path.join(out_dir, "E6", "extraction_raw.pt"))
    log(f"E6b slopes {summ['primary']['slope']}")


# =========================================================================== E6c
@torch.no_grad()
def run_e6c(ctx, data, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "E6"), exist_ok=True)
    cfg, log, dev = ctx.cfg["E6"], ctx.log, ctx.device
    V = cfg["cost_vocab"]
    reps = cfg["cost_reps"]
    out = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "vocab": V, "rows": []}

    def timeit(fn):
        for _ in range(5):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps * 1e6

    g = torch.Generator(device=dev).manual_seed(12345)
    for Bsz in cfg["cost_batches"]:
        logits = torch.randn((Bsz, V), device=dev, dtype=torch.float32) * 3
        probs = torch.softmax(logits, -1)

        def gumbel_race():
            q = torch.empty_like(probs).exponential_(generator=g)
            return probs.div(q).argmax(-1)

        row = {"batch": Bsz, "exp_race_us": timeit(gumbel_race)}
        for a in cfg["cost_alphas"]:
            for dt in (torch.float32, torch.float64):
                def ssg_step(a=a, dt=dt):
                    lS = ssg.log_stable(a, (Bsz, V), g, dev, dtype=dt)
                    PS = torch.softmax(logits.to(dt) / a + lS, -1)
                    q = torch.empty_like(PS).exponential_(generator=g)
                    return PS.div(q).argmax(-1)
                row[f"ssg_{a}_{'fp32' if dt == torch.float32 else 'fp64'}_us"] = timeit(ssg_step)
        out["rows"].append(row)
        log(f"E6c {row}")
    write_json(os.path.join(out_dir, "E6", "cost.json"), out)


# =========================================================================== E7 (seeded sampler)
def _vllm_seeded_noise(V: int, seed: int, device) -> torch.Tensor:
    """Exactly the seeded branch of vLLM's random_sample: a per-request torch.Generator,
    q[i].exponential_(generator=generator) on a contiguous row of a (1, V) float32 tensor."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    q = torch.empty((1, V), dtype=torch.float32, device=device)
    q[0].exponential_(generator=gen)
    return q[0]


@torch.no_grad()
def run_e7s(ctx, data, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "E7"), exist_ok=True)
    cfg, log, dev = ctx.cfg["E7"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    items = split(data, ctx.cfg["splits"]["prompts"], cfg["n_contexts"])
    tok = ctx.tok("target")
    vt = ctx.vtok("target")
    T = ctx.model("target")
    stops = M.suppress_ids(tok)
    R = cfg["rounds"]
    m = cfg["m"]
    store = {"ids": [], "top_ids": [], "true_logp_top": [], "tail_mass": [], "Vfull": None,
             "seeded_y": [], "seeded_q_top": [], "seeded_sum": [], "seeded_sumsq": [], "seeds": [], "unseeded_y": []}
    B = cfg["batch"]
    for b0 in range(0, len(items), B):
        batch = items[b0:b0 + B]
        prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
        resp = M.generate(T, prompts, cfg["n_new"], vt, dev, W.plain_rule(keys["sample"]),
                          seq_ids=[it["id"] for it in batch], suppress=stops)
        for it, p, r in zip(batch, prompts, resp):
            t = _positions(it["id"], len(r), 1)[0]
            ids = torch.tensor([p + r[:t]], dtype=torch.long, device=dev)
            logits = T(input_ids=ids, use_cache=False).logits[0, -1, :].float()       # full lm_head width, as vLLM
            Vfull = logits.shape[0]
            store["Vfull"] = Vfull
            probs = logits.softmax(dim=-1, dtype=torch.float32)                      # vLLM: logits.softmax(float32)
            lpf = torch.log_softmax(logits.double(), -1)
            top = torch.topk(lpf, m).indices
            store["ids"].append(it["id"])
            store["top_ids"].append(top.cpu())
            store["true_logp_top"].append(lpf[top].cpu())
            store["tail_mass"].append(float(1 - lpf[top].exp().sum()))
            ys, qt, s1, s2, sd = [], [], [], [], []
            for k in range(R):
                seed = _gen_seed(keys["seeded_api"], it["id"], k)
                q = _vllm_seeded_noise(Vfull, seed, dev)
                y = int(probs[None, :].div(q[None, :]).argmax(dim=-1))              # vLLM: probs.div_(q).argmax
                ys.append(y)
                qt.append(q[top].cpu())
                s1.append(float(q.double().sum()))
                s2.append(float((q.double() ** 2).sum()))
                sd.append(seed)
            store["seeded_y"].append(torch.tensor(ys))
            store["seeded_q_top"].append(torch.stack(qt))
            store["seeded_sum"].append(torch.tensor(s1, dtype=torch.float64))
            store["seeded_sumsq"].append(torch.tensor(s2, dtype=torch.float64))
            store["seeds"].append(torch.tensor(sd, dtype=torch.int64))
            # unseeded requests (global generator): the client sees y only
            gglob = torch.Generator(device=dev).manual_seed(_gen_seed(keys["seeded_api"], 0x0, it["id"]))
            qq = torch.empty((R, Vfull), dtype=torch.float32, device=dev).exponential_(generator=gglob)
            store["unseeded_y"].append(probs[None, :].div(qq).argmax(dim=-1).cpu())
            del qq
        log(f"E7s {len(store['ids'])}/{len(items)} contexts")
    torch.save(store, os.path.join(out_dir, "E7", "server.pt"))
    write_json(os.path.join(out_dir, "E7", "server_meta.json"),
               {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__, "Vfull": store["Vfull"], "n_contexts": len(store["ids"]), "rounds": R})


def _closure_extract(g_top: torch.Tensor, Y_local: torch.Tensor, K: int, ck: list[int], counts_from=None) -> tuple:
    """Gumbel-closure estimator on observed noise. g_top (n, m) = -log q for the m candidate tokens,
    Y_local (n,) index in [0, m) or m (= outside the candidate set: no constraint).
    Returns abs-error-free estimates per checkpoint: list of (lo, hi) tensors for gaps k=2..K."""
    n, m = g_top.shape
    lb = torch.full((m, m), float("-inf"), dtype=torch.float64)
    out = []
    r_prev = 0
    for nck in ck:
        if nck > r_prev:
            gg = g_top[r_prev:nck].double()
            yy = Y_local[r_prev:nck]
            inside = yy < m
            if inside.any():
                gg, yy = gg[inside], yy[inside]
                gY = gg.gather(1, yy[:, None])
                contrib = gg - gY
                seg = torch.full((m, m), float("-inf"), dtype=torch.float64)
                seg.scatter_reduce_(0, yy[:, None].expand(-1, m), contrib, reduce="amax", include_self=True)
                lb = torch.maximum(lb, seg)
            r_prev = nck
        D = X._closure(lb[None])[0]
        lo = D[1:K, 0]
        hi = -D[0, 1:K]
        out.append((lo.clone(), hi.clone()))
    return out


@torch.no_grad()
def run_e7a(ctx, data, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "E7"), exist_ok=True)
    cfg, log, dev = ctx.cfg["E7"], ctx.log, ctx.device
    keys = ctx.cfg["keys"]
    path = os.path.join(out_dir, "E7", "server.pt")
    t0 = time.time()
    while not os.path.exists(path):                       # E7s runs on the other GPU
        if time.time() - t0 > cfg["wait_server_s"]:
            raise RuntimeError("E7a: server transcripts not found in time")
        time.sleep(30)
    time.sleep(5)
    S = torch.load(path)
    Vfull = S["Vfull"]
    K = cfg["K"]
    ck = [c for c in X.checkpoint_grid(cfg["log2_max"]) if c <= cfg["rounds"]]
    n_ctx = len(S["ids"])
    exact_top, exact_sum, exact_seed = 0, 0, 0
    total = 0
    err_seed = torch.full((n_ctx, len(ck), K - 1), float("nan"), dtype=torch.float64)
    err_unseed = torch.full((n_ctx, len(ck), K - 1), float("nan"), dtype=torch.float64)
    fallback = torch.zeros((n_ctx, len(ck), K - 1), dtype=torch.float64)
    m = cfg["m"]
    for c in range(n_ctx):
        top = S["top_ids"][c]
        true_gap = (S["true_logp_top"][c][1:K] - S["true_logp_top"][c][0])
        seeds = S["seeds"][c].tolist()
        R = len(seeds)
        qa_top = torch.empty((R, m), dtype=torch.float32)
        for k, sd in enumerate(seeds):
            # the attacker re-derives the request's noise from its own seed, on ITS OWN process/GPU
            q = _vllm_seeded_noise(Vfull, int(sd), dev)
            qt = q[top.to(dev)].cpu()
            qa_top[k] = qt
            same_top = bool(torch.equal(qt, S["seeded_q_top"][c][k]))
            same_sum = (float(q.double().sum()) == float(S["seeded_sum"][c][k])) and \
                       (float((q.double() ** 2).sum()) == float(S["seeded_sumsq"][c][k]))
            exact_top += int(same_top)
            exact_sum += int(same_sum)
            exact_seed += int(same_top and same_sum)
            total += 1
        # local index of the observed token in the candidate set (or m if outside)
        pos = {int(t): i for i, t in enumerate(top.tolist())}
        y = S["seeded_y"][c].tolist()
        Yl = torch.tensor([pos.get(int(v), m) for v in y], dtype=torch.long)
        g_top = -torch.log(qa_top.double())
        bounds = _closure_extract(g_top, Yl, K, ck)
        # unseeded baseline: Jeffreys log-count ratio (the pilot's private estimator)
        yu = S["unseeded_y"][c].tolist()
        Yu = torch.tensor([pos.get(int(v), m) for v in yu], dtype=torch.long)
        for ci, nck in enumerate(ck):
            cnt = torch.bincount(Yu[:nck], minlength=m + 1).double()
            est_p = torch.log((cnt[1:K] + 0.5) / (cnt[0] + 0.5))
            err_unseed[c, ci] = (est_p - true_gap).abs()
            lo, hi = bounds[ci]
            ok = torch.isfinite(lo) & torch.isfinite(hi)
            cnt_s = torch.bincount(Yl[:nck], minlength=m + 1).double()
            est_fb = torch.log((cnt_s[1:K] + 0.5) / (cnt_s[0] + 0.5))
            est = torch.where(ok, 0.5 * (lo + hi), est_fb)
            err_seed[c, ci] = (est - true_gap).abs()
            fallback[c, ci] = (~ok).double()
        if (c + 1) % 10 == 0:
            log(f"E7a {c + 1}/{n_ctx} contexts, exact so far {exact_seed}/{total}")
    res = {"err": {"private": err_unseed, "seeded": err_seed}, "fallback": {"seeded": fallback}, "checkpoints": ck}
    summ = {
        "reconstruction": {"total": total, "exact_top_values": exact_top, "exact_checksums": exact_sum,
                           "exact_both": exact_seed, "rate": exact_seed / max(total, 1)},
        "attacker_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "primary": X.summarize(res, cfg["eps"], slope_from=cfg["slope_from"], n_gaps=cfg["K_primary"] - 1),
        "secondary_all_gaps": X.summarize(res, cfg["eps"], slope_from=cfg["slope_from"], n_gaps=None),
        "candidate_set_note": "constraints use the true top-m tokens of each context as the candidate set (declared limitation)",
    }
    write_json(os.path.join(out_dir, "E7", "attacker_summary.json"), summ)
    torch.save(res, os.path.join(out_dir, "E7", "attacker_raw.pt"))
    log(f"E7a reconstruction {summ['reconstruction']}, slopes {summ['primary']['slope']}")


# =========================================================================== known-truth tests (CPU)
def cpu_tests_e6(out_path: str, log) -> dict:
    """Abort-on-failure checks of the SSG primitives and of the seeded-noise reconstruction."""
    from .runtime import write_json as _wj
    res = {}
    g = torch.Generator().manual_seed(20261217)
    # 1. Laplace transform of the positive stable sampler
    worst = 0.0
    for a in (0.05, 0.2, 0.5):
        lS = ssg.log_stable(a, (200000,), g, "cpu")
        for s in (0.5, 1.0, 2.0):
            worst = max(worst, abs(float(torch.exp(-s * torch.exp(lS)).mean()) - math.exp(-s ** a)))
    assert worst < 5e-3, f"stable sampler Laplace transform off by {worst}"
    res["laplace_max_abs_err"] = worst
    # 2. SSG marginal E_S P_S = P and self-agreement 1 - alpha sigma_P
    n = 30
    th = torch.randn(n, generator=g, dtype=torch.float64) * 2
    P = torch.softmax(th, 0)
    for a in (0.1, 0.5):
        lS = ssg.log_stable(a, (100000, n), g, "cpu")
        PS = ssg.cond_law(torch.log(P)[None], a, lS)
        err_m = float((PS.mean(0) - P).abs().max())
        selfa = float((PS * PS).sum(-1).mean())
        assert err_m < 5e-3, f"SSG marginal error {err_m}"
        assert abs(selfa - (1 - a * float(1 - (P * P).sum()))) < 1e-2, "SSG self-agreement off"
        res[f"marginal_err_a{a}"] = err_m
    # 3. Lemma C.4 lower bound on random pairs (with MC tolerance)
    worst_gap = 1.0
    for _ in range(5):
        Q = torch.softmax(th + torch.randn(n, generator=g, dtype=torch.float64), 0)
        U = torch.rand((800, n), generator=g, dtype=torch.float64)
        E = torch.empty((800, n), dtype=torch.float64).exponential_(generator=g)
        Ag = float(C.gumbel_agreement(P[None], Q[None])[0])
        sig = min(float(1 - (P * P).sum()), float(1 - (Q * Q).sum()))
        for a in (0.1, 0.5):
            mns, ses, _, _ = ssg.agreement_mc(torch.log(P), [torch.log(Q)], a, U, E)
            worst_gap = min(worst_gap, mns[0] - (Ag - a * sig) + 4 * ses[0])
    assert worst_gap > 0, "Lemma C.4 bound violated beyond MC error"
    res["lemmaC4_min_margin"] = worst_gap
    # 4. MLE attacker: consistency and alpha scaling of the error (alpha=0.2 vs 1)
    red = torch.cat([P.sort(descending=True).values[:20], P.sort(descending=True).values[20:].sum()[None]])[None].repeat(12, 1)
    e = {}
    for a in (1.0, 0.2):
        lS, Y = ssg.simulate_rounds(red, a, 6000, g, "cpu")
        gaps, _, _ = ssg.mle_gaps(lS, Y, a, 5)
        true = torch.log(red[:, 1:5]) - torch.log(red[:, :1])
        e[a] = float((gaps - true).abs().median())
    ratio = e[0.2] / e[1.0]
    assert 0.2 < ratio < 0.9, f"SSG MLE error ratio alpha=0.2/alpha=1 = {ratio} (theory sqrt(0.2)=0.45)"
    res["mle_err_ratio_a0.2_over_a1"] = ratio
    # 5. seeded noise reconstruction on CPU (same code path as E7)
    q1 = _vllm_seeded_noise(1000, 777, "cpu")
    q2 = _vllm_seeded_noise(1000, 777, "cpu")
    assert torch.equal(q1, q2), "seeded noise not reproducible on CPU"
    res["seeded_noise_cpu_reproducible"] = True
    _wj(out_path, res)
    log("E0-E6 SSG/seeded known-truth tests ok", res)
    return res
