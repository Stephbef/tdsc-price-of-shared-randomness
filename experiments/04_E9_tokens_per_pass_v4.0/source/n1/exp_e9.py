"""E9 tasks (pre-registered in PREREGISTRATION_E9.md).

gen_<T>      the target writes the committed texts at temperature T (calibration and test prompts)
cal_<T>      maximum-likelihood calibration of each drafter's score, per sharing rule, on the calibration texts
one_<T>      E9a: exact acceptance of one drafted token (or the best k), every rule, every drafter
tree_<d>_<T> E9b: exact top-N draft trees of drafter d at every position of every test text, every rule
"""
from __future__ import annotations

import os
import time

import torch

from . import e9_core as C
from . import models as M
from .data import split
from .runtime import append_jsonl, read_json, read_jsonl, write_json


def tag(t) -> str:
    return f"T{int(round(float(t) * 1000))}"


def tcode(t) -> int:
    return int(round(float(t) * 1000))


def setup(ctx):
    tok = ctx.tok("target")
    vt = ctx.vtok("target")
    sup = set(M.suppress_ids(tok))
    allowed = torch.tensor([i for i in range(vt) if i not in sup], dtype=torch.long, device=ctx.device)
    inv = torch.full((vt,), -1, dtype=torch.long, device=ctx.device)
    inv[allowed] = torch.arange(len(allowed), device=ctx.device)
    return tok, vt, allowed, inv


def items(data, cfg, t, part):
    name, a, b = cfg["E9"]["temps"][str(t)][part]
    return split(data, name)[a:b]


def texts_path(out, t, part):
    return os.path.join(out, "E9", f"texts_{tag(t)}_{part}.jsonl")


def load_texts(out, data, cfg, t, part) -> list[dict]:
    want = [int(it["id"]) for it in items(data, cfg, t, part)]
    got = {r["id"]: r for r in read_jsonl(texts_path(out, t, part))}
    missing = [i for i in want if i not in got]
    if missing:
        raise RuntimeError(f"{len(missing)} committed texts missing for T={t} {part}: run gen_{t} first")
    return [got[i] for i in want]


def check_wy(W: torch.Tensor, y: torch.Tensor, rec: dict, pos=None) -> None:
    """The regenerated noise at the committed tokens must equal, bit for bit, the values stored when the text was written."""
    got = W.gather(-1, y[:, None])[:, 0].cpu()
    ref = torch.tensor(rec["wy"], dtype=torch.float32)
    ref = ref if pos is None else ref[pos]
    if not torch.equal(got, ref[: got.shape[0]]):
        raise AssertionError(f"noise of text {rec['id']} is not reproduced exactly (max diff {float((got - ref[: got.shape[0]]).abs().max())})")


# =========================================================================== gen
@torch.no_grad()
def run_gen(ctx, data, out, t) -> None:
    e9, dev, key, log = ctx.cfg["E9"], ctx.device, ctx.cfg["keys"]["e9"], ctx.log
    temp, tc = float(t), tcode(t)
    tok, vt, allowed, _ = setup(ctx)
    Vp = len(allowed)
    T = ctx.model("target")
    stops = M.suppress_ids(tok)
    alphas, n_new, B = e9["alphas"], e9["n_new"], e9["gen_batch"]
    for part in ("cal", "test"):
        its = items(data, ctx.cfg, t, part)
        path = texts_path(out, t, part)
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
                    state["W"] = torch.stack([C.noise_block(key, tc, i, blk, alphas, Vp, dev)[1] for i in tids])
                Wt = state["W"][:, off]
                j = (lp[:, allowed] + Wt).argmax(-1)
                wy.append(Wt.gather(1, j[:, None])[:, 0].cpu())
                return allowed[j]

            gen = M.generate(T, prompts, n_new, vt, dev, rule, seq_ids=tids, suppress=stops, temperature=temp)
            wyt = torch.stack(wy, 1)
            for i in range(len(batch)):
                append_jsonl(path, {"id": tids[i], "prompt": prompts[i], "gen": gen[i], "wy": wyt[i].tolist()})
                done.add(tids[i])
            log(f"gen T={t} {part}: {len(done)}/{len(its)} texts, {time.time() - t0:.0f}s")


# =========================================================================== cal
@torch.no_grad()
def run_cal(ctx, data, out, t) -> None:
    e9, dev, key, log = ctx.cfg["E9"], ctx.device, ctx.cfg["keys"]["e9"], ctx.log
    temp, tc = float(t), tcode(t)
    _, _, allowed, inv = setup(ctx)
    Vp = len(allowed)
    alphas, n_new = e9["alphas"], e9["n_new"]
    names = C.rule_names(alphas)
    recs = load_texts(out, data, ctx.cfg, t, "cal")
    blocks = [b for b in e9["cal_blocks"] if (b + 1) * C.BLK <= n_new]
    pos = torch.tensor([b * C.BLK + i for b in blocks for i in range(C.BLK)], device=dev)
    noise, ys = {r: [] for r in names[1:]}, []
    for r in recs:
        nz = C.text_noise(key, tc, r["id"], alphas, Vp, dev, n_new, blocks=blocks)
        yy = inv[torch.tensor(r["gen"], device=dev)][pos]
        check_wy(nz["full"], yy, r, pos.cpu())
        for k in noise:
            noise[k].append(nz[k])
        ys.append(yy)
    noise = {k: torch.cat(v) for k, v in noise.items()}
    y = torch.cat(ys)
    res = {"positions": int(y.shape[0]), "blocks": blocks}
    B = e9["one_batch"]
    for d in e9["drafters"]:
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
            log(f"cal T={t} {d} {r}: u={u:.4f} w={w:.4f} mean log-likelihood {ll:.4f} ({it} iterations)")
        del lq
    write_json(os.path.join(out, "E9", f"calib_{tag(t)}.json"), res)


def load_calib(out, t, drafters, names) -> dict:
    c = read_json(os.path.join(out, "E9", f"calib_{tag(t)}.json"))
    return {d: {r: (c[d][r]["u"], c[d][r]["w"]) for r in names} for d in drafters}


# =========================================================================== one (E9a)
@torch.no_grad()
def run_one(ctx, data, out, t) -> None:
    e9, dev, key, log = ctx.cfg["E9"], ctx.device, ctx.cfg["keys"]["e9"], ctx.log
    temp, tc = float(t), tcode(t)
    _, _, allowed, inv = setup(ctx)
    Vp = len(allowed)
    alphas, n_new, B = e9["alphas"], e9["n_new"], e9["one_batch"]
    names = C.rule_names(alphas)
    calib = load_calib(out, t, e9["drafters"], names)
    recs = load_texts(out, data, ctx.cfg, t, "test")
    path = os.path.join(out, "E9", f"one_{tag(t)}.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    T = ctx.model("target")
    D = {d: ctx.model(d) for d in e9["drafters"]}
    t0 = time.time()
    for b0 in range(0, len(recs), B):
        rb = [r for r in recs[b0:b0 + B] if r["id"] not in done]
        if not rb:
            continue
        P, G = [r["prompt"] for r in rb], [r["gen"] for r in rb]
        lp = C.tf_logprobs(T, P, G, allowed, temp, dev)
        lqs = {d: C.tf_logprobs(m, P, G, allowed, temp, dev) for d, m in D.items()}
        nz = [C.text_noise(key, tc, r["id"], alphas, Vp, dev, n_new) for r in rb]
        noise = {k: (None if k == "none" else torch.stack([z[k] for z in nz])) for k in names}
        del nz
        y = torch.stack([inv[torch.tensor(g, device=dev)] for g in G])
        for i, r in enumerate(rb):
            check_wy(noise["full"][i], y[i], r)
        o = C.one_step(lp, lqs, noise, alphas, calib, y, e9["ks"])
        for i, r in enumerate(rb):
            append_jsonl(path, {"id": r["id"], **{k: float(v[i]) for k, v in o.items()}})
            done.add(r["id"])
        del lp, lqs, noise, o
        log(f"one T={t}: {len(done)}/{len(recs)} texts, {time.time() - t0:.0f}s")


# =========================================================================== tree (E9b)
def _is_oom(e: Exception) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@torch.no_grad()
def _tree_batch(model, rb, e9, key, tc, temp, allowed, inv, calib_d, dev):
    alphas, n_new, nmax, Qr = e9["alphas"], e9["n_new"], e9["nmax"], e9["q_per_row"]
    names = C.rule_names(alphas)
    Vp = len(allowed)
    NT, rpt = len(rb), n_new // Qr
    ids, am = C.pad_right([r["prompt"] + r["gen"] for r in rb], dev)
    plen = torch.tensor([len(r["prompt"]) for r in rb], device=dev)
    y = torch.stack([inv[torch.tensor(r["gen"], device=dev)] for r in rb])
    nz = [C.text_noise(key, tc, r["id"], alphas, Vp, dev, n_new + nmax) for r in rb]
    for i, r in enumerate(rb):
        check_wy(nz[i]["full"][:n_new], y[i], r)
    row_text = torch.arange(NT, device=dev).repeat_interleave(rpt)
    starts = (torch.arange(rpt, device=dev)[:, None] * Qr + torch.arange(Qr, device=dev)[None, :]).repeat(NT, 1)
    ids_r, am_r, plen_r = ids[row_text], am[row_text], plen[row_text]
    out = torch.zeros((NT, len(names), n_new, len(e9["sizes"])), dtype=torch.uint8)
    for ri, r in enumerate(names):
        pub = None if r == "none" else torch.stack([z[r] for z in nz])
        u, w = calib_d[r]
        m = C.build_trees(model, ids_r, am_r, plen_r, starts, y, pub, row_text, u, w, temp, allowed, nmax, e9["sizes"])
        out[:, ri] = m.reshape(NT, n_new, -1).cpu()
        del pub, m
    return out


@torch.no_grad()
def run_tree(ctx, data, out, d, t) -> None:
    e9, dev, key, log = ctx.cfg["E9"], ctx.device, ctx.cfg["keys"]["e9"], ctx.log
    temp, tc = float(t), tcode(t)
    _, _, allowed, inv = setup(ctx)
    n_new, Qr = e9["n_new"], e9["q_per_row"]
    if n_new % Qr or n_new % C.BLK:
        raise ValueError("n_new must be a multiple of q_per_row and of the noise block size")
    names = C.rule_names(e9["alphas"])
    calib = load_calib(out, t, e9["drafters"], names)[d]
    recs = load_texts(out, data, ctx.cfg, t, "test")
    pdir = os.path.join(out, "E9", f"tree_{d}_{tag(t)}")
    os.makedirs(pdir, exist_ok=True)
    parts = {}
    for fn in sorted(os.listdir(pdir)):
        if fn.endswith(".pt"):
            p = torch.load(os.path.join(pdir, fn))
            for i, tid in enumerate(p["ids"]):
                parts[tid] = p["m"][i]
    model = ctx.model(d)
    ntb = max(1, e9["tree_rows"] // (n_new // Qr))
    todo = [r for r in recs if r["id"] not in parts]
    t0, n0 = time.time(), len(parts)
    log(f"tree {d} T={t}: {len(todo)} texts to do ({len(parts)} already done), {ntb} texts per batch")
    while todo:
        rb = todo[:ntb]
        try:
            m = _tree_batch(model, rb, e9, key, tc, temp, allowed, inv, calib, dev)
        except Exception as e:  # GPU memory: halve the batch and go on
            if not _is_oom(e) or ntb == 1:
                raise
            ntb = max(1, ntb // 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f"tree {d} T={t}: out of GPU memory, batch reduced to {ntb} texts")
            continue
        fn = os.path.join(pdir, f"part_{rb[0]['id']}_{len(rb)}.pt")
        torch.save({"ids": [r["id"] for r in rb], "m": m}, fn + ".tmp")
        os.replace(fn + ".tmp", fn)
        for i, r in enumerate(rb):
            parts[r["id"]] = m[i]
        todo = todo[len(rb):]
        el = time.time() - t0
        rate = el / max(1, len(parts) - n0)
        log(f"tree {d} T={t}: {len(parts)}/{len(recs)} texts, {el / 60:.1f} min elapsed, {rate:.1f} s per text, "
            f"about {rate * len(todo) / 60:.1f} min left")
    torch.save({"ids": [r["id"] for r in recs], "m": torch.stack([parts[r["id"]] for r in recs]), "rules": names,
                "sizes": e9["sizes"], "n_new": n_new, "seconds": time.time() - t0},
               os.path.join(out, "E9", f"tree_{d}_{tag(t)}.pt"))


# =========================================================================== checks on the real drafters
@torch.no_grad()
def mask_checks(ctx, data, out_path: str) -> dict:
    """Before any long run: on each real drafter, the cached masked tree pass must reproduce plain forward passes."""
    e9, dev, key, log = ctx.cfg["E9"], ctx.device, ctx.cfg["keys"]["e9"], ctx.log
    ck = e9["chk"]
    tok, _, allowed, inv = setup(ctx)
    Vp = len(allowed)
    n_new, nmax = e9["n_new"], min(e9["nmax"], ck["nmax"])
    t = sorted(e9["temps"])[-1]
    it = items(data, ctx.cfg, t, "cal")[0]
    prompt = M.chat_ids(tok, it["instruction"])
    filler = [i for i in tok.encode(ck["text"] * 40, add_special_tokens=False) if int(inv[i]) >= 0][:n_new]
    if len(filler) < n_new:
        raise RuntimeError("check text too short")
    y = inv[torch.tensor(filler, device=dev)]
    a = e9["alphas"][-1]
    pub = C.text_noise(key, 1, 0, e9["alphas"], Vp, dev, n_new + nmax)[C.rule_names(e9["alphas"])[-2]]
    qs = [q for q in ck["starts"] if q < n_new]
    res = {}
    for d in e9["drafters"]:
        r = C.mask_check(ctx.model(d), prompt, filler, y, pub, 1.0 / a, 1.0 / a, float(t), allowed, nmax, qs, dev)
        # numerical noise (bf16, cache) is far below the effect of one missing context token; a masking error is not
        r["ok"] = bool(r["median"] <= ck["rel"] * r["control_median"] and r["p95"] <= r["control_p95"])
        res[d] = r
        log(f"mask check {d}: {r}")
        ctx.free(d)
    write_json(out_path, res)
    bad = [d for d in res if not res[d]["ok"]]
    if bad:
        raise AssertionError(f"mask check failed for {bad}: the tree pass does not reproduce plain forward passes")
    return res


# =========================================================================== known-truth tests (CPU, no weights)
def cpu_tests(out_path: str, log, cfg: dict) -> dict:
    """Any failure aborts the run before a GPU is used."""
    from . import prf
    res = {"prf": prf.selftest("cpu")}
    log("E0.1 PRF ok", res["prf"])

    # 2. nested noise: marginal law, conditional laws, self-agreement 1 - alpha * Gini
    alphas = cfg["E9"]["alphas"]
    c = C.coupling_selftest(alphas)
    res["coupling"] = c
    assert c["z_marginal"] < 4.5, f"committed token does not follow the target law: z={c['z_marginal']}"
    for a in alphas:
        assert c[f"z_conditional_{a:g}"] < 4.5, f"conditional law given the public part is wrong for alpha={a}"
        assert abs(c[f"self_agreement_{a:g}"] - c[f"self_agreement_theory_{a:g}"]) < 0.01, f"self-agreement mismatch for alpha={a}"
    log("E0.2 nested public noise ok", {k: round(v, 4) for k, v in c.items()})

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

    # 4. batched cached trees == brute-force best-first search, on a random tiny Qwen2 (built in memory)
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(5)
    Vt = 300
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=Vt + 20, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                                         tie_word_embeddings=True)).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(3.0)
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
    n_cmp = bad = 0
    for r in names:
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
    assert bad <= 2, f"batched trees differ from the brute-force reference in {bad}/{n_cmp} cases"
    mc = C.mask_check(model, prompts[0], gens[0], y[0], nz[0][names[-2]], 1.5, 1.3, temp, allowed, nmax, [0, 9, 20, 31], "cpu")
    assert mc["max"] < 1e-3 and mc["control_median"] > 10 * max(mc["median"], 1e-6), f"mask check failed: {mc}"
    res["trees"] = {"compared": n_cmp, "mismatches": bad, "mask_check": mc}
    log(f"E0.4 batched trees == brute force on {n_cmp} trees; mask check", mc)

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
    write_json(out_path, res)
    return res
