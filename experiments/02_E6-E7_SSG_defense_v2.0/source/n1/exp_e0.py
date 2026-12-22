"""E0 — known-truth tests. Any failure aborts the run (raises AssertionError)."""
from __future__ import annotations

import math

import torch

from . import coupling as C
from . import extraction as X
from . import prf
from . import watermark as W
from .runtime import write_json


def _rand_dist(g, B, V, power=3.0):
    p = torch.rand(B, V, generator=g, dtype=torch.float64) ** power
    return p / p.sum(-1, keepdim=True)


def cpu_tests(out_path: str, log, device: str = "cpu") -> dict:
    res = {}
    g = torch.Generator().manual_seed(20261217)
    # 1. PRF known-answer test (CPU, and GPU if available)
    res["prf_cpu"] = prf.selftest("cpu")
    if device != "cpu":
        res["prf_gpu"] = prf.selftest(device)
    log("E0.1 PRF ok", res["prf_cpu"])

    # 2. Gumbel agreement closed form vs Monte Carlo
    worst = 0.0
    for V in (4, 12, 40):
        p, q = _rand_dist(g, 3, V), _rand_dist(g, 3, V)
        exact = C.gumbel_agreement(p, q)
        N = 200_000
        seeds = prf.seed_from_ints(777, torch.arange(N).repeat(3), torch.arange(3).repeat_interleave(N))
        u = prf.uniforms(seeds, V).view(3, N, V)
        G = -torch.log(-torch.log(u))
        a = torch.argmax(torch.log(p)[:, None, :] + G, -1)
        b = torch.argmax(torch.log(q)[:, None, :] + G, -1)
        mc = (a == b).double().mean(-1)
        se = torch.sqrt(exact * (1 - exact) / N)
        z = ((mc - exact).abs() / se).max().item()
        worst = max(worst, z)
    assert worst < 4.5, f"Gumbel agreement MC mismatch z={worst}"
    res["gumbel_mc_max_z"] = worst
    log("E0.2 Gumbel agreement formula vs MC ok, max z =", round(worst, 3))

    # 3. single-logit identity: Gumbel self-disagreement == TV, compared with the closed form
    #    TV = p_k (1-p_k)(e^d - 1) / (1 + p_k (e^d - 1)). Tolerance 1e-12 abs + 1e-6 rel
    #    (renormalisation rounding limits accuracy when p_k is tiny).
    p = _rand_dist(g, 16, 300)
    k = torch.randint(0, 300, (16,), generator=g)
    pk = p[torch.arange(16), k]
    errs = []
    for d in (0.01, 0.1, 1.0, 3.0):
        pp = C.single_logit_perturb(p, k, d)
        ed = math.expm1(d)
        tv_cf = pk * (1 - pk) * ed / (1 + pk * ed)
        dis = C.gumbel_disagreement(p, pp)
        bad = (dis - tv_cf).abs() > 1e-12 + 1e-6 * tv_cf
        errs.append(((dis - tv_cf).abs() / tv_cf).max().item())
        assert not bad.any(), f"single-logit identity violated at delta={d}: {errs}"
        e2 = ((1 - C.gumbel_agreement(p, pp)) - dis).abs()
        assert e2.max().item() < 1e-12, "agreement/disagreement inconsistent"
    res["single_logit_identity_max_relerr"] = max(errs)
    log("E0.3 single-logit identity ok", max(errs))

    # 4. Leviathan acceptance = 1 - TV and output law = P (MC)
    V = 10
    p, q = _rand_dist(g, 1, V)[0], _rand_dist(g, 1, V)[0]
    N = 400_000
    seeds = prf.seed_from_ints(4242, torch.arange(N), torch.zeros(N, dtype=torch.long))
    uu = prf.uniforms(seeds, 3 * V + 1)
    x = torch.argmax(torch.log(q) - torch.log(-torch.log(uu[:, :V])), -1)
    acc = uu[:, V] <= torch.clamp(p[x] / q[x], max=1.0)
    resid = (p - q).clamp_min(0); resid = resid / resid.sum()
    y = torch.argmax(torch.log(resid.clamp_min(1e-300)) - torch.log(-torch.log(uu[:, V + 1:2 * V + 1])), -1)
    out = torch.where(acc, x, y)
    emp_acc = acc.double().mean().item()
    exp_acc = C.leviathan_acceptance(p, q).item()
    counts = torch.bincount(out, minlength=V).double()
    chi2 = (((counts - N * p) ** 2) / (N * p)).sum().item()
    # chi-square upper tail with V-1 dof (Wilson-Hilferty)
    dof = V - 1
    zwh = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    pval = 0.5 * math.erfc(zwh / math.sqrt(2))
    assert abs(emp_acc - exp_acc) < 5 * math.sqrt(exp_acc * (1 - exp_acc) / N), "Leviathan acceptance mismatch"
    assert pval > 1e-4, f"Leviathan output law != P (chi2 p={pval})"
    res["leviathan"] = {"emp_acc": emp_acc, "exact_acc": exp_acc, "chi2_p": pval}
    log("E0.4 Leviathan ok", res["leviathan"])

    # 5. extraction estimators on synthetic distributions with known logits
    logits = torch.randn(10, 1500, generator=g, dtype=torch.float64) * 2.5
    pr, _ = C.reduce_topm(torch.softmax(logits, -1), 64)
    ck = X.checkpoint_grid(12)
    r = X.run_extraction(pr, 10, ck, [0.5], key=99, device=device, chunk=5)
    s = X.summarize(r, [0.1])
    e, w, fb = r["err"]["gumbel"], r["width"]["gumbel"], r["fallback"]["gumbel"]
    covered = ((e <= w / 2 + 1e-9) | (fb > 0) | torch.isnan(w)).all().item()
    assert covered, "Gumbel interval does not contain the truth"
    assert -1.3 < s["slope"]["gumbel"] < -0.7, f"gumbel slope {s['slope']['gumbel']}"
    assert -0.75 < s["slope"]["private"] < -0.3, f"private slope {s['slope']['private']}"
    res["extraction_synthetic"] = {"slope": s["slope"], "rounds_to_eps": s["rounds_to_eps"]}
    log("E0.5 extraction estimators ok", s["slope"])

    # 6. detectors under H0 (random token sequences independent of the keys) + KGW exact partition
    cfg = W.WMConfig(vocab=50000)
    n_txt = 400
    toks = torch.randint(0, 50000, (n_txt, 200), generator=g).tolist()
    pg = [W.detect_wmg(t, cfg)["pvalue"] for t in toks]
    kg = [W.detect_kgw(t, cfg, device=device) for t in toks]
    zk = [d["z"] for d in kg]
    rej = sum(p_ < 0.01 for p_ in pg) / n_txt
    rejk = sum(d["pvalue"] < 0.01 for d in kg) / n_txt
    mz = sum(zk) / n_txt
    sz = math.sqrt(sum((z - mz) ** 2 for z in zk) / n_txt)
    assert 0.0 <= rej <= 0.035, f"WM-G H0 rejection rate {rej}"
    assert 0.0 <= rejk <= 0.035, f"KGW (binomial) H0 rejection rate {rejk}"
    assert abs(mz) < 0.2 and 0.85 < sz < 1.15, f"KGW z under H0 mean={mz} sd={sz}"
    # generation -> detection consistency for the exact-partition KGW and for WM-G (toy LM)
    Vt = 3000
    cfg_t = W.WMConfig(vocab=Vt)
    tab = torch.randn(Vt, Vt, generator=g) * 2.0
    def run(rule):
        hist = torch.randint(0, Vt, (20, 8), generator=g)
        sid = torch.arange(20)
        for step in range(150):
            lp = torch.log_softmax(tab[hist[:, -1]], -1)
            hist = torch.cat([hist, rule(lp, hist, sid, step)[:, None]], 1)
        return [h[8:].tolist() for h in hist]
    det_k = sum(W.detect_kgw(t, cfg_t, device=device)["z"] >= 4 for t in run(W.kgw_rule(cfg_t, 7))) / 20
    det_g = sum(W.detect_wmg(t, cfg_t)["pvalue"] <= 3.17e-5 for t in run(W.wmg_rule(cfg_t))) / 20
    assert det_k >= 0.9 and det_g >= 0.9, f"watermark generation/detection inconsistent (kgw {det_k}, wmg {det_g})"
    res["detector_h0"] = {"wmg_rej_at_0.01": rej, "kgw_binom_rej_at_0.01": rejk, "kgw_z_mean": mz, "kgw_z_sd": sz,
                          "toy_detect_kgw": det_k, "toy_detect_wmg": det_g}
    log("E0.6 detectors H0 + generation/detection consistency ok", res["detector_h0"])
    write_json(out_path, res)
    return res


@torch.no_grad()
def model_tests(ctx, out_path: str) -> dict:
    """Real-model checks: tokenizer identity, batched vs single scoring, left-padded generation."""
    from . import models as M

    log, dev = ctx.log, ctx.device
    res = {}
    roles = [r for r in ("target", "d1", "d2") if r in ctx.cfg["models"]]
    hashes = {r: M.vocab_hash(ctx.tok(r)) for r in roles}
    assert len(set(hashes.values())) == 1, f"Qwen tokenizers differ: {hashes}"
    res["vocab_hash"] = hashes
    res["vtok"] = {r: ctx.vtok(r) for r in roles}
    log("E0.7 tokenizers identical", res["vtok"])

    role = "d1"
    tok, model = ctx.tok(role), ctx.model(role)
    vt = ctx.vtok(role)
    prompts = [M.chat_ids(tok, s) for s in ["Name three colors.", "Explain why the sky is blue in two sentences, please.", "Hi"]]
    greedy = lambda lp, full, sid, step: torch.argmax(lp, -1)
    sup = M.suppress_ids(tok)

    def tv_stats(xs, ys):
        tvs = torch.cat([(0.5 * (a.exp() - b.exp()).abs().sum(-1)).float().cpu() for a, b in zip(xs, ys)])
        return {"max": tvs.max().item(), "mean": tvs.mean().item(), "p99": tvs.quantile(0.99).item(), "n_pos": int(tvs.numel())}

    def check(m):
        single = [M.forward_logprobs(m, [p], vt, dev)[0] for p in prompts]
        batched = M.forward_logprobs(m, prompts, vt, dev)
        g_b = M.generate(m, prompts, 16, vt, dev, greedy, seq_ids=[0, 1, 2], suppress=sup)
        g_s = [M.generate(m, [p], 16, vt, dev, greedy, seq_ids=[0], suppress=sup)[0] for p in prompts]
        agree = sum(int(a == b) for x, y in zip(g_b, g_s) for a, b in zip(x, y)) / sum(len(x) for x in g_s)
        first_ok = all(x[0] == y[0] for x, y in zip(g_b, g_s))
        return single, batched, tv_stats(single, batched), agree, first_ok

    # (1) Implementation test in fp32 with TF32 disabled: batched (right padding) vs single scoring and
    #     left-padded generation must agree up to fp32 rounding. A padding/indexing bug gives TV >> 1e-3.
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        m32 = M.load_model(ctx.path_of(role), dev, dtype=torch.float32)
        s32, b32, st32, agree32, first32 = check(m32)
        del m32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()
    res["fp32_batched_vs_single_tv"] = st32
    res["fp32_generation_agreement"] = agree32
    log("E0.8a fp32 batched vs single", st32, "generation agreement", agree32)

    # (2) bf16 (the precision used by the experiments): reported, not gated. Batch-shape-dependent
    #     bf16 rounding (the B3 phenomenon) is out of scope; we report its size against the fp32 reference.
    s16, b16, st16, agree16, first16 = check(model)
    res["bf16_batched_vs_single_tv"] = st16
    res["bf16_single_vs_fp32_tv"] = tv_stats(s16, s32)
    res["bf16_batched_vs_fp32_tv"] = tv_stats(b16, s32)
    res["bf16_generation_agreement"] = agree16
    res["bf16_generation_first_token_equal"] = first16
    log("E0.8b bf16 (report only)", {k: res[k] for k in ("bf16_batched_vs_single_tv", "bf16_single_vs_fp32_tv",
                                                          "bf16_batched_vs_fp32_tv", "bf16_generation_agreement")})
    write_json(out_path, res)  # written before the gate so that a failure keeps the diagnostics

    assert st32["max"] < 1e-3, f"fp32 batched vs single scoring differ (max TV {st32['max']}): padding/indexing bug"
    assert first32, "fp32 left-padded batched generation: first greedy token differs from single-sequence generation"
    diff, agree = st32["max"], agree32
    log("E0.8 batched scoring/generation ok", diff, agree)
    write_json(out_path, res)
    return res
