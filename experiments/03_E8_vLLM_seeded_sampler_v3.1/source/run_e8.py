"""E8 — Offline attack on vLLM's current hash-derived seeded Gumbel noise.
Self-contained: one process. Generates target transcripts on GPU using the
documented murmur3 Gumbel noise (vllm_murmur_vec), then an attacker that knows
the request seed recomputes the noise and extracts logits with the validated
Gumbel-closure estimator (same as E3/E7). No real vLLM server, no third party.

H9  bit-exactness: the uniforms computed on the GPU (torch) equal the CPU (numpy)
    reference for >= 99.999% of (position, token) entries.
H10 fast extraction: with the seed known, median-abs-error slope <= -0.8 and the
    error at n_max is < the unseeded baseline by >= 3x; unseeded slope >= -0.65.

Usage: python -m n1.run_e8 --out DIR [--synth] (synth builds a peaked toy model
on CPU for a smoke test; real mode loads the models named in the config)."""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np, torch
from . import extraction as X
from .exp_e6 import _closure_extract, _positions
from . import vllm_murmur_vec as vmv, vllm_murmur as vm

def _gen_seed(a, b): return int((((a & 0xFFFFFFFFFFFFFFFF) * 0x9E3779B97F4A7C15) ^ (b & 0xFFFFFFFFFFFFFFFF)) & 0x3FFFFFFFFFFFFFFF)

def run(out_dir, cfg, get_logits, device, log=print):
    """Server side (GPU): full-vocabulary hash noise -> emitted token.
    Attacker side (CPU): recomputes the hash for the CANDIDATE SET only (all it needs),
    plus a sampled full-vocabulary audit for bit-exactness. Checkpointed per context."""
    import time as _time
    os.makedirs(os.path.join(out_dir, "E8"), exist_ok=True)
    ckpt_path = os.path.join(out_dir, "E8", "checkpoint.pt")
    V = cfg["V"]; m = cfg["m"]; K = cfg["K"]; R = cfg["rounds"]
    ck = [c for c in X.checkpoint_grid(cfg["log2_max"]) if c <= R]
    n_ctx = cfg["n_contexts"]; base = cfg["seed_base"]
    audit_rounds = min(int(cfg.get("audit_rounds", 256)), R)
    audit_contexts = int(cfg.get("audit_contexts", 10))  # full-vocabulary audit on the first N contexts
    pos = np.arange(R, dtype=np.int64)
    err_seed = torch.full((n_ctx, len(ck), K - 1), float("nan"), dtype=torch.float64)
    err_uns = torch.full((n_ctx, len(ck), K - 1), float("nan"), dtype=torch.float64)
    audit = {"full_rounds_checked": 0, "full_rounds_exact": 0,
             "topm_rounds_checked": 0, "topm_rounds_exact": 0,
             "winner_checked": 0, "winner_agree": 0}
    c0 = 0
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, weights_only=False)
        if st.get("ck") == ck and st.get("n_ctx") == n_ctx:
            err_seed, err_uns, audit, c0 = st["err_seed"], st["err_uns"], st["audit"], st["next_ctx"]
            log(f"E8 resuming at context {c0}/{n_ctx}")
    t_start = _time.time()
    for c in range(c0, n_ctx):
        logits = get_logits(c).to(torch.float64)
        lpf = torch.log_softmax(logits, 0)
        top = torch.topk(lpf, m).indices
        true_gap = (lpf[top][1:K] - lpf[top][0])
        req = _gen_seed(base, c)
        top_np = top.cpu().numpy().astype(np.uint32)
        posidx = {int(t): i for i, t in enumerate(top.tolist())}
        logits_dev = logits.to(device).to(torch.float32)
        g_top = torch.empty((R, m), dtype=torch.float64)
        Yl = torch.empty(R, dtype=torch.long)
        chunk = cfg.get("chunk", 2048)
        for s in range(0, R, chunk):
            e = min(R, s + chunk)
            # --- server (GPU): full-vocabulary noise, emitted token ---
            u_t = _uniform_block_torch(req, pos[s:e], V, device)
            g_t = -torch.log(-torch.log1p(-u_t))
            y_gpu = (logits_dev[None, :] + g_t).argmax(1).cpu().numpy()
            # --- attacker (CPU): candidate columns only, every round ---
            u_cols = vmv.uniform_cols(req, pos[s:e], top_np)
            g_cols = vmv.gumbel_block(u_cols)
            g_top[s:e] = torch.from_numpy(g_cols.astype(np.float64))
            # bit-exactness on the candidate columns, every round
            gpu_cols = u_t[:, top.to(u_t.device)].detach().cpu().numpy()
            n_ok = int((gpu_cols == u_cols).all(axis=1).sum())
            audit["topm_rounds_checked"] += (e - s); audit["topm_rounds_exact"] += n_ok
            # sampled full-vocabulary audit (first audit_rounds of each context)
            if s < audit_rounds and c < audit_contexts:
                a_e = min(e, audit_rounds)
                u_np = vmv.uniform_block(req, pos[s:a_e], V)
                eq = (u_t[: a_e - s].detach().cpu().numpy() == u_np).all(axis=1)
                audit["full_rounds_checked"] += (a_e - s); audit["full_rounds_exact"] += int(eq.sum())
                y_np = (logits.cpu().numpy().astype(np.float32)[None, :] + vmv.gumbel_block(u_np)).argmax(1)
                audit["winner_checked"] += (a_e - s)
                audit["winner_agree"] += int((y_gpu[: a_e - s] == y_np).sum())
            Yl[s:e] = torch.tensor([posidx.get(int(v), m) for v in y_gpu], dtype=torch.long)
            del u_t, g_t
        for ci, (lo, hi) in enumerate(_closure_extract(g_top, Yl, K, ck)):
            ok = torch.isfinite(lo) & torch.isfinite(hi)
            est = torch.where(ok, 0.5 * (lo + hi), torch.tensor(float("nan"), dtype=torch.float64))
            err_seed[c, ci] = (est - true_gap).abs()
        for ci, nck in enumerate(ck):
            cc = torch.bincount(Yl[:nck], minlength=m + 1).double()
            e_ = torch.log((cc[1:K] + 0.5) / (cc[0] + 0.5))
            err_uns[c, ci] = (e_ - true_gap).abs()
        torch.save({"err_seed": err_seed, "err_uns": err_uns, "audit": audit,
                    "next_ctx": c + 1, "ck": ck, "n_ctx": n_ctx}, ckpt_path)
        done = c + 1 - c0
        if (c + 1) % 5 == 0 or c + 1 == n_ctx:
            el = _time.time() - t_start; eta = el / max(done, 1) * (n_ctx - (c + 1))
            log(f"E8 {c+1}/{n_ctx} ctx, {el/60:.1f} min elapsed, ETA {eta/60:.1f} min, "
                f"full-audit {audit['full_rounds_exact']}/{audit['full_rounds_checked']}, "
                f"cand {audit['topm_rounds_exact']}/{audit['topm_rounds_checked']}")
    res = {"err": {"seeded": err_seed, "private": err_uns}, "fallback": {}, "checkpoints": ck}
    prim = X.summarize(res, cfg["eps"], slope_from=cfg["slope_from"], n_gaps=K - 1)
    ms = torch.nanmedian(err_seed.permute(1, 0, 2).reshape(len(ck), -1), 1).values
    mu = torch.nanmedian(err_uns.permute(1, 0, 2).reshape(len(ck), -1), 1).values
    ratio = float(mu[-1] / ms[-1]) if ms[-1] > 0 else float("inf")
    wrate = audit["winner_agree"] / max(audit["winner_checked"], 1)
    summ = {"audit": audit,
            "bit_exact_full_vocab_rounds": f"{audit['full_rounds_exact']}/{audit['full_rounds_checked']}",
            "bit_exact_candidate_rounds": f"{audit['topm_rounds_exact']}/{audit['topm_rounds_checked']}",
            "winner_agreement": {"agree": audit["winner_agree"], "total": audit["winner_checked"], "rate": wrate},
            "slope_seeded": prim["slope"]["seeded"], "slope_unseeded": prim["slope"]["private"],
            "err_at_max": {"seeded": float(ms[-1]), "unseeded": float(mu[-1]), "ratio_unseeded_over_seeded": ratio},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    H9 = (audit["full_rounds_exact"] == audit["full_rounds_checked"] and audit["full_rounds_checked"] > 0
          and audit["topm_rounds_exact"] == audit["topm_rounds_checked"] and wrate >= 0.99999)
    H10 = (prim["slope"]["seeded"] <= -0.8) and (ratio >= 3.0) and (prim["slope"]["private"] >= -0.65)
    summ["H9"] = bool(H9); summ["H10"] = bool(H10)
    json.dump(summ, open(os.path.join(out_dir, "E8", "summary.json"), "w"), indent=1)
    torch.save(res, os.path.join(out_dir, "E8", "raw.pt"))
    log(f"E8 H9={H9} H10={H10} slopes seed {prim['slope']['seeded']:.3f} "
        f"unseed {prim['slope']['private']:.3f} ratio {ratio:.2f}")
    return summ


def _uniform_block_torch(seed, positions, V, device):
    M = 0xFFFFFFFF
    def u32(x): return x & M
    def rotl(v, s): return u32((v << s) | (v >> (32 - s)))
    def mix(h, key):
        key = u32(key * 0xCC9E2D51); key = rotl(key, 15); key = u32(key * 0x1B873593)
        h = u32(h ^ key); h = rotl(h, 13); return u32(h * 5 + 0xE6546B64)
    def fmix(h):
        h = u32(h ^ (h >> 16)); h = u32(h * 0x85EBCA6B); h = u32(h ^ (h >> 13)); h = u32(h * 0xC2B2AE35); return u32(h ^ (h >> 16))
    seed = int(seed)
    ids = torch.arange(V, dtype=torch.int64, device=device)[None, :]
    p = (torch.as_tensor(positions, dtype=torch.int64, device=device) & M)[:, None]
    R = p.shape[0]
    h = torch.zeros((R, V), dtype=torch.int64, device=device)
    h = mix(h, torch.full((R, V), seed & M, dtype=torch.int64, device=device))
    h = mix(h, torch.full((R, V), (seed >> 32) & M, dtype=torch.int64, device=device))
    h = mix(h, p.expand(R, V))
    h = mix(h, ids.expand(R, V))
    r = fmix(u32(h ^ 16))
    hi = (r >> 16).to(torch.float32); lo = (r & 0xFFFF).to(torch.float32)
    return hi * 1.52587890625e-05 + (lo + 0.5) * 2.3283064365386963e-10

def run_real(out_dir, cfg_e8, base, log):
    """Real-model E8 for one or more target roles, reusing the frozen harness loaders."""
    import time as _t
    from .runtime import Ctx, read_json
    from . import models as M, watermark as W, prf
    from .data import load as data_load, split as data_split
    base_cfg = read_json(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "base.json"))
    PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full = data_load(PKG, base_cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = Ctx(base_cfg, base, out_dir, dev, log)
    summaries = {}
    for role in cfg_e8["roles"]:
        items = data_split(full, base_cfg["splits"]["prompts"], cfg_e8["n_contexts"])
        tok = ctx.tok(role); T = ctx.model(role); vt = ctx.vtok(role)
        stops = M.suppress_ids(tok)
        cfg = dict(cfg_e8); cfg["V"] = T.get_output_embeddings().weight.shape[0]
        cache = {}
        for c, it in enumerate(items):
            p_ = M.chat_ids(tok, it["instruction"])
            r = M.generate(T, [p_], cfg_e8["n_new"], vt, dev, W.plain_rule(base_cfg["keys"]["sample"]),
                           seq_ids=[it["id"]], suppress=stops)[0]
            t = _positions(it["id"], len(r), 1)[0] if len(r) else 0
            ids = torch.tensor([p_ + r[:t]], dtype=torch.long, device=dev)
            with torch.no_grad():
                lg = T(input_ids=ids, use_cache=False).logits[0, -1, :].double()
            cache[c] = lg.cpu()
        log(f"E8[{role}] cached {len(cache)} contexts; extracting")
        summaries[role] = run(os.path.join(out_dir, role), cfg, lambda c: cache[c], dev, log=log)
        ctx.free(role)
    import json as _j
    _j.dump(summaries, open(os.path.join(out_dir, "E8_summary_all.json"), "w"), indent=1)
    allH9 = all(v["H9"] for v in summaries.values()); allH10 = all(v["H10"] for v in summaries.values())
    log(f"E8 ALL roles: H9={allH9} H10={allH10}")
    return summaries

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="e8", choices=["e8", "e8test"])
    ap.add_argument("--base", default=".")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--config", default=None); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = {"V": 4000, "m": 64, "K": 5, "rounds": 32768, "log2_max": 15, "n_contexts": 200,
           "seed_base": 24264, "eps": [0.1, 0.05, 0.02], "slope_from": 256, "chunk": 2048,
           "n_new": 64, "roles": ["target", "olmo"]}
    cfgfile = a.config or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", a.mode + ".json")
    if os.path.exists(cfgfile): cfg.update(json.load(open(cfgfile)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.synth or a.mode == "e8test":
        g = torch.Generator().manual_seed(0); V = cfg["V"]
        base = torch.cat([torch.tensor([6.0]), -1.1 * torch.log(torch.arange(2, V + 1, dtype=torch.float64))])
        perms = [torch.randperm(V, generator=g) for _ in range(cfg["n_contexts"])]
        run(a.out, cfg, lambda c: base[perms[c]], dev)
    else:
        from .runtime import Log
        run_real(a.out, cfg, a.base, Log(os.path.join(a.out, "e8.log")))
