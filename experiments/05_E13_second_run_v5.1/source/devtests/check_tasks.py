"""Developer checks of the E13 tasks on the CPU run (fake models), with independent code.
usage: check_tasks.py <fake server root> <results dir> <frozen E6 source dir> [mode, default: name of the results dir]"""
import json, math, os, sys
import numpy as np, torch
PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PKG)
import run_e13
from n1 import e9_core as C, exp_e13 as E, models as M, analysis_e13 as AN, prf
from n1.data import load as load_data, split
from n1.runtime import Ctx, Log, read_json, read_jsonl

base, out, e6src = sys.argv[1], sys.argv[2], sys.argv[3]
mode = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(out.rstrip("/"))
cfg = run_e13.load_cfg(mode, False); cfg["_dtype0"] = cfg.get("dtype", "bf16")
log = Log("/tmp/check_tasks.log")
ctx = Ctx({**cfg, "dtype": "fp32"}, base, out, "cpu", lambda *a: None)
data = load_data(PKG, cfg)
e = cfg["E13"]; ok = True
def chk(name, cond, info=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info)

def plain_lp(model, seq, allowed, temp):
    return torch.log_softmax(model(input_ids=torch.tensor([seq])).logits[0, -1][allowed].float() / temp, -1)

# ---- (a) committed texts: every token is the argmax of (target law, truncated in TP) + noise, recomputed by plain passes
for arm in ("A10", "TP", "OL"):
    A = E.arm_of(cfg, arm); tok, vt, allowed, inv = E.setup(ctx, A); T = ctx.model(A["target"]); Vp = len(allowed)
    recs = E.load_texts(out, data, A, "test")[:3]; bad = n = out_nuc = 0
    for r in recs:
        nz = C.text_noise(cfg["keys"]["e13"], A["code"], r["id"], A["alphas"], Vp, "cpu", e["n_new"])
        for t in range(0, e["n_new"], 3):
            lp = E.nucleus(plain_lp(T, r["prompt"] + r["gen"][:t], allowed, A["temp"])[None], A.get("top_p"))[0]
            j = int((lp + nz["full"][t]).argmax()); n += 1; bad += int(int(allowed[j]) != r["gen"][t]); out_nuc += int(lp[int(inv[r["gen"][t]])] == float("-inf"))
    chk(f"(a) {arm}: committed tokens = argmax(law + noise) by plain passes", bad <= max(1, n // 50), f"{bad}/{n} differ; outside kept set {out_nuc}")
    if arm == "TP":
        sup = np.mean([r["support"] for r in read_jsonl(os.path.join(out, "E13", "TP", "one.jsonl"))])
        chk("(a) TP: truncated support much smaller than the vocabulary", sup < 0.5 * Vp, f"mean support {sup:.1f} of {Vp}")

# ---- (b) standard-test reference: recompute lq, lp of the stored chains? chains are not stored: redo the sampling with the PRF
A = E.arm_of(cfg, "A10"); tok, vt, allowed, inv = E.setup(ctx, A); T = ctx.model("target"); sc = e["std"]
starts = list(range(0, e["n_new"] - sc["gamma"] - sc["every"] + 1, sc["every"]))
for d in A["drafters"]:
    Dm = ctx.model(d); recs = E.load_texts(out, data, A, "test"); st = {r["id"]: r for r in read_jsonl(os.path.join(out, "E13", "A10", f"std_{d}.jsonl"))}
    skey = E._seed(cfg["keys"]["e13"], A["code"], 0x57D, A["drafters"].index(d)); sup = set(M.suppress_ids(tok)); worst = 0.0; exact, emp = [], []
    for r in recs[:4]:
        chk(f"(b) {d}: starts stored", st[r["id"]]["starts"] == starts) if r is recs[0] else None
        for si, t in enumerate(starts):
            seq = r["prompt"] + r["gen"][:t]; beta, acc, cum = [], [], 1.0
            for k in range(sc["gamma"]):
                lqf = torch.log_softmax(Dm(input_ids=torch.tensor([seq])).logits[0, -1][:vt].float() / A["temp"], -1)
                lqf[list(sup)] = float("-inf"); lqf = lqf - torch.logsumexp(lqf, -1)
                u = prf.uniforms(prf.seed_from_ints(skey, torch.tensor([r["id"] * 1024 + t]), torch.tensor([k])), vt)[0]
                j = int((lqf.double() - torch.log(-torch.log(u))).argmax())
                lp = plain_lp(T, seq, allowed, A["temp"])
                if k == 0: exact.append(float(torch.minimum(lp.exp(), lqf[allowed].exp()).sum()))
                cum *= min(1.0, math.exp(float(lp[int(inv[j])]) - float(lqf[j]))); acc.append(cum); seq = seq + [j]
            tot = np.cumsum(acc)
            for g in sc["report"]:
                worst = max(worst, abs(tot[g - 1] - st[r["id"]][f"acc{g}"][si]))
            emp.append(st[r["id"]]["accept_first"][si])
    chk(f"(b) {d}: expected accepted tokens recomputed step by step with plain passes", worst < 2e-3, f"largest difference {worst:.2e}")
    ex_all, em_all = [], []                                      # the draft token is a sample from q: E min(1, p/q) = sum of min(p, q)
    for r in recs:
        for si, t in enumerate(starts):
            seq = r["prompt"] + r["gen"][:t]
            lqf = torch.log_softmax(Dm(input_ids=torch.tensor([seq])).logits[0, -1][allowed].float() / A["temp"], -1)
            ex_all.append(float(torch.minimum(plain_lp(T, seq, allowed, A["temp"]).exp(), lqf.exp()).sum())); em_all.append(st[r["id"]]["accept_first"][si])
    dv = np.array(em_all) - np.array(ex_all); z = dv.mean() / (dv.std(ddof=1) / math.sqrt(len(dv)))
    chk(f"(b) {d}: sampled drafts follow q (first-token acceptance against the exact value)", abs(z) < 4, f"sampled {np.mean(em_all):.3f}, exact {np.mean(ex_all):.3f}, z = {z:+.2f}, {len(dv)} starts")

# ---- (c) X12 contexts = contexts of the frozen E6a code (same prompts, same key)
sys.path.insert(0, e6src)
c6 = cfg["E6"]; its = split(data, e["x12"]["split"], c6["n_contexts_e6b"])
from n1 import exp_e6 as E6, coupling as CP, watermark as W
T = ctx.model("target"); tok = ctx.tok("target"); vt = ctx.vtok("target"); stops = M.suppress_ids(tok); mine = {r["id"]: r for r in read_jsonl(os.path.join(out, "X12", "qwen", "E6", "acceptance.jsonl"))}
dmax = 0.0
for b0 in range(0, len(its), c6["batch"]):                       # the lines of run_e6a that build the contexts, copied
    batch = its[b0:b0 + c6["batch"]]
    prompts = [M.chat_ids(tok, it["instruction"]) for it in batch]
    resp = M.generate(T, prompts, c6["n_new"], vt, "cpu", W.plain_rule(cfg["keys"]["sample"]), seq_ids=[it["id"] for it in batch], suppress=stops)
    seqs = [p + r for p, r in zip(prompts, resp)]
    poss = [E6._positions(it["id"], len(r), c6["positions_per_prompt"]) for it, r in zip(batch, resp)]
    abspos = [[len(p) + t for t in ps] for p, ps in zip(prompts, poss)]
    lpT = M.forward_logprobs(T, seqs, vt, "cpu", abspos)
    for i, it in enumerate(batch):
        red, _ = CP.reduce_topm(lpT[i][0:1].double().exp(), c6["m"])
        dmax = max(dmax, float((red[0] - torch.tensor(mine[it["id"]]["ctx_red"])).abs().max())); assert mine[it["id"]]["ctx_t"] == poss[i][0]
chk("(c) X12 contexts identical to those built by the E6a lines (float32 rounding apart)", dmax < 1e-6, f"largest difference {dmax:.1e} over {len(its)} contexts")
S6 = read_json(os.path.join(out, "X12", "qwen", "E6", "extraction_summary.json"))
chk("(c) X12 summary has the E6b fields", all(k in S6["primary"] for k in ("rounds_to_eps", "ratio_private_over", "slope")) and S6["n_contexts"] == len(its))

# ---- (d) budget T5: independent loop
S = read_json(os.path.join(out, "summary_e13.json")); arm = AN.Arm(cfg, out, "A10"); G = arm.gini(); m = arm.trees["d2"]; worst = 0.0
for ri, r in enumerate(arm.rules):
    k = AN.price(r)
    if not math.isfinite(k): continue
    for si, n in enumerate(arm.sizes):
        tot = 0.0
        for i in range(m.shape[0]):
            for t in range(arm.n_new - n + 1):
                tot += sum(-math.log(1 - G[i, t + j] / k) for j in range(int(m[i, ri, t, si])))
        worst = max(worst, abs(tot / (m.shape[0] * (arm.n_new - n + 1)) - S["arms"]["A10"]["budget_T5"]["d2"][r][str(n)]["mean"]))
chk("(d) budget: loop recomputation equals the summary", worst < 1e-9, f"largest difference {worst:.1e}")
rat = max(v[str(n)]["ratio"] for d in S["arms"]["A10"]["budget_T5"].values() for r, v in d.items() if r != "full" for n in arm.sizes)
chk("(d) budget: bound 2 + ln N never exceeded on these data", rat <= 1.0, f"largest mean/bound {rat:.3f}")

# ---- (e) throughput: one cell by hand
th = S["throughput"]; ms = th["timing"]["ms"]; d, r, dl = "d1", "ssg0.2", 50
tpr = S["arms"]["A10"]["trees"][d]["sizes"]; best = max(((1000 * tpr[str(n)]["tokens_per_round"][r] / (n * ms[d]["1"] + ms["target"][str(n)] + 2 * dl + ms["noise_per_position"]["one_price"] * tpr[str(n)]["tokens_per_round"][r]), n) for n in arm.sizes))
got = th["drafters"][d]["delays"][str(dl)][r]
chk("(e) throughput cell recomputed by hand", abs(best[0] - got["tokens_per_s"]) < 1e-9 and best[1] == got["best_N"], f"{best[0]:.3f} tokens/s at N={best[1]}")

# ---- (f) one-token statistics: the E13 function equals the tested E9 function on the keys they share
g = torch.Generator().manual_seed(2); lp = torch.log_softmax(torch.randn(3, 8, 50, generator=g) * 2, -1); lq = torch.log_softmax(lp + torch.randn(3, 8, 50, generator=g), -1)
al = [0.5, 0.2]; nz = [C.text_noise(5, 1, b, al, 50, "cpu", 8) for b in range(3)]; names = C.rule_names(al)
noise = {k: (None if k == "none" else torch.stack([z[k] for z in nz])) for k in names}; y = (lp + noise["full"]).argmax(-1); cal = {"d": {r: (1.1, 0.0 if r == "none" else 0.7) for r in names}}
o9 = C.one_step(lp, {"d": lq}, noise, al, cal, y, [1, 2, 4]); o13, _ = E.one_step13(lp, {"d": lq}, noise, al, cal, y, [1, 2, 4], True)
chk("(f) one-token statistics equal to the E9 function on shared keys", all(torch.allclose(o9[k].double(), o13[k].double(), atol=1e-6) for k in o9), f"{len(o9)} keys")

# ---- (g) full-precision arm: same texts, noise and calibration as its source; rule subset in the right order
fp = AN.Arm(cfg, out, "FP"); src = AN.Arm(cfg, out, "A10"); rs = [src.rules.index(r) for r in fp.rules]
same = all(np.array_equal(fp.trees[d], src.trees[d][: len(fp.ids)][:, rs]) for d in fp.trees)
chk("(g) FP arm reads the source texts", fp.ids == src.ids[: len(fp.ids)] and fp.rules == cfg["E13"]["arms"]["FP"]["rules"])
print("      FP trees identical to source trees:", same, "(expected True only when both run in the same precision)")

# ---- (h) ideal-drafter arm: with everything shared and exact arithmetic, every drafted token is accepted
idl = AN.Arm(cfg, out, "ID"); mi = idl.trees["target"]; jf = idl.rules.index("full"); t = np.arange(idl.n_new)[None, :, None]
want = np.minimum(np.array(idl.sizes)[None, None, :], idl.n_new - t)
share = float((mi[:, jf] != want).mean())
chk("(h) ID arm, everything shared: accepted tokens = min(tree size, tokens left)", share <= (0.0 if cfg.get("dtype") == "fp32" else 0.1), f"mismatch share {share:.4f}")
zz = S["arms"]["ID"]["checks"]["tree_first_node_vs_one_step|target"]
chk("(h) ID arm: first node of the tree = exact one-token value of an ideal drafter", all(abs(v["mean_diff"]) < 1e-3 or abs(v["z"] or 0) < 4 for v in zz.values()),
    str({r: (round(v["tree"], 4), round(v["one_step"], 4)) for r, v in zz.items()}))
mono = all(S["arms"]["ID"]["trees"]["target"]["sizes"][str(n)]["tokens_per_round"][a] <= S["arms"]["ID"]["trees"]["target"]["sizes"][str(n)]["tokens_per_round"][b] + 1e-9
           for n in idl.sizes for a, b in zip(idl.rules[:-1], idl.rules[1:]))
print("      ID arm: tokens per round increase with the price at every tree size:", mono)
bd = S["arms"]["ID"]["budget_T5"]["target"]; rat = max(v[str(n)]["ratio"] for r, v in bd.items() if r != "full" for n in idl.sizes)
chk("(h) ID arm: budget bound 2 + ln N not exceeded by the ideal drafter", rat <= 1.0, f"largest mean/bound {rat:.3f}")
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
