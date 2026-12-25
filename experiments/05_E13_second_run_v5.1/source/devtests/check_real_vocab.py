"""Developer check at the real vocabulary size (151,936 embeddings, 151,643 allowed tokens): shapes, memory, finite values,
and trees == brute force, with tiny random models. usage: check_real_vocab.py"""
import os, sys, time, resource
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from n1 import e9_core as C, exp_e13 as E
from transformers import Qwen2Config, Qwen2ForCausalLM
torch.manual_seed(1); VT = 151936
mk = lambda: Qwen2ForCausalLM(Qwen2Config(vocab_size=VT, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                         num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True)).eval()
T, D = mk(), mk()
with torch.no_grad():
    T.model.embed_tokens.weight.mul_(6.0); D.model.embed_tokens.weight.copy_(T.model.embed_tokens.weight + 0.3 * torch.randn_like(T.model.embed_tokens.weight))
allowed = torch.cat([torch.arange(0, 151643)]); Vp = len(allowed); AL = [0.8, 0.65, 0.5, 0.35, 0.2, 0.1]; names = C.rule_names(AL)
n_new, nmax, sizes = 16, 8, [1, 2, 4, 8]; t0 = time.time()
g = torch.Generator().manual_seed(4); prompts = [torch.randint(0, Vp, (9,), generator=g).tolist() for _ in range(2)]
gens, nzs = [], []
for b, p in enumerate(prompts):                                  # committed texts, top-p 0.95, written token by token
    nz = C.text_noise(99, 1095, b, AL, Vp, "cpu", n_new + nmax); seq, gg = list(p), []
    for t in range(n_new):
        lp = E.nucleus(torch.log_softmax(T(input_ids=torch.tensor([seq])).logits[0, -1][allowed].float(), -1)[None], 0.95)[0]
        j = int((lp + nz["full"][t]).argmax()); gg.append(j); seq.append(j)
    gens.append(gg); nzs.append(nz)
print(f"texts written, {time.time() - t0:.0f}s; public parts finite:", all(bool(torch.isfinite(z[k]).all()) for z in nzs for k in names[1:]),
      "| ranges", {k: (round(float(nzs[0][k].min()), 1), round(float(nzs[0][k].max()), 1)) for k in names[1:]})
lp = E.nucleus(C.tf_logprobs(T, prompts, gens, allowed, 1.0, "cpu"), 0.95); lq = C.tf_logprobs(D, prompts, gens, allowed, 1.0, "cpu")
noise = {k: (None if k == "none" else torch.stack([z[k][:n_new] for z in nzs])) for k in names}; y = torch.tensor(gens)
cal = {"d": {r: (1.0, 0.0 if r == "none" else 0.7) for r in names}}
o, gi = E.one_step13(lp, {"d": lq}, noise, AL, cal, y, [1, 2, 4, 8], False)
print("one-token statistics finite under truncation:", all(bool(torch.isfinite(v).all()) for v in o.values()), "| tf_match", float(o["tf_match"].mean()), "| mean support", float(o["support"].mean()))
lp2 = C.tf_logprobs(T, prompts, gens, allowed, 1.0, "cpu"); o2, _ = E.one_step13(lp2, {"d": lq}, noise, AL, cal, y, [1, 2, 4, 8], True)
print("untruncated: finite", all(bool(torch.isfinite(v).all()) for v in o2.values()), "| KL ratios to KL/alpha (16 positions x 2 texts, noisy):", {f"{a:g}": round(float(o2[f"kl|d|ssg{a:g}"].mean() / (o2["kl|d"].mean() / a)), 2) for a in AL})
ids, am = C.pad_right([p + gg for p, gg in zip(prompts, gens)], "cpu"); plen = torch.tensor([len(p) for p in prompts]); starts = torch.arange(n_new)[None].expand(2, n_new).contiguous(); bad = n = 0
for r in ("none", "ssg0.65", "ssg0.1", "full"):
    pub = None if r == "none" else torch.stack([z[r] for z in nzs]); u, w = (1.1, 0.0) if r == "none" else (1.3, 0.8)
    m = C.build_trees(D, ids, am, plen, starts, y, pub, torch.arange(2), u, w, 1.0, allowed, nmax, sizes)
    for q in (0, 5, 11):
        ref, _ = C.brute_tree(D, prompts[0], gens[0], y[0], q, None if pub is None else pub[0], u, w, 1.0, allowed, nmax, sizes, "cpu"); n += 1; bad += int(ref != m[0, q].tolist())
print(f"trees at real vocabulary size == brute force: {n - bad}/{n}")
lpc = torch.randn(4, 16).clamp(max=0) - 1; print("standard-test expectation finite:", bool(torch.isfinite(E.std_expected(lpc, lpc - 0.3)).all()))
print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, total {time.time() - t0:.0f}s")
