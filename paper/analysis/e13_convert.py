#!/usr/bin/env python3
"""E13, step 0: convert the raw tree files and the extraction errors (torch) to NumPy, and check that each final tree
file equals its saved batches. usage: e13_convert.py <extracted archive dir> <out dir>"""
import os, sys, glob, numpy as np, torch
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); R = f"{src}/results/e13"
for f in sorted(glob.glob(f"{R}/E13/*/tree_*.pt")):
    arm, d = f.split("/")[-2], os.path.basename(f)[5:-3]; z = torch.load(f); m = z["m"].numpy(); parts = {}
    for g in glob.glob(f"{R}/E13/{arm}/tree_{d}/part_*.pt"):
        p = torch.load(g)
        for i, tid in enumerate(p["ids"]): parts[tid] = p["m"][i].numpy()
    same = len(parts) == len(z["ids"]) and all((parts[t] == m[i]).all() for i, t in enumerate(z["ids"]))
    np.savez_compressed(f"{out}/tree_{arm}_{d}.npz", m=m, ids=np.array(z["ids"]), sizes=np.array(z["sizes"]), rules=np.array(z["rules"]), n_new=z["n_new"])
    print(arm, d, "shape", m.shape, "rules", z["rules"], "final == batches:", same)
for fam in ("qwen", "olmo"):
    x = torch.load(f"{R}/X12/{fam}/E6/extraction_raw.pt")
    np.savez_compressed(f"{out}/x12_{fam}.npz", checkpoints=np.array(x["checkpoints"]), **{"err_" + k: v.numpy() for k, v in x["err"].items()}, **{"fb_" + k: v.numpy() for k, v in x["fallback"].items()})
    print(fam, "checkpoints", len(x["checkpoints"]), x["checkpoints"][0], x["checkpoints"][-1], {k: tuple(v.shape) for k, v in x["err"].items()}, "nan:", {k: int(torch.isnan(v).sum()) for k, v in x["err"].items()})
