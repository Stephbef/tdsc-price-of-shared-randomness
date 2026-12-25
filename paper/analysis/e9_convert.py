#!/usr/bin/env python3
"""E9, step 0: convert the raw tree files (torch) to NumPy, and check that each final file equals its saved batches.
usage: e9_convert.py <extracted archive dir> <out dir>"""
import os, sys, glob, json, numpy as np, torch
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for d in ("d1", "d2"):
    for T in ("T1000", "T700"):
        z = torch.load(f"{src}/results/e9/E9/tree_{d}_{T}.pt"); m = z["m"].numpy()
        parts = {}
        for f in glob.glob(f"{src}/results/e9/E9/tree_{d}_{T}/part_*.pt"):
            p = torch.load(f)
            for i, tid in enumerate(p["ids"]): parts[tid] = p["m"][i].numpy()
        same = all((parts[t] == m[i]).all() for i, t in enumerate(z["ids"])) and len(parts) == len(z["ids"])
        np.savez_compressed(f"{out}/tree_{d}_{T}.npz", m=m, ids=np.array(z["ids"]), sizes=np.array(z["sizes"]), rules=np.array(z["rules"]), n_new=z["n_new"], seconds=z["seconds"])
        print(d, T, "shape", m.shape, "rules", z["rules"], "sizes", z["sizes"], "n_new", z["n_new"], "final == batches:", same, "seconds", round(z["seconds"]))
