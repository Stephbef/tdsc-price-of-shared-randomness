"""Developer tool: give the tiny fake Qwen2 models real context dependence, so that CPU tests exercise peaked laws,
drafters of different quality and the negative control of the mask check. Not used on the server.

python3 devtools/train_fake.py <fake root> <package dir>
"""
import json
import os
import sys
import time

import torch

root, pkg = sys.argv[1], sys.argv[2]
sys.path.insert(0, pkg)
from n1 import models as M  # noqa: E402

torch.set_num_threads(2)
mroot = os.path.join(root, "B3_run", "models")
data = json.load(open(os.path.join(pkg, "data", "n1_data.json")))["splits"]
tok = M.load_tokenizer(os.path.join(mroot, "Qwen2.5-7B-Instruct"))
seqs = []
for it in data["human_confirm"][:700] + data["human_pilot"][:300]:
    ids = (M.chat_ids(tok, it["instruction"][:150]) + tok.encode(it["response"], add_special_tokens=False))[:160]
    if len(ids) > 40:
        seqs.append(ids)
print(len(seqs), "training sequences")
for name, steps, seed in (("Qwen2.5-7B-Instruct", 700, 0), ("Qwen2.5-1.5B-Instruct", 260, 1), ("Qwen2.5-0.5B-Instruct", 90, 2)):
    path = os.path.join(mroot, name)
    m = M.load_model(path, "cpu", dtype=torch.float32)
    for p in m.parameters():
        p.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for s in range(steps):
        idx = torch.randint(0, len(seqs), (24,), generator=g).tolist()
        L = max(len(seqs[i]) for i in idx)
        ids = torch.zeros((24, L), dtype=torch.long)
        lab = torch.full((24, L), -100, dtype=torch.long)
        am = torch.zeros((24, L), dtype=torch.long)
        for b, i in enumerate(idx):
            ids[b, :len(seqs[i])] = torch.tensor(seqs[i]); lab[b, :len(seqs[i])] = torch.tensor(seqs[i]); am[b, :len(seqs[i])] = 1
        loss = m(input_ids=ids, attention_mask=am, labels=lab).loss
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    m.save_pretrained(path, safe_serialization=True)
    print(f"{name}: {steps} steps, final loss {float(loss):.3f}, {time.time() - t0:.0f}s")
