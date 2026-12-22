"""Exercise run_e8's REAL code path locally with stub models (no weights, no GPU).
Catches the class of bug that only appears on the server: missing names, wrong
signatures, bad path resolution. Run: python3 tools/test_e8_dryrun.py"""
import os, sys, json, types, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n1 import models as M, run_e8
from n1.runtime import Log

V = 512
class FakeTok:
    def __init__(self): self.eos_token_id = 0; self.all_special_ids = [0]
    def __len__(self): return V
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True): return [1, 2, 3]
    def convert_tokens_to_ids(self, t): return 0
    def get_vocab(self): return {str(i): i for i in range(V)}
class FakeOut:
    def __init__(self, logits): self.logits = logits
class FakeEmb:
    def __init__(self): self.weight = torch.zeros(V, 8)
class FakeModel:
    def __init__(self): self.device = "cpu"
    def __call__(self, input_ids=None, use_cache=False, **kw):
        n = input_ids.shape[1]
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 10000)
        return FakeOut(torch.randn(1, n, V, generator=g))
    def get_output_embeddings(self): return FakeEmb()
    def eval(self): return self
    def parameters(self): return iter([])

def main():
    M.discover_model = lambda root, pat: f"/fake/{pat}"
    M.load_tokenizer = lambda p, retries=3: FakeTok()
    M.load_model = lambda p, dev, dtype=None, retries=3: FakeModel()
    M.suppress_ids = lambda tok: []
    M.chat_ids = lambda tok, instr: [1, 2, 3]
    M.generate = lambda model, prompts, max_new, vtok, device, rule, seq_ids=None, suppress=None: [[5, 6, 7, 8]]
    out = "/tmp/e8_dryrun"
    os.system(f"rm -rf {out}"); os.makedirs(out, exist_ok=True)
    cfg = {"V": V, "m": 16, "K": 5, "rounds": 256, "log2_max": 8, "n_contexts": 3,
           "seed_base": 24264, "eps": [0.1], "slope_from": 32, "chunk": 128,
           "n_new": 8, "roles": ["target", "olmo"], "audit_rounds": 128, "audit_contexts": 3}
    s = run_e8.run_real(out, cfg, base=".", log=Log(os.path.join(out, "dry.log")))
    assert set(s) == {"target", "olmo"}, s
    for role, v in s.items():
        assert "H9" in v and "H10" in v and "winner_agreement" in v, v
        a = v["audit"]
        assert a["topm_rounds_checked"] == cfg["rounds"] * cfg["n_contexts"], a
        assert a["topm_rounds_exact"] == a["topm_rounds_checked"], a
        assert a["full_rounds_exact"] == a["full_rounds_checked"] > 0, a
        assert v["winner_agreement"]["rate"] == 1.0, v
    assert os.path.exists(os.path.join(out, "E8_summary_all.json"))
    print("DRYRUN OK — real path executed for roles:", list(s), "| H9:", {k: v["H9"] for k, v in s.items()})

if __name__ == "__main__":
    main()
