"""Build the frozen splits from databricks-dolly-15k.jsonl (run once, before freezing).

Usage: python3 tools/build_data.py <dolly.jsonl> <out.json>
"""
import hashlib
import json
import random
import sys

PROMPT_CATS = {"open_qa", "general_qa", "brainstorming", "creative_writing"}
SEED = 20261217
SIZES = {"test": 32, "pilot": 300, "confirm": 1000, "attacker_pilot": 150, "attacker_confirm": 500}
HUMAN = {"human_pilot": 300, "human_confirm": 1000}


def main(src, out):
    raw = open(src, "rb").read()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    for i, r in enumerate(rows):
        r["id"] = i
    prompts = [r for r in rows if r.get("category") in PROMPT_CATS and not (r.get("context") or "").strip()
               and 8 <= len(r["instruction"].strip()) <= 400]
    rng = random.Random(SEED)
    rng.shuffle(prompts)
    splits, k = {}, 0
    for name, n in SIZES.items():
        splits[name] = [{"id": r["id"], "instruction": r["instruction"].strip(), "category": r["category"]} for r in prompts[k:k + n]]
        k += n
    used = {r["id"] for v in splits.values() for r in v}
    # human negatives: long human responses; instruction length bounded like the prompts (a few dolly
    # instructions are >10k characters, which would blow up padded batches and the judge prompts)
    humans = [r for r in rows if len((r.get("response") or "").strip()) >= 600 and r["id"] not in used
              and 8 <= len(r["instruction"].strip()) <= 400]
    rng2 = random.Random(SEED + 1)
    rng2.shuffle(humans)
    j = 0
    for name, n in HUMAN.items():
        splits[name] = [{"id": r["id"], "instruction": r["instruction"].strip(), "response": r["response"].strip(),
                         "category": r["category"]} for r in humans[j:j + n]]
        j += n
    reserve_prompts = len(prompts) - k
    meta = {"source": "databricks-dolly-15k (CC BY-SA 3.0)", "source_sha256": hashlib.sha256(raw).hexdigest(),
            "n_rows": len(rows), "n_prompt_pool": len(prompts), "n_human_pool": len(humans), "seed": SEED,
            "reserve_prompts_never_used": reserve_prompts, "reserve_humans_never_used": len(humans) - j,
            "sizes": {k_: len(v) for k_, v in splits.items()}}
    json.dump({"meta": meta, "splits": splits}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
