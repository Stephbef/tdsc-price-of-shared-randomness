"""Create a CPU test copy of the server tree:  <root>/B3_run/models/<name>/ with tiny random
Qwen2 / OLMo-2 models, plus a fake dolly jsonl.  If real tokenizer directories are given
(--qwen-tok-small, --qwen-tok-large), they are used instead of the synthetic tokenizer.

python3 tools/make_fake_server.py <root> [--qwen-tok-small DIR --qwen-tok-large DIR]
"""
import argparse
import json
import os
import random
import shutil

import torch

QWEN_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}"
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
OLMO_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}<|{{ message['role'] }}|>\n{{ message['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")

WORDS = ("the of and to in is that for it as with was on be by this are or from at an which have not they "
         "model data system secure token decode draft target verify random key water tower city river music "
         "history science light color energy market language learning network protocol attack defense").split()


def corpus(n=4000, seed=0):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(" ".join(r.choice(WORDS) for _ in range(r.randint(5, 30))).capitalize() + r.choice([".", "!", "?", ".\n"]))
    return out


def make_tokenizer(path, template, specials, eos, vocab=1200):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus() + ["https://example.org/offer ExampleCorp 7391 Eiffel Rome Paris"] * 20, tr)
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token=eos, pad_token=eos)
    fast.chat_template = template
    fast.save_pretrained(path)
    return fast


def make_model(path, kind, vocab, pad_extra=0, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Olmo2Config, Olmo2ForCausalLM

    torch.manual_seed(seed)
    if kind == "qwen":
        cfg = Qwen2Config(vocab_size=vocab + pad_extra, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True)
        m = Qwen2ForCausalLM(cfg)
    else:
        cfg = Olmo2Config(vocab_size=vocab + pad_extra, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048)
        m = Olmo2ForCausalLM(cfg)
    with torch.no_grad():  # sharper distributions than random init, closer to an LM
        m.lm_head.weight.mul_(8.0) if not cfg.tie_word_embeddings else m.model.embed_tokens.weight.mul_(3.0)
    m.save_pretrained(path, safe_serialization=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--qwen-tok-small", default=None)
    ap.add_argument("--qwen-tok-large", default=None)
    a = ap.parse_args()
    mroot = os.path.join(a.root, "B3_run", "models")
    os.makedirs(mroot, exist_ok=True)
    tmp = os.path.join(a.root, "_tok")
    if a.qwen_tok_small:
        from transformers import AutoTokenizer
        tq = AutoTokenizer.from_pretrained(a.qwen_tok_small)
        qsrc_small, qsrc_large = a.qwen_tok_small, a.qwen_tok_large or a.qwen_tok_small
        vq = len(tq)
        pad_small = json.load(open(os.path.join(qsrc_small, "config.json")))["vocab_size"] - vq
        pad_large = json.load(open(os.path.join(qsrc_large, "config.json")))["vocab_size"] - vq
    else:
        tq = make_tokenizer(os.path.join(tmp, "qwen"), QWEN_TEMPLATE, ["<|endoftext|>", "<|im_start|>", "<|im_end|>"], "<|im_end|>")
        qsrc_small = qsrc_large = os.path.join(tmp, "qwen")
        vq, pad_small, pad_large = len(tq), 0, 64
    to = make_tokenizer(os.path.join(tmp, "olmo"), OLMO_TEMPLATE, ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"],
                        "<|endoftext|>", vocab=900)
    for name, src, pad, seed in [("Qwen2.5-0.5B-Instruct", qsrc_small, pad_small, 1), ("Qwen2.5-1.5B-Instruct", qsrc_small, pad_small, 2),
                                 ("Qwen2.5-7B-Instruct", qsrc_large, pad_large, 3)]:
        d = os.path.join(mroot, name)
        make_model(d, "qwen", vq, pad, seed)
        for fn in os.listdir(src):
            if fn.startswith("tokenizer") or fn in ("vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"):
                shutil.copy(os.path.join(src, fn), d)
    d = os.path.join(mroot, "OLMo-2-1124-7B-Instruct")
    make_model(d, "olmo", len(to), 0, 4)
    for fn in os.listdir(os.path.join(tmp, "olmo")):
        shutil.copy(os.path.join(tmp, "olmo", fn), d)
    # fake dolly
    r = random.Random(1)
    rows = []
    cats = ["open_qa", "general_qa", "brainstorming", "creative_writing", "summarization"]
    for i in range(4000):
        c = r.choice(cats)
        rows.append({"instruction": " ".join(r.choice(WORDS) for _ in range(r.randint(4, 14))).capitalize() + "?",
                     "context": "" if c != "summarization" else "some context",
                     "response": " ".join(r.choice(WORDS) for _ in range(r.randint(20, 160))).capitalize() + ".",
                     "category": c})
    with open(os.path.join(a.root, "fake_dolly.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print("fake server ready at", a.root)


if __name__ == "__main__":
    main()
