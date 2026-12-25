"""Model discovery/loading, chat formatting, batched teacher-forced scoring and batched
generation with KV cache and a pluggable token-decision rule."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time
from typing import Callable

import torch


# --------------------------------------------------------------------------- discovery
def discover_model(models_root: str, pattern: str) -> str:
    """Find a directory containing config.json whose path contains `pattern` (case-insensitive).
    Works for flat layouts (models/Qwen2.5-7B-Instruct) and HF-cache layouts (snapshots/<hash>)."""
    pat = pattern.lower()
    cands = []
    for cfg in glob.glob(os.path.join(models_root, "**", "config.json"), recursive=True):
        d = os.path.dirname(cfg)
        if pat in d.lower() and (glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))):
            cands.append(d)
    if not cands:
        raise FileNotFoundError(f"No model directory matching '{pattern}' under {models_root}")
    cands.sort(key=len)
    return os.path.abspath(cands[0])


def load_model(path: str, device: str, dtype=torch.bfloat16, retries: int = 3):
    from transformers import AutoModelForCausalLM

    last = None
    for attempt in range(retries):
        try:
            m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa", local_files_only=True)
            m.to(device).eval()
            for p_ in m.parameters():
                p_.requires_grad_(False)
            return m
        except Exception as e:  # transient network-disk errors on the server
            last = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Failed to load {path}: {last}")


def load_tokenizer(path: str, retries: int = 3):
    from transformers import AutoTokenizer

    last = None
    for attempt in range(retries):
        try:
            return AutoTokenizer.from_pretrained(path, local_files_only=True)
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to load tokenizer {path}: {last}")


def vocab_hash(tok) -> str:
    items = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    h = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()
    return h


def stop_ids(tok) -> list[int]:
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"]:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(int(i))
    return sorted(ids)


def suppress_ids(tok) -> list[int]:
    """Tokens never generated in fixed-length generation: EOS/stop tokens and every special or
    added token (<|im_start|>, tool/vision tokens, ...), so that the model cannot open a new
    chat turn or emit control tokens when EOS is suppressed."""
    ids = set(stop_ids(tok))
    ids.update(int(i) for i in (tok.all_special_ids or []))
    try:
        ids.update(int(i) for i in tok.added_tokens_decoder.keys())
    except Exception:
        pass
    V = len(tok)
    return sorted(i for i in ids if 0 <= i < V)


MAX_INSTRUCTION_CHARS = 2000


def chat_ids(tok, instruction: str) -> list[int]:
    # defensive bound: no prompt may blow up padded batches (data splits are already bounded to 400 chars;
    # judge prompts contain a 200-token answer)
    if len(instruction) > MAX_INSTRUCTION_CHARS and "ANSWER:" not in instruction:
        instruction = instruction[:MAX_INSTRUCTION_CHARS]
    ids = tok.apply_chat_template([{"role": "user", "content": instruction}], add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return list(ids)


# --------------------------------------------------------------------------- scoring
@torch.no_grad()
def forward_logprobs(model, seqs: list[list[int]], vtok: int, device: str, positions: list[list[int]] | None = None,
                     temperature: float = 1.0) -> list[torch.Tensor]:
    """Teacher-forced next-token log-probabilities (fp32, sliced to the real vocabulary).

    For each sequence s and each requested position t (index into s, t>=1), returns the
    distribution of s[t] given s[:t]: row = logits at index t-1. Right padding.
    Returns a list (per sequence) of tensors (n_pos, vtok) on `device`."""
    B = len(seqs)
    L = max(len(s) for s in seqs)
    pad = 0
    ids = torch.full((B, L), pad, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    ids, att = ids.to(device), att.to(device)
    out = model(input_ids=ids, attention_mask=att, use_cache=False)
    logits = out.logits
    res = []
    for i, s in enumerate(seqs):
        pos = positions[i] if positions is not None else list(range(1, len(s)))
        rows = torch.tensor([t - 1 for t in pos], dtype=torch.long, device=device)
        lg = logits[i, rows, :vtok].float()
        res.append(torch.log_softmax(lg / temperature, dim=-1))
    del out, logits
    return res


@torch.no_grad()
def token_logprobs(model, seqs: list[list[int]], starts: list[int], vtok: int, device: str) -> list[torch.Tensor]:
    """log p(s[t] | s[:t]) for t in [start, len(s)) — used for perplexity (memory-light)."""
    B = len(seqs)
    L = max(len(s) for s in seqs)
    ids = torch.zeros((B, L), dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    ids, att = ids.to(device), att.to(device)
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    out = []
    for i, (s, st) in enumerate(zip(seqs, starts)):
        rows = torch.arange(st - 1, len(s) - 1, device=device)
        lg = logits[i, rows, :vtok].float()
        tgt = torch.tensor(s[st:], dtype=torch.long, device=device)
        out.append((lg.gather(1, tgt[:, None])[:, 0] - torch.logsumexp(lg, dim=-1)).cpu())
    del logits
    return out


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, prompts: list[list[int]], max_new: int, vtok: int, device: str,
             rule: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
             seq_ids: list[int], suppress: list[int] | None = None, temperature: float = 1.0,
             forced: list[list[int]] | None = None) -> list[list[int]]:
    """Batched generation with left padding and KV cache.

    rule(logprobs (B,vtok) fp32, full_tokens (B, Lcur) long, seq_ids (B,), step) -> (B,) token ids.
    `full_tokens` contains the left-padded prompt+generated tokens (padding never enters a
    window as long as prompts are longer than the window). `forced[b]` tokens override the
    rule for the first len(forced[b]) steps (spoof+claim)."""
    B = len(prompts)
    L = max(len(p) for p in prompts)
    ids = torch.zeros((B, L), dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, dtype=torch.long)
        att[i, L - len(p):] = 1
    ids, att = ids.to(device), att.to(device)
    pos = (att.cumsum(-1) - 1).clamp_min(0)
    sid = torch.tensor(seq_ids, dtype=torch.long, device=device)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :vtok].float()
    full = ids.clone()
    cur_pos = pos[:, -1]
    gen = [[] for _ in range(B)]
    sup = torch.tensor(suppress or [], dtype=torch.long, device=device)
    for step in range(max_new):
        lp = torch.log_softmax(logits / temperature, dim=-1)
        if sup.numel():
            lp[:, sup] = float("-inf")
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        nxt = rule(lp, full, sid, step)
        if forced is not None:
            for b in range(B):
                if step < len(forced[b]):
                    nxt[b] = forced[b][step]
        for b in range(B):
            gen[b].append(int(nxt[b]))
        full = torch.cat([full, nxt[:, None]], dim=1)
        if step == max_new - 1:
            break
        att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
        cur_pos = cur_pos + 1
        out = model(input_ids=nxt[:, None], attention_mask=att, position_ids=cur_pos[:, None], past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :vtok].float()
    del past, out
    return gen
