"""CPU reference reproduction of vLLM's current seeded Gumbel noise
(vllm/v1/worker/gpu/sample/gumbel.py, commit 4d32e849, read-only, Apache-2.0).
Used by experiment E8 to attack the hash-derived noise stream offline (no GPU,
no real vLLM server). Bit-exactness against the Triton kernel is asserted on
A800 by E8 (hypothesis H9); this module is the attacker's own recomputation."""
import numpy as np
np.seterr(over="ignore")  # murmur3 relies on intentional uint32 wraparound
M32 = np.uint32(0xFFFFFFFF)

def _rotl32(v, s):
    v = v.astype(np.uint32)
    return ((v << np.uint32(s)) | (v >> np.uint32(32 - s))).astype(np.uint32)

def _mix(h, key):
    key = (key.astype(np.uint32) * np.uint32(0xCC9E2D51)).astype(np.uint32)
    key = _rotl32(key, 15)
    key = (key * np.uint32(0x1B873593)).astype(np.uint32)
    h = (h ^ key).astype(np.uint32)
    h = _rotl32(h, 13)
    return ((h * np.uint32(5)).astype(np.uint32) + np.uint32(0xE6546B64)).astype(np.uint32)

def _fmix32(h):
    h = h.astype(np.uint32)
    h ^= h >> np.uint32(16)
    h = (h * np.uint32(0x85EBCA6B)).astype(np.uint32)
    h ^= h >> np.uint32(13)
    h = (h * np.uint32(0xC2B2AE35)).astype(np.uint32)
    h ^= h >> np.uint32(16)
    return h.astype(np.uint32)

def murmur3_hash32(seed, pos, offset, domain=0):
    """seed: int64 scalar; pos: int64 scalar; offset: uint32 array (token ids)."""
    seed = np.int64(seed); pos = np.int64(pos)
    offset = np.asarray(offset, dtype=np.uint32)
    h = np.zeros_like(offset, dtype=np.uint32)           # (seed^seed)=0
    h ^= np.uint32(domain)
    h = _mix(h, np.full_like(offset, np.uint32(seed & 0xFFFFFFFF)))
    h = _mix(h, np.full_like(offset, np.uint32((seed >> np.int64(32)) & 0xFFFFFFFF)))
    h = _mix(h, np.full_like(offset, np.uint32(pos & 0xFFFFFFFF)))
    h = _mix(h, offset)
    return _fmix32((h ^ np.uint32(16)).astype(np.uint32))

def murmur3_uniform32(seed, pos, offset):
    r = murmur3_hash32(seed, pos, offset)                # uint32
    hi16 = (r >> np.uint32(16)).astype(np.float32)
    lo16 = (r & np.uint32(0xFFFF)).astype(np.float32)
    return (hi16 * np.float32(1.52587890625e-05)
            + (lo16 + np.float32(0.5)) * np.float32(2.3283064365386963e-10)).astype(np.float32)

def gumbel_noise_fp32(u):
    """vLLM fp32 branch: gumbel = -log(-log1p(-u)) with a stable log1p(-u)."""
    u = np.asarray(u, dtype=np.float32)
    l1m = np.log1p(-u).astype(np.float32)                # log(1-u), u->0 keeps resolution
    return (-np.log(-l1m)).astype(np.float32)

def seeded_gumbel_argmax(logits, seed, pos, temp=1.0):
    """Reproduce vLLM seeded Gumbel-max at one position over the full vocab."""
    V = logits.shape[-1]
    ids = np.arange(V, dtype=np.uint32)
    u = murmur3_uniform32(seed, pos, ids)
    g = gumbel_noise_fp32(u)
    z = (logits.astype(np.float32) / np.float32(temp)) + g
    return int(z.argmax()), g


# --- torch reimplementation (runs on CPU and CUDA); integer ops are exact on both,
#     so CUDA==CPU==numpy is the bit-exactness assertion of E8/H9. ---
def _t_import():
    import torch
    return torch

def murmur3_uniform32_torch(seed, pos, ids):
    """ids: int64 tensor of token indices on some device. Returns fp32 u in (0,1)."""
    torch = _t_import()
    dev = ids.device
    M = 0xFFFFFFFF
    def u32(x): return x & M
    def rotl(v, s): return u32((v << s) | (v >> (32 - s)))
    def mix(h, key):
        key = u32(key * 0xCC9E2D51); key = rotl(key, 15); key = u32(key * 0x1B873593)
        h = u32(h ^ key); h = rotl(h, 13); return u32(h * 5 + 0xE6546B64)
    def fmix(h):
        h = u32(h ^ (h >> 16)); h = u32(h * 0x85EBCA6B)
        h = u32(h ^ (h >> 13)); h = u32(h * 0xC2B2AE35); return u32(h ^ (h >> 16))
    seed = int(seed); pos = int(pos)
    off = (ids.to(torch.int64) & M)
    h = torch.zeros_like(off)
    h = mix(h, torch.full_like(off, seed & M))
    h = mix(h, torch.full_like(off, (seed >> 32) & M))
    h = mix(h, torch.full_like(off, pos & M))
    h = mix(h, off)
    r = fmix(u32(h ^ 16))
    hi16 = (r >> 16).to(torch.float32)
    lo16 = (r & 0xFFFF).to(torch.float32)
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10

def gumbel_noise_fp32_torch(u):
    torch = _t_import()
    return -torch.log(-torch.log1p(-u))
