"""Vectorised hash noise for E8: noise over (rounds x vocab) in one call."""
import numpy as np
np.seterr(over="ignore")  # murmur3 relies on intentional uint32 wraparound
M=np.uint32(0xFFFFFFFF)
def _rotl(v,s): return ((v<<np.uint32(s))|(v>>np.uint32(32-s))).astype(np.uint32)
def _mix(h,key):
    key=(key.astype(np.uint32)*np.uint32(0xCC9E2D51)).astype(np.uint32); key=_rotl(key,15)
    key=(key*np.uint32(0x1B873593)).astype(np.uint32); h=(h^key).astype(np.uint32); h=_rotl(h,13)
    return ((h*np.uint32(5)).astype(np.uint32)+np.uint32(0xE6546B64)).astype(np.uint32)
def _fmix(h):
    h=h.astype(np.uint32); h^=h>>np.uint32(16); h=(h*np.uint32(0x85EBCA6B)).astype(np.uint32)
    h^=h>>np.uint32(13); h=(h*np.uint32(0xC2B2AE35)).astype(np.uint32); h^=h>>np.uint32(16); return h
def uniform_block(seed, positions, V):
    """positions: int64 array (R,). Returns fp32 u of shape (R,V)."""
    seed=np.int64(seed); R=len(positions)
    ids=np.arange(V,dtype=np.uint32)[None,:]                    # (1,V)
    pos=(positions.astype(np.int64)&0xFFFFFFFF).astype(np.uint32)[:,None]  # (R,1)
    h=np.zeros((R,V),dtype=np.uint32)
    h=_mix(h, np.uint32(seed&0xFFFFFFFF))
    h=_mix(h, np.uint32((seed>>np.int64(32))&0xFFFFFFFF))
    h=_mix(h, np.broadcast_to(pos,(R,V)))
    h=_mix(h, np.broadcast_to(ids,(R,V)))
    r=_fmix((h^np.uint32(16)).astype(np.uint32))
    hi=(r>>np.uint32(16)).astype(np.float32); lo=(r&np.uint32(0xFFFF)).astype(np.float32)
    return hi*np.float32(1.52587890625e-05)+(lo+np.float32(0.5))*np.float32(2.3283064365386963e-10)
def gumbel_block(u):
    with np.errstate(divide='ignore'):
        return (-np.log(-np.log1p(-u))).astype(np.float32)

def uniform_cols(seed, positions, token_ids):
    """Noise for a SUBSET of tokens only: shape (R, len(token_ids)), fp32, bit-identical
    to the corresponding columns of uniform_block. This is all the attacker needs:
    it recomputes the hash for the candidate set, not for the whole vocabulary."""
    seed=np.int64(seed); R=len(positions)
    ids=np.asarray(token_ids,dtype=np.uint32)[None,:]
    pos=(np.asarray(positions,dtype=np.int64)&0xFFFFFFFF).astype(np.uint32)[:,None]
    h=np.zeros((R,ids.shape[1]),dtype=np.uint32)
    h=_mix(h, np.uint32(seed&0xFFFFFFFF))
    h=_mix(h, np.uint32((seed>>np.int64(32))&0xFFFFFFFF))
    h=_mix(h, np.broadcast_to(pos,(R,ids.shape[1])))
    h=_mix(h, np.broadcast_to(ids,(R,ids.shape[1])))
    r=_fmix((h^np.uint32(16)).astype(np.uint32))
    hi=(r>>np.uint32(16)).astype(np.float32); lo=(r&np.uint32(0xFFFF)).astype(np.float32)
    return hi*np.float32(1.52587890625e-05)+(lo+np.float32(0.5))*np.float32(2.3283064365386963e-10)
