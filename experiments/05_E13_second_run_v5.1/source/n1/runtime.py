"""Runtime helpers: config, paths, logging, hashing, model registry, JSON I/O."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import torch

from . import models as M


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Log:
    def __init__(self, path: str, tag: str = ""):
        self.path = path
        self.tag = tag
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, *args):
        msg = f"[{now()}]{'[' + self.tag + ']' if self.tag else ''} " + " ".join(str(a) for a in args)
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: str, exts=(".py", ".json", ".md", ".sh")) -> dict:
    out = {}
    for d, _, files in os.walk(root):
        if "results" in d.split(os.sep) or ".pylib" in d or "__pycache__" in d:
            continue
        for fn in sorted(files):
            if fn.endswith(exts):
                p = os.path.join(d, fn)
                out[os.path.relpath(p, root)] = sha256_file(p)
    return dict(sorted(out.items()))


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_default)
    os.replace(tmp, path)


def append_jsonl(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=_default) + "\n")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _default(o):
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def env_report() -> dict:
    d = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    }
    try:
        import transformers, tokenizers

        d["transformers"] = transformers.__version__
        d["tokenizers"] = tokenizers.__version__
    except Exception as e:  # pragma: no cover
        d["transformers_error"] = repr(e)
    try:
        import numpy

        d["numpy"] = numpy.__version__
    except Exception:
        pass
    return d


class Ctx:
    """Per-process context: config, paths, device, lazy model registry."""

    def __init__(self, cfg: dict, base: str, out: str, device: str, log: Log):
        self.cfg = cfg
        self.base = base
        self.out = out
        self.device = device
        self.log = log
        self._models = {}
        self._toks = {}
        self.load_seconds = 0.0
        self.models_root = cfg["paths"]["models_root"] if os.path.isabs(cfg["paths"]["models_root"]) else os.path.join(base, cfg["paths"]["models_root"])

    def path_of(self, role: str) -> str:
        return M.discover_model(self.models_root, self.cfg["models"][role])

    def tok(self, role: str):
        if role not in self._toks:
            self._toks[role] = M.load_tokenizer(self.path_of(role))
        return self._toks[role]

    def model(self, role: str):
        if role not in self._models:
            t = time.time()
            self._models[role] = M.load_model(self.path_of(role), self.device, dtype=_dtype(self.cfg))
            self.log(f"loaded {role} ({self.cfg['models'][role]}) in {time.time() - t:.1f}s")
            self.load_seconds += time.time() - t
        return self._models[role]

    def set_dtype(self, name: str) -> None:
        """Numerical precision of the models loaded from now on; loaded models of another precision are released."""
        if name != self.cfg.get("dtype", "bf16"):
            self.free()
            self.cfg = {**self.cfg, "dtype": name}
            self.log(f"precision set to {name}")

    def free(self, *roles):
        for r in roles or list(self._models):
            if r in self._models:
                del self._models[r]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vtok(self, role: str) -> int:
        return len(self.tok(role))


def _dtype(cfg):
    return {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[cfg.get("dtype", "bf16")]


def guarded(log: Log, name: str, fn, *args, retries: int = 1, **kw):
    """Run a task; one relaunch on failure (transient disk errors), then re-raise."""
    for attempt in range(retries + 1):
        try:
            t = time.time()
            log(f"START {name} (attempt {attempt + 1})")
            r = fn(*args, **kw)
            log(f"DONE  {name} in {time.time() - t:.1f}s")
            return r
        except Exception:
            log(f"FAIL  {name}:\n{traceback.format_exc()}")
            if attempt == retries:
                raise
            time.sleep(float(os.environ.get("TDSC_RETRY_SLEEP", "15")))
