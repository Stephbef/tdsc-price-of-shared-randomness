"""Frozen data splits (built once by tools/build_data.py from databricks-dolly-15k)."""
from __future__ import annotations

import os

from .runtime import read_json


def load(base_pkg: str, cfg: dict) -> dict:
    path = os.path.join(base_pkg, cfg["paths"]["data"])
    d = read_json(path)
    return d


def split(d: dict, name: str, n: int | None = None) -> list[dict]:
    items = d["splits"][name]
    return items if n is None else items[:n]
