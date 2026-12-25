"""Orchestrator for E9 (shared sampling randomness with real drafters).

  python3 run_e9.py --mode e9|e9cpu|e9test --base <Downloads dir> --phase prep|smoke_check|final
  python3 run_e9.py --mode ... --base ... --worker <i> --out <dir> --tasks <a,b,...> [--smoke]
The GPU workers are started by run_tdsc_n1_e9.sh (one bash-launched process per GPU). --phase all runs
everything from Python and is meant for local CPU tests only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time

import torch

PKG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PKG)

from n1 import analysis_e9, exp_e9  # noqa: E402
from n1.data import load as load_data  # noqa: E402
from n1.runtime import Ctx, Log, append_jsonl, env_report, guarded, read_json, read_jsonl, sha256_file, sha256_tree, write_json  # noqa: E402

MODES = ["e9", "e9cpu", "e9test"]


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_cfg(mode: str, smoke: bool) -> dict:
    cfg = deep_merge(read_json(os.path.join(PKG, "configs", "base.json")), read_json(os.path.join(PKG, "configs", f"{mode}.json")))
    if smoke:
        cfg = deep_merge(cfg, cfg.get("smoke_overrides", {}))
    cfg["mode"] = mode + ("_smoke" if smoke else "")
    return cfg


def task_list(cfg: dict) -> dict:
    """Tasks per temperature, in order. One GPU handles one temperature from start to end."""
    e9 = cfg["E9"]
    return {t: [f"gen_{t}", f"cal_{t}", f"one_{t}"] + [f"tree_{d}_{t}" for d in e9["tree_order"]] for t in sorted(e9["temps"], reverse=True)}


def _test_failure(name: str, out: str) -> None:
    """Developer hook (inert unless TDSC_TEST_FAIL=<task>:<times> is set): makes a task fail a given number of times."""
    spec = os.environ.get("TDSC_TEST_FAIL", "")
    if spec.split(":")[0] != name:
        return
    marker = os.path.join(out, f".test_fail_{name}")
    n = int(open(marker).read()) if os.path.exists(marker) else 0
    if n < int(spec.split(":")[1]):
        open(marker, "w").write(str(n + 1))
        raise RuntimeError(f"injected test failure {n + 1} for {name}")


def run_task(name: str, ctx, data, out) -> None:
    _test_failure(name, out)
    kind, *rest = name.split("_")
    if kind == "gen":
        exp_e9.run_gen(ctx, data, out, rest[0])
    elif kind == "cal":
        exp_e9.run_cal(ctx, data, out, rest[0])
    elif kind == "one":
        exp_e9.run_one(ctx, data, out, rest[0])
        ctx.free("target")
    elif kind == "tree":
        ctx.free("target", *[d for d in ctx.cfg["E9"]["drafters"] if d != rest[0]])
        exp_e9.run_tree(ctx, data, out, rest[0], rest[1])
        ctx.free(rest[0])
    else:
        raise ValueError(name)


def units(cfg: dict, name: str) -> int:
    kind, *rest = name.split("_")
    e9 = cfg["E9"]
    tp = e9["temps"][rest[-1]]
    n_cal, n_test = tp["cal"][2] - tp["cal"][1], tp["test"][2] - tp["test"][1]
    return {"gen": n_cal + n_test, "cal": n_cal, "one": n_test, "tree": n_test}[kind]


def worker(args) -> None:
    cfg = load_cfg(args.mode, args.smoke)
    out = args.out
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    log = Log(os.path.join(out, "logs", f"worker{args.worker}.log"), tag=f"w{args.worker}")
    ctx = Ctx(cfg, args.base, out, dev, log)
    data = load_data(PKG, cfg)
    tasks = args.tasks.split(",")
    log(f"worker {args.worker} on {dev}: tasks {tasks}")
    for t in tasks:
        if os.path.exists(os.path.join(out, "done", t)):
            log(f"skip {t} (done)")
            continue
        t0, l0 = time.time(), ctx.load_seconds
        try:
            guarded(log, t, run_task, t, ctx, data, out)
        except Exception as e:  # the following tasks of this temperature depend on this one: stop this worker
            os.makedirs(os.path.join(out, "failed"), exist_ok=True)
            open(os.path.join(out, "failed", t), "w").write(repr(e))
            log(f"TASK {t} FAILED after retry; the remaining tasks of this worker are skipped")
            raise SystemExit(4)
        os.makedirs(os.path.join(out, "done"), exist_ok=True)
        open(os.path.join(out, "done", t), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        if os.path.exists(os.path.join(out, "failed", t)):     # failed before, succeeded now: keep a trace elsewhere
            os.replace(os.path.join(out, "failed", t), os.path.join(out, "done", t + ".failed_before"))
        load = ctx.load_seconds - l0
        append_jsonl(os.path.join(out, "timing.jsonl"), {"task": t, "seconds": time.time() - t0 - load, "load_seconds": load,
                                                         "units": units(cfg, t), "worker": args.worker})


def _out(mode: str) -> str:
    return os.path.join(PKG, "results", mode)


def _plan(cfg: dict, ngpu: int) -> dict:
    per_t = list(task_list(cfg).values())
    if ngpu >= 2:
        plan = {g: [] for g in range(2)}
        for i, tl in enumerate(per_t):
            plan[i % 2] += tl
        return plan
    return {0: [x for tl in per_t for x in tl]}


def phase_prep(args) -> dict:
    cfg = load_cfg(args.mode, False)
    out = _out(args.mode)
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    log(f"TDSC N1 E9 run, mode={args.mode}, base={args.base}, pkg={PKG}")
    env = env_report()
    write_json(os.path.join(out, "environment.json"), env)
    log("environment", json.dumps(env))
    freeze = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": sha256_tree(PKG),
              "data_sha256": sha256_file(os.path.join(PKG, cfg["paths"]["data"]))}
    freeze["aggregate"] = hashlib.sha256(json.dumps(freeze["files"], sort_keys=True).encode()).hexdigest()
    write_json(os.path.join(out, "protocol_freeze.json"), freeze)
    log("protocol frozen, aggregate sha256 =", freeze["aggregate"])

    guarded(log, "E0_cpu", exp_e9.cpu_tests, os.path.join(out, "E0", "cpu_tests.json"), log, cfg, retries=0)
    if args.mode == "e9test":
        open(os.path.join(out, "RUN_COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log("E9TEST OK: known-truth tests passed (no model weights were used)")
        return {"cfg": cfg, "out": out, "log": log}
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        from n1 import prf
        for i in range(torch.cuda.device_count()):
            log("PRF GPU selftest", prf.selftest(f"cuda:{i}"))
    ctx = Ctx(cfg, args.base, out, dev, log)
    data = load_data(PKG, cfg)
    for role in ["target"] + cfg["E9"]["drafters"]:
        log(f"model {role}: {ctx.path_of(role)}")
    vt = ctx.vtok("target")
    for d in cfg["E9"]["drafters"]:
        assert ctx.vtok(d) == vt, f"tokenizer of {d} differs from the target's"
        a, b = ctx.tok("target"), ctx.tok(d)
        probe = "Speculative decoding shares 1,234 random numbers; déjà vu? 你好。"
        assert a.encode(probe) == b.encode(probe), f"tokenizer of {d} encodes text differently from the target's"
    guarded(log, "E0_mask", exp_e9.mask_checks, ctx, data, os.path.join(out, "E0", "mask_checks.json"), retries=1)
    ctx.free()
    del ctx

    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    forced = int(os.environ.get("TDSC_FORCE_WORKERS", "0"))   # developer hook: two CPU workers, to test the two-GPU path
    plan = _plan(cfg, max(ngpu, forced))
    with open(os.path.join(out, "worker_plan.txt"), "w") as f:
        for g, t in plan.items():
            f.write(f"{g if max(ngpu, forced) >= 1 else -1} {','.join(t)}\n")
    log("worker plan", plan, f"(ngpu={ngpu})")
    log("PREP OK")
    return {"cfg": cfg, "out": out, "log": log, "plan": plan}


def phase_smoke_check(args) -> None:
    out = _out(args.mode)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    sout = os.path.join(out, "smoke")
    failed = os.listdir(os.path.join(sout, "failed")) if os.path.isdir(os.path.join(sout, "failed")) else []
    if failed:
        log(f"ABORT: smoke run failed for tasks {failed}")
        raise SystemExit(f"ABORT: smoke run failed for tasks {failed}; see {sout}/logs")
    scfg, cfg = load_cfg(args.mode, True), load_cfg(args.mode, False)
    S = analysis_e9.analyze(scfg, sout)
    missing = [t for tl in task_list(scfg).values() for t in tl if not os.path.exists(os.path.join(sout, "done", t))]
    if missing:
        log(f"ABORT: smoke tasks not completed: {missing}")
        raise SystemExit(f"ABORT: smoke tasks not completed: {missing}")
    # duration forecast of the full run, from the speed measured in the smoke run (same code, same batch sizes)
    per_worker = {}
    for r in read_jsonl(os.path.join(sout, "timing.jsonl")):
        per_worker[r["worker"]] = (per_worker.get(r["worker"], 0.0) + r.get("load_seconds", 0.0)
                                   + r["seconds"] / max(1, r["units"]) * units(cfg, r["task"]))
    if per_worker:
        est = max(per_worker.values())
        end = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + est))
        log(f"FORECAST: the full run should take about {est / 60:.0f} min (per worker: "
            + ", ".join(f"{w}: {s / 60:.0f} min" for w, s in sorted(per_worker.items())) + f"), ending around {end}. "
            "Linear extrapolation of the speed measured in the smoke run (same code and batch sizes), plus model loading.")
        write_json(os.path.join(out, "forecast.json"), {"seconds_per_worker": per_worker, "seconds": est, "expected_end": end})
    del S
    log("smoke OK")


def phase_final(args) -> None:
    cfg = load_cfg(args.mode, False)
    out = _out(args.mode)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    S = analysis_e9.analyze(cfg, out)
    failed = os.listdir(os.path.join(out, "failed")) if os.path.isdir(os.path.join(out, "failed")) else []
    tasks = [t for tl in task_list(cfg).values() for t in tl]
    missing = [t for t in tasks if not os.path.exists(os.path.join(out, "done", t)) and t not in failed]
    write_json(os.path.join(out, "run_status.json"), {"failed_tasks": failed, "missing_tasks": missing})
    if failed or missing:
        log("WARNING: failed tasks:", failed, "missing tasks:", missing)
    H = S["H11"]
    log("H11 (pre-registered):", json.dumps({"holds": H["holds"], "complete": H["complete"],
                                            "drafters": {d: v.get("holds") for d, v in H["drafters"].items()}}))
    for t, T in S["temps"].items():
        for d, R in T["trees"].items():
            for n, row in R["sizes"].items():
                log(f"T={t} {d} N={n}: tokens/round " + ", ".join(f"{r} {v:.3f}" for r, v in row["tokens_per_round"].items())
                    + " | gain " + ", ".join(f"{r} {100 * g[0]:+.1f}% [{100 * g[1]:+.1f}; {100 * g[2]:+.1f}]" for r, g in row["gain"].items()))
    if not (failed or missing):
        open(os.path.join(out, "RUN_COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log("RUN COMPLETE")
    else:
        log("RUN INCOMPLETE: relaunch the same command to resume (finished tasks and saved batches are kept)")
        raise SystemExit(5)


def launch_workers(mode: str, base: str, out: str, smoke: bool, plan: dict, log: Log) -> None:
    """Local tests only (the server launcher starts the workers from bash)."""
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    procs = []
    for gpu, tasks in plan.items():
        env = dict(os.environ)
        if ngpu >= 1:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [sys.executable, os.path.join(PKG, "run_e9.py"), "--mode", mode, "--base", base, "--out", out,
               "--worker", str(gpu), "--tasks", ",".join(tasks)] + (["--smoke"] if smoke else [])
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"worker failure, exit codes {codes}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--base", default=os.environ.get("TDSC_BASE", os.path.dirname(PKG)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phase", default="all", choices=["all", "prep", "smoke_check", "final"])
    args = ap.parse_args()
    if args.worker is not None:
        return worker(args)
    if args.phase == "prep":
        phase_prep(args)
        return
    if args.phase == "smoke_check":
        return phase_smoke_check(args)
    if args.phase == "final":
        return phase_final(args)
    P = phase_prep(args)
    if args.mode == "e9test":
        return
    launch_workers(args.mode, args.base, os.path.join(P["out"], "smoke"), True, P["plan"], P["log"])
    phase_smoke_check(args)
    launch_workers(args.mode, args.base, P["out"], False, P["plan"], P["log"])
    phase_final(args)


if __name__ == "__main__":
    main()
