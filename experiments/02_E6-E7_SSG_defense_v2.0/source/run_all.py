"""Orchestrator for the TDSC N1+W experiments.

  python3 run_all.py --mode pilot|confirm|cputest [--base <Downloads dir>]           (all phases, local tests)
  Server (driven by run_tdsc_n1.sh, which launches the GPU workers itself, one bash-launched process per GPU):
    --phase prep         environment, protocol freeze, E0 tests; writes worker_plan.txt
    --worker <i> --out <dir> --tasks <...> [--smoke]
    --phase smoke_check  abort if a smoke task failed
    --phase final        analysis, run_status.json, RUN_COMPLETE
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import torch

PKG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PKG)

from n1 import analysis, analysis_e6, exp_e0, exp_e1, exp_e2, exp_e3, exp_e4, exp_e6  # noqa: E402
from n1.data import load as load_data  # noqa: E402
from n1.runtime import Ctx, Log, env_report, guarded, read_json, sha256_file, sha256_tree, write_json  # noqa: E402


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_cfg(mode: str, smoke: bool) -> dict:
    base = read_json(os.path.join(PKG, "configs", "base.json"))
    cfg = deep_merge(base, read_json(os.path.join(PKG, "configs", f"{mode}.json")))
    if smoke:
        cfg = deep_merge(cfg, base["smoke"])
        cfg = deep_merge(cfg, cfg.get("smoke_mode_overrides", {}))
    cfg["mode"] = mode + ("_smoke" if smoke else "")
    return cfg


TASKS = {
    "E1": lambda ctx, data, out: exp_e1.run_e1(ctx, data, out),
    "E1v": lambda ctx, data, out: exp_e1.run_e1v(ctx, data, out),
    "E2_target": lambda ctx, data, out: exp_e2.run_e2(ctx, data, out, "target"),
    "E2_olmo": lambda ctx, data, out: exp_e2.run_e2(ctx, data, out, "olmo"),
    "E3_target": lambda ctx, data, out: exp_e3.run_e3(ctx, data, out, "target"),
    "E3_olmo": lambda ctx, data, out: exp_e3.run_e3(ctx, data, out, "olmo"),
    "E4": lambda ctx, data, out: exp_e4.run_e4(ctx, data, out),
    "E6a": lambda ctx, data, out: exp_e6.run_e6a(ctx, data, out),
    "E6b": lambda ctx, data, out: exp_e6.run_e6b(ctx, data, out),
    "E6c": lambda ctx, data, out: exp_e6.run_e6c(ctx, data, out),
    "E7s": lambda ctx, data, out: exp_e6.run_e7s(ctx, data, out),
    "E7a": lambda ctx, data, out: exp_e6.run_e7a(ctx, data, out),
}
FREE_AFTER = {"E1": ["d1", "d2"], "E1v": ["d1", "d2"], "E3_target": [], "E2_target": ["target"], "E4": ["target", "d1", "d2"],
              "E2_olmo": ["olmo"], "E3_olmo": ["olmo"], "E7s": ["target"], "E6a": ["target", "d1", "d2"],
              "E6b": [], "E6c": [], "E7a": []}


def worker(args) -> None:
    cfg = load_cfg(args.mode, args.smoke)
    out = args.out
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    log = Log(os.path.join(out, "logs", f"worker{args.worker}.log"), tag=f"w{args.worker}")
    ctx = Ctx(cfg, args.base, out, dev, log)
    data = load_data(PKG, cfg)
    tasks = args.tasks.split(",")
    log(f"worker {args.worker} on {dev}: tasks {tasks}")
    for t in tasks:
        if os.path.exists(os.path.join(out, "done", t)):
            log(f"skip {t} (done)")
            continue
        try:
            guarded(log, t, TASKS[t], ctx, data, out)
            os.makedirs(os.path.join(out, "done"), exist_ok=True)
            open(os.path.join(out, "done", t), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as e:  # a failed task must not kill the other tasks of a long run
            os.makedirs(os.path.join(out, "failed"), exist_ok=True)
            open(os.path.join(out, "failed", t), "w").write(repr(e))
            log(f"TASK {t} FAILED after retry; continuing with the next task")
        ctx.free(*FREE_AFTER.get(t, []))


def launch_workers(mode: str, base: str, out: str, smoke: bool, cfg: dict, log: Log) -> None:
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    plan = cfg["gpu_tasks"]
    if ngpu >= 2:
        assign = {0: plan["0"], 1: plan["1"]}
    else:
        assign = {0: plan["0"] + plan["1"]}
    procs = []
    for gpu, tasks in assign.items():
        env = dict(os.environ)
        if ngpu >= 1:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [sys.executable, os.path.join(PKG, "run_all.py"), "--mode", mode, "--base", base, "--out", out,
               "--worker", str(gpu), "--tasks", ",".join(tasks)] + (["--smoke"] if smoke else [])
        log("launch", " ".join(cmd), f"(CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '-')})")
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"worker failure, exit codes {codes}")


def _out(mode: str) -> str:
    return os.path.join(PKG, "results", mode)


def phase_prep(args) -> dict:
    cfg = load_cfg(args.mode, False)
    out = _out(args.mode)
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    log(f"TDSC N1+W run, mode={args.mode}, base={args.base}, pkg={PKG}")

    # 1. environment
    env = env_report()
    write_json(os.path.join(out, "environment.json"), env)
    log("environment", json.dumps(env))

    # 2. protocol freeze (before any GPU computation)
    freeze = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": sha256_tree(PKG),
              "data_sha256": sha256_file(os.path.join(PKG, cfg["paths"]["data"]))}
    freeze["aggregate"] = __import__("hashlib").sha256(json.dumps(freeze["files"], sort_keys=True).encode()).hexdigest()
    write_json(os.path.join(out, "protocol_freeze.json"), freeze)
    log("protocol frozen, aggregate sha256 =", freeze["aggregate"])
    if args.mode == "confirm":
        pf = os.path.join(PKG, "results", "pilot", "protocol_freeze.json")
        if not os.path.exists(pf):
            raise SystemExit("confirm mode requires a completed pilot run (results/pilot/protocol_freeze.json)")
        if read_json(pf)["aggregate"] != freeze["aggregate"]:
            raise SystemExit("ABORT: code/config/data differ from the pilot freeze; confirmatory run would not be pre-registered")
        log("freeze identical to the pilot freeze: OK")

    # 3. known-truth tests
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    guarded(log, "E0_cpu", exp_e0.cpu_tests, os.path.join(out, "E0", "cpu_tests.json"), log, dev, retries=0)
    if args.mode.startswith("e6"):
        guarded(log, "E0_ssg", exp_e6.cpu_tests_e6, os.path.join(out, "E0", "ssg_tests.json"), log, retries=0)
    if torch.cuda.is_available():
        from n1 import prf
        for i in range(torch.cuda.device_count()):
            log("PRF GPU selftest", prf.selftest(f"cuda:{i}"))
    ctx = Ctx(cfg, args.base, out, dev, log)
    guarded(log, "E0_models", exp_e0.model_tests, ctx, os.path.join(out, "E0", "model_tests.json"), retries=1)
    ctx.free()
    del ctx

    # 4. worker plan (one line per GPU: "<gpu> <tasks>"), read by run_tdsc_n1.sh
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    plan = cfg["gpu_tasks"]
    assign = {0: plan["0"], 1: plan["1"]} if ngpu >= 2 else {0: plan["0"] + plan["1"]}
    with open(os.path.join(out, "worker_plan.txt"), "w") as f:
        for g, t in assign.items():
            f.write(f"{g if ngpu >= 1 else -1} {','.join(t)}\n")
    log("worker plan", {g: t for g, t in assign.items()}, f"(ngpu={ngpu})")
    log("PREP OK")
    return {"cfg": cfg, "out": out, "log": log}


def phase_smoke_check(args) -> None:
    out = _out(args.mode)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    sout = os.path.join(out, "smoke")
    failed = os.listdir(os.path.join(sout, "failed")) if os.path.isdir(os.path.join(sout, "failed")) else []
    if failed:
        log(f"ABORT: smoke run failed for tasks {failed}")
        raise SystemExit(f"ABORT: smoke run failed for tasks {failed}; see {sout}/logs")
    (analysis_e6 if args.mode.startswith("e6") else analysis).analyze(load_cfg(args.mode, True), sout)
    log("smoke OK")


def phase_final(args) -> None:
    cfg = load_cfg(args.mode, False)
    out = _out(args.mode)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    S = (analysis_e6 if args.mode.startswith("e6") else analysis).analyze(cfg, out)
    failed = os.listdir(os.path.join(out, "failed")) if os.path.isdir(os.path.join(out, "failed")) else []
    tasks = [t for line in open(os.path.join(out, "worker_plan.txt")) for t in line.split()[1].split(",")]
    missing = [t for t in tasks if not os.path.exists(os.path.join(out, "done", t)) and t not in failed]
    write_json(os.path.join(out, "run_status.json"), {"failed_tasks": failed, "missing_tasks": missing})
    if failed or missing:
        log("WARNING: failed tasks:", failed, "missing tasks:", missing)
    if args.mode.startswith("e6"):
        log("E6/E7 hypotheses:", json.dumps({h: (S.get(h) or {}).get("holds") for h in ("H5", "H6", "H7", "H8")}))
    else:
        log("GATE (empirical):", json.dumps(S.get("gate")))
    open(os.path.join(out, "RUN_COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("RUN COMPLETE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pilot", "confirm", "cputest", "e6", "e6test"])
    ap.add_argument("--base", default=os.environ.get("TDSC_BASE", os.path.dirname(PKG)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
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

    # phase "all" (local tests only): same steps, workers launched from Python
    P = phase_prep(args)
    cfg, out, log = P["cfg"], P["out"], P["log"]
    if not args.skip_smoke and args.mode != "cputest":
        launch_workers(args.mode, args.base, os.path.join(out, "smoke"), True, cfg, log)
        phase_smoke_check(args)
    launch_workers(args.mode, args.base, out, False, cfg, log)
    phase_final(args)


if __name__ == "__main__":
    main()
