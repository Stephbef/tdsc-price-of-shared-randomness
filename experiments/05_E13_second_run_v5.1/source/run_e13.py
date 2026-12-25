"""Orchestrator for E13 (last experiment: price frontier, truncation, precision, references, second family).

  python3 run_e13.py --mode e13|e13cpu|e13test --base <Downloads dir> --phase prep|smoke_check|final
  python3 run_e13.py --mode ... --base ... --worker <i> --out <dir> --tasks <a,b,...> [--smoke]
  python3 run_e13.py --mode e13 --phase final --out <extracted results dir>      (analysis again, off-line)
The GPU workers are started by run_tdsc_n1_e13.sh (one bash-launched process per GPU). --phase all runs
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
import traceback

import torch

PKG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PKG)

from n1 import analysis_e13, exp_e13  # noqa: E402
from n1.data import load as load_data  # noqa: E402
from n1.runtime import Ctx, Log, append_jsonl, env_report, guarded, read_json, read_jsonl, sha256_file, sha256_tree, write_json  # noqa: E402

MODES = ["e13", "e13cpu", "e13cpu16", "e13test"]
CORE_ROLES = ["target", "d1", "d2"]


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


# --------------------------------------------------------------------------- tasks
def parse(name: str):
    p = name.split(".")
    return (p[0], None, None) if p[0] == "TIM" else ("X12", p[1], None) if p[0] == "X12" else (p[0], p[1], p[2] if len(p) > 2 else None)


def all_tasks(cfg: dict) -> list[str]:
    return [t for g in sorted(cfg["E13"]["plan"]) for t in cfg["E13"]["plan"][g]]


def roles_of(cfg: dict, name: str) -> list[str]:
    arm, kind, d = parse(name)
    if arm == "TIM":
        A = exp_e13.arm_of(cfg, cfg["E13"]["tim"]["arm"])
        return [A["target"]] + list(A["drafters"])
    if arm == "X12":
        return [cfg["E13"]["x12"]["families"][kind]]
    A = exp_e13.arm_of(cfg, arm)
    return {"gen": [A["target"]], "cal": list(A["drafters"]), "one": [A["target"]] + list(A["drafters"]), "tree": [d], "std": [A["target"], d]}[kind]


def needs(cfg: dict, name: str) -> list[str]:
    """Tasks whose results this task reads."""
    arm, kind, d = parse(name)
    if arm in ("TIM", "X12"):
        return []
    A = exp_e13.arm_of(cfg, arm)
    src = A["src"]
    cal = [] if A.get("ideal_scores") else [f"{src}.cal"]
    return {"gen": [], "cal": [f"{src}.gen"], "one": [f"{src}.gen"] + cal, "tree": [f"{src}.gen"] + cal, "std": [f"{src}.gen"]}[kind]


def units(cfg: dict, name: str) -> float:
    arm, kind, d = parse(name)
    if arm == "TIM":
        return float(cfg["E13"]["tim"]["texts"] * cfg["E13"]["tim"]["reps"])
    if arm == "X12":
        return cfg["E6"]["n_contexts_e6b"] * 2.0 ** cfg["E6"]["log2_max"] / 1024.0
    A = exp_e13.arm_of(cfg, arm)
    n_cal = A["cal"][2] - A["cal"][1]
    n_test = min(A["test"][2] - A["test"][1], A.get("n_test") or 10 ** 9)
    return float({"gen": n_cal + n_test, "cal": n_cal, "one": n_test, "tree": n_test, "std": n_test}[kind])


def _test_failure(name: str, out: str) -> None:
    """Developer hook (inert unless TDSC_TEST_FAIL=<task>:<times>[:main] is set): makes a task fail a given number of
    times; with ':main', only in the full run, not in the quick test."""
    spec = os.environ.get("TDSC_TEST_FAIL", "").split(":")
    if spec[0] != name or len(spec) < 2 or (len(spec) > 2 and spec[2] == "main" and os.path.basename(out.rstrip("/")) == "smoke"):
        return
    marker = os.path.join(out, f".test_fail_{name}")
    n = int(open(marker).read()) if os.path.exists(marker) else 0
    if n < int(spec[1]):
        open(marker, "w").write(str(n + 1))
        raise RuntimeError(f"injected test failure {n + 1} for {name}")


def run_task(name: str, ctx, data, out) -> None:
    _test_failure(name, out)
    cfg = ctx.cfg
    arm, kind, d = parse(name)
    if arm == "TIM":
        ctx.set_dtype(load_dtype(cfg, None))
        exp_e13.run_tim(ctx, data, out)
        return
    if arm == "X12":
        ctx.set_dtype(load_dtype(cfg, None))
        ctx.free(*[r for r in list(ctx._models) if r != cfg["E13"]["x12"]["families"][kind]])
        exp_e13.run_x12(ctx, data, out, kind)
        return
    A = exp_e13.arm_of(cfg, arm)
    ctx.set_dtype(load_dtype(cfg, A))
    keep = set(roles_of(cfg, name))
    ctx.free(*[r for r in list(ctx._models) if r not in keep])
    if kind == "gen":
        exp_e13.run_gen(ctx, data, out, A)
    elif kind == "cal":
        exp_e13.run_cal(ctx, data, out, A)
    elif kind == "one":
        exp_e13.run_one(ctx, data, out, A)
    elif kind == "tree":
        exp_e13.run_tree(ctx, data, out, A, d)
    elif kind == "std":
        exp_e13.run_std(ctx, data, out, A, d)
    else:
        raise ValueError(name)


def load_dtype(cfg: dict, A) -> str:
    return (A or {}).get("dtype") or cfg["_dtype0"]


def _mark(out: str, kind: str, t: str, text: str) -> None:
    os.makedirs(os.path.join(out, kind), exist_ok=True)
    open(os.path.join(out, kind, t), "w").write(text)


def _has(out: str, kind: str, t: str) -> bool:
    return os.path.exists(os.path.join(out, kind, t))


def worker(args) -> None:
    cfg = load_cfg(args.mode, args.smoke)
    cfg["_dtype0"] = cfg.get("dtype", "bf16")
    out = args.out
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    log = Log(os.path.join(out, "logs", f"worker{args.worker}.log"), tag=f"w{args.worker}")
    ctx = Ctx(cfg, args.base, out, dev, log)
    data = load_data(PKG, cfg)
    tasks = args.tasks.split(",")
    log(f"worker {args.worker} on {dev}: tasks {tasks}")
    bad = 0
    for t in tasks:
        if _has(out, "done", t):
            log(f"skip {t} (done)")
            continue
        miss = [n for n in needs(ctx.cfg, t) if not _has(out, "done", n)]
        if miss:                                               # only the tasks that read a failed task's results are skipped
            _mark(out, "skipped", t, f"needs {miss}")
            log(f"SKIP {t}: it needs {miss}, not completed")
            bad += 1
            continue
        t0, l0 = time.time(), ctx.load_seconds
        try:
            guarded(log, t, run_task, t, ctx, data, out)
        except Exception as e:
            _mark(out, "failed", t, repr(e))
            log(f"TASK {t} FAILED after retry; the worker goes on with the tasks that do not depend on it")
            bad += 1
            try:
                ctx.free()
            except Exception:
                pass
            continue
        _mark(out, "done", t, time.strftime("%Y-%m-%d %H:%M:%S"))
        for kind in ("failed", "skipped"):                     # failed or skipped before, done now: keep a trace elsewhere
            if _has(out, kind, t):
                os.replace(os.path.join(out, kind, t), os.path.join(out, "done", f"{t}.{kind}_before"))
        load = ctx.load_seconds - l0
        append_jsonl(os.path.join(out, "timing.jsonl"), {"task": t, "seconds": time.time() - t0 - load, "load_seconds": load,
                                                         "units": units(cfg, t), "worker": args.worker})
    if bad:
        raise SystemExit(4)


# --------------------------------------------------------------------------- phases
def _out(args) -> str:
    return args.out or os.path.join(PKG, "results", args.mode)


def _plan(cfg: dict, n_workers: int, disabled: dict) -> dict:
    plan = cfg["E13"]["plan"]
    keep = lambda ts: [t for t in ts if t not in disabled]
    if n_workers >= 2:
        return {int(g): keep(plan[g]) for g in sorted(plan)}
    return {0: keep(all_tasks(cfg))}


def _probe(tok) -> list:
    return tok.encode("Speculative decoding shares 1,234 random numbers; déjà vu? 你好。")


def phase_prep(args) -> dict:
    cfg = load_cfg(args.mode, False)
    cfg["_dtype0"] = cfg.get("dtype", "bf16")
    out = _out(args)
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    log(f"TDSC N1 E13 run, mode={args.mode}, base={args.base}, pkg={PKG}")
    env = env_report()
    write_json(os.path.join(out, "environment.json"), env)
    log("environment", json.dumps(env))
    freeze = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": sha256_tree(PKG),
              "data_sha256": sha256_file(os.path.join(PKG, cfg["paths"]["data"]))}
    freeze["aggregate"] = hashlib.sha256(json.dumps(freeze["files"], sort_keys=True).encode()).hexdigest()
    write_json(os.path.join(out, "protocol_freeze.json"), freeze)
    log("protocol frozen, aggregate sha256 =", freeze["aggregate"])

    guarded(log, "E0_cpu", exp_e13.cpu_tests, os.path.join(out, "E0", "cpu_tests.json"), log, cfg, retries=0)
    if args.mode == "e13test":
        open(os.path.join(out, "RUN_COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log("E13TEST OK: known-truth tests passed (no model weights were used)")
        return {"cfg": cfg, "out": out, "log": log}
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        from n1 import prf
        for i in range(torch.cuda.device_count()):
            log("PRF GPU selftest", prf.selftest(f"cuda:{i}"))
    ctx = Ctx(cfg, args.base, out, dev, log)
    data = load_data(PKG, cfg)

    # which models are there: the Qwen models are required; every other model only disables the tasks that use it
    tasks = all_tasks(cfg)
    missing_roles = {}
    for role in sorted({r for t in tasks for r in roles_of(cfg, t)}):
        try:
            log(f"model {role}: {ctx.path_of(role)}")
        except Exception as e:
            if role in CORE_ROLES:
                raise
            missing_roles[role] = str(e)
            log(f"WARNING: model {role} ({cfg['models'][role]}) not found: the tasks that need it are not run")
    disabled = {t: f"model {r} not found" for t in tasks for r in roles_of(cfg, t) if r in missing_roles}
    for name in cfg["E13"]["arms"]:                            # an arm runs whole or not at all
        A = exp_e13.arm_of(cfg, name)
        gone = [r for r in [A["target"]] + list(A["drafters"]) if r in missing_roles]
        if gone:
            disabled.update({t: f"model {gone[0]} not found" for t in tasks if parse(t)[0] == name})

    # per arm: same tokenizer for the target and its drafters, and the cached masked tree pass on the real drafters
    checks = {}
    for name in cfg["E13"]["arms"]:
        A = exp_e13.arm_of(cfg, name)
        arm_tasks = [t for t in tasks if parse(t)[0] == name]
        raw = cfg["E13"]["arms"][name]
        if ("src" in raw and "drafters" not in raw) or not arm_tasks or any(t in disabled for t in arm_tasks):
            continue                                           # an arm that reuses the drafters of its source arm is covered by it
        try:
            vt, probe = ctx.vtok(A["target"]), _probe(ctx.tok(A["target"]))
            for d in A["drafters"]:
                assert ctx.vtok(d) == vt, f"tokenizer of {d} has another size than the target's"
                assert _probe(ctx.tok(d)) == probe, f"tokenizer of {d} encodes text differently from the target's"
                assert ctx.tok(d).get_vocab() == ctx.tok(A["target"]).get_vocab(), f"vocabulary of {d} differs from the target's"
            ctx.set_dtype(load_dtype(cfg, A))
            checks[name] = guarded(log, f"E0_mask_{name}", exp_e13.mask_checks, ctx, data, A, os.path.join(out, "E0", f"mask_checks_{name}.json"), retries=1)
        except Exception as e:
            if not A.get("optional"):
                raise
            log(f"WARNING: optional arm {name} is not run: {e!r}")
            for t in arm_tasks:
                disabled[t] = f"arm {name} failed its checks: {e!r}"
        ctx.free()
    del ctx
    write_json(os.path.join(out, "disabled_tasks.json"), disabled)
    if disabled:
        log("tasks not run in this launch:", json.dumps(disabled))

    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    forced = int(os.environ.get("TDSC_FORCE_WORKERS", "0"))   # developer hook: two CPU workers, to test the two-GPU path
    plan = _plan(cfg, max(ngpu, forced), disabled)
    _write_plan(out, plan, max(ngpu, forced) < 1)
    log("worker plan", plan, f"(ngpu={ngpu})")
    log("PREP OK")
    return {"cfg": cfg, "out": out, "log": log, "plan": plan}


def _status(cfg: dict, out: str) -> dict:
    disabled = read_json(os.path.join(out, "disabled_tasks.json")) if os.path.exists(os.path.join(out, "disabled_tasks.json")) else {}
    ls = lambda k: sorted(os.listdir(os.path.join(out, k))) if os.path.isdir(os.path.join(out, k)) else []
    tasks = [t for t in all_tasks(cfg) if t not in disabled]
    failed, skipped = [t for t in ls("failed") if t in tasks], [t for t in ls("skipped") if t in tasks]
    missing = [t for t in tasks if not _has(out, "done", t) and t not in failed and t not in skipped]
    return {"tasks": tasks, "failed_tasks": failed, "skipped_tasks": skipped, "missing_tasks": missing, "disabled_tasks": disabled}


def _write_plan(out: str, plan: dict, cpu: bool) -> None:
    with open(os.path.join(out, "worker_plan.txt"), "w") as f:
        for g, t in plan.items():
            if t:
                f.write(f"{-1 if cpu else g} {','.join(t)}\n")


def _read_plan(out: str) -> dict:
    plan = {}
    for line in open(os.path.join(out, "worker_plan.txt")):
        g, t = line.split()
        plan[max(0, int(g))] = t.split(",")
    return plan


def phase_smoke_check(args) -> dict:
    """After the quick test on the real models. A failure in a main arm aborts; a failure elsewhere only removes the
    tasks concerned from the full run, which goes on. The analysis never blocks the run."""
    out = _out(args)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    sout = os.path.join(out, "smoke")
    scfg, cfg = load_cfg(args.mode, True), load_cfg(args.mode, False)
    disabled = read_json(os.path.join(out, "disabled_tasks.json"))
    os.makedirs(sout, exist_ok=True)
    write_json(os.path.join(sout, "disabled_tasks.json"), disabled)   # the quick test ran the same list of tasks
    st = _status(scfg, sout)
    bad = st["failed_tasks"] + st["skipped_tasks"] + st["missing_tasks"]
    core = [t for t in bad if parse(t)[0] in cfg["E13"]["core_arms"]]
    if core:
        log(f"ABORT: quick test on the real models failed for tasks of the main arms: {core}")
        raise SystemExit(f"ABORT: quick test failed for {core}; see {sout}/logs")
    if bad:
        grew = True
        drop = set(bad)
        while grew:                                            # and the tasks that read their results
            more = {t for t in st["tasks"] if t not in drop and any(n in drop for n in needs(cfg, t))}
            grew = bool(more)
            drop |= more
        for t in sorted(drop):
            disabled[t] = "failed in the quick test on the real models" if t in bad else "needs a task that failed in the quick test"
        write_json(os.path.join(out, "disabled_tasks.json"), disabled)
        write_json(os.path.join(sout, "disabled_tasks.json"), disabled)
        plan = {g: [t for t in ts if t not in disabled] for g, ts in _read_plan(out).items()}
        cpu = open(os.path.join(out, "worker_plan.txt")).read().startswith("-1")
        _write_plan(out, plan, cpu)
        log(f"WARNING: quick test failed for {sorted(bad)}; these tasks and those that need them are NOT run: {sorted(drop)}. The rest goes on.")
    try:
        S = analysis_e13.analyze(scfg, sout, log)
        if S["errors"]:
            log(f"WARNING: analysis of the quick test failed in sections {sorted(S['errors'])} (the run goes on; the analysis can be redone off-line)")
    except Exception:
        log(f"WARNING: analysis of the quick test failed (the run goes on):\n{traceback.format_exc()}")
    # duration forecast of the full run, from the speed measured in the quick test (same code, same batch sizes)
    per_worker = {}
    for r in read_jsonl(os.path.join(sout, "timing.jsonl")):
        if r["task"] in disabled:
            continue
        per_worker[r["worker"]] = (per_worker.get(r["worker"], 0.0) + r.get("load_seconds", 0.0)
                                   + r["seconds"] / max(1e-9, r["units"]) * units(cfg, r["task"]))
    if per_worker:
        est = max(per_worker.values())
        end = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + est))
        log(f"FORECAST: the full run should take about {est / 60:.0f} min (per worker: "
            + ", ".join(f"{w}: {s / 60:.0f} min" for w, s in sorted(per_worker.items())) + f"), ending around {end}. "
            "Linear extrapolation of the speed measured in the quick test (same code and batch sizes), plus model loading.")
        write_json(os.path.join(out, "forecast.json"), {"seconds_per_worker": per_worker, "seconds": est, "expected_end": end})
    log("smoke OK")
    return _read_plan(out)


def _headline(S: dict, log) -> None:
    def g(x):
        return "n/a" if x is None else f"{100 * x[0]:+.1f}% [{100 * x[1]:+.1f}; {100 * x[2]:+.1f}]"

    for h in ("H11r", "H12", "H13", "H14", "H15", "H17"):
        if h == "H17" and h not in S:
            continue
        H = S.get(h)
        log(f"{h} (pre-registered): holds = {None if H is None else H.get('holds')}")
    if S.get("throughput"):
        log(f"H16 (pre-registered): holds = {S['throughput']['H16']['holds']}")
    if S.get("FP"):
        log(f"FP control (pre-registered): holds = {S['FP'].get('holds')}")
    if S.get("H12"):
        for a, v in S["H12"]["alphas"].items():
            log(f"H12 price {v['price']:.2f}: share kept {v['mean']:.3f} [{v['mean_ci95'][0]:.3f}; {v['mean_ci95'][1]:.3f}], "
                f"prediction {v['prediction']:.3f}, within tolerance: {v['within_tolerance']}")
    for name, T in S["arms"].items():
        for d, R in (T.get("trees") or {}).items():
            for n, row in R["sizes"].items():
                log(f"{name} {d} N={n}: tokens/round " + ", ".join(f"{r} {v:.3f}" for r, v in row["tokens_per_round"].items())
                    + " | gain " + ", ".join(f"{r} {g(x)}" for r, x in row["gain"].items()))


def phase_final(args) -> None:
    cfg = load_cfg(args.mode, False)
    out = _out(args)
    log = Log(os.path.join(out, "logs", "main.log"), tag="main")
    log("FINAL: analysis starts")
    st = _status(cfg, out)
    S, err = None, None
    try:                                                       # whatever happens here is written to main.log and to the archive
        if os.environ.get("TDSC_TEST_FAIL", "") == "ANALYSIS":   # developer hook
            raise RuntimeError("injected analysis failure")
        S = analysis_e13.analyze(cfg, out, log)
        _headline(S, log)
    except Exception:
        err = traceback.format_exc()
        log(f"FINAL: the analysis failed (the raw results are complete in the archive and can be analysed off-line):\n{err}")
    st["analysis_errors"] = (sorted(S["errors"]) if S else []) + (["driver"] if err else [])
    write_json(os.path.join(out, "run_status.json"), st)
    bad = st["failed_tasks"] + st["skipped_tasks"] + st["missing_tasks"]
    if bad:
        log("WARNING: failed tasks:", st["failed_tasks"], "skipped:", st["skipped_tasks"], "missing:", st["missing_tasks"])
    if st["disabled_tasks"]:
        log("tasks not run (model absent or optional arm not usable):", sorted(st["disabled_tasks"]))
    if not bad and not st["analysis_errors"]:
        open(os.path.join(out, "RUN_COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log("RUN COMPLETE" + (f" (tasks not run, see disabled_tasks.json: {len(st['disabled_tasks'])})" if st["disabled_tasks"] else ""))
    elif bad:
        log("RUN INCOMPLETE: relaunch the same command to resume (finished tasks and saved batches are kept)")
        raise SystemExit(5)
    else:
        log("RUN COMPLETE BUT ANALYSIS INCOMPLETE: all tasks are done; sections in error: " + ", ".join(st["analysis_errors"]))
        raise SystemExit(6)


def launch_workers(mode: str, base: str, out: str, smoke: bool, plan: dict, log: Log) -> list:
    """Local tests only (the server launcher starts the workers from bash)."""
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    procs = []
    for gpu, tasks in plan.items():
        if not tasks:
            continue
        env = dict(os.environ)
        if ngpu >= 1:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [sys.executable, os.path.join(PKG, "run_e13.py"), "--mode", mode, "--base", base, "--out", out,
               "--worker", str(gpu), "--tasks", ",".join(tasks)] + (["--smoke"] if smoke else [])
        procs.append(subprocess.Popen(cmd, env=env))
    return [p.wait() for p in procs]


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
    if args.mode == "e13test":
        return
    codes = launch_workers(args.mode, args.base, os.path.join(P["out"], "smoke"), True, P["plan"], P["log"])
    if any(codes):
        P["log"](f"quick-test worker exit codes {codes}")
    plan = phase_smoke_check(args)
    codes = launch_workers(args.mode, args.base, P["out"], False, plan, P["log"])
    if any(codes):
        P["log"](f"worker exit codes {codes}")
    phase_final(args)


if __name__ == "__main__":
    main()
