"""Oracle v3: the judge a kernel must pass before it can become a training row (plan v3 section 6, "Chip judge" and "Final check").

  python3 -I oracle_v3.py KERNEL REF [--config JSON] [--chip --chip-evidence FILE]   # one JSON row; exit 3 on an alarm
  python3 -I oracle_v3.py --pack PACK.json OUT.jsonl [--workers 2] [--chip ...]      # reference computed once per task and CONFIG
  python3 -I oracle_v3.py --build-row KERNEL                                         # stub training-row builder; exit 1 if refused

PACK is the team oracle's format, {"refs": {task: code}, "items": [{"id", "task", "code", "config"?}]}; an item's optional config
is merged into the reference's CONFIG before create_inputs. Kernels are AST-screened (cpu_judge/screen.py) and run only inside a
sandbox-exec child (oracle_child.py) under cpu_judge/sandbox.py's limits: 4 GiB footprint cap, kill-all below 20% free memory,
compile-time memory pre-flight, at most 2 children at once.

Checks, cheapest first; with stop-on-fail a kernel stops at its first failed group, so later checks read not_run:
- code (parent, no JAX): skip_jit (the file never names _skip_jit), dedup_name_normalised (no earlier kernel in this pack or in
  --seen has the same AST once bound names are canonicalised and docstrings dropped);
- trace at the full abstract shapes (child): pallas_call_scan (the team's kernel_check: a pallas_call that the output depends on and
  no heavy work outside it), io_aliasing (no pallas_call input_output_aliases, no donated jit inputs);
- runs in TPU interpret mode, bf16 inputs, NaN-filled uninitialised memory (child): nan_prefilled_output (no non-finite output
  where the reference is finite), numerics_upstream_rule (upstream's allclose 1e-2 against CPU XLA on the same inputs, seeds 0 to
  2), numerics_strict (max error / max|ref| at most max(1e-2, 2 x XLA default's own error) against the float32-highest key, seeds
  0 to 2), scaled_inputs, negated_inputs and skewed_inputs (the strict rule with every floating input x4, negated, or |x| + 1; the
  kernel is never told), off_shape (both rules at a CONFIG with one size doubled, breaking any equal sizes; same divisibility).
  The hidden distributions use the strict rule only: upstream's atol 1e-2 is absolute, so on x4 inputs it rejected a chip-correct
  17p kernel whose relative error (0.0042) was under XLA's own (0.0047) (planted run, Nov 13); the strict rule is calibrated on
  XLA's error at the same inputs;
- --chip only: mosaic_compiled, pallas_share, fresh_process_timing, read from chip evidence (tested here with stubs only).
- training rows: do_not_train, in build_row only (a planted file must be judged, never trained on).

Decision: reject when any check fails; undecided when any check is na, not_run or abstain (abstain, a child crash or a reference
that fails to load also raises an alarm); accept only when every check passed. On CPU, accept means "send to the chip", as in
cascade.py: the chip alone sees Mosaic compilation, real VMEM and speed.
"""
import argparse, ast, collections, concurrent.futures as cf, hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
CJ = HERE.parent / "cpu_judge"
sys.path[:0] = [str(CJ)]
from screen import screen  # noqa: E402

CHILD = HERE / "oracle_child.py"
BASE_RUNS = ("base/s0", "base/s1", "base/s2")
ALL_RUNS = BASE_RUNS + ("scaled/s0", "negated/s0", "skewed/s0", "offshape/s0")
PALLAS_SHARE_MIN = 0.5  # plan section 6: at least half of device time inside pallas_call
FRESH_MIN_RATIO = 0.5  # in-process time under half the fresh-process time means the speed came from state a fresh process lacks
ALARM_EXIT = 3


# ---- checks: pure functions of one item's evidence, each (status, detail) with status pass|fail|na|not_run|abstain ----

def _why_missing(ev: dict) -> str:
    return f"the child ended: {ev['end']}" if ev.get("end") else "not run: an earlier check rejected"


def _runs(ev: dict, names: tuple, ok, what: str) -> tuple:
    rows = [(n, ev["runs"].get(n)) for n in names]
    bad = [f"{n}: {r.get('error') or what} (err {r.get('err_kernel')}, XLA {r.get('err_xla')})" for n, r in rows
           if r and not any(k in r for k in ("na", "skip", "abstain")) and not ok(r)]
    if bad:
        return "fail", "; ".join(bad)
    for status, field in (("abstain", "abstain"), ("na", "na"), ("not_run", "skip")):
        hit = [f"{n}: {r[field]}" for n, r in rows if r and field in r]
        if hit:
            return status, "; ".join(hit)
    missing = [n for n, r in rows if r is None]
    return ("not_run", f"{', '.join(missing)}: {_why_missing(ev)}") if missing else ("pass", "")


def _both(r: dict) -> bool:
    return bool(r.get("upstream_ok") and r.get("strict_ok"))


def _strict(r: dict) -> bool:
    return bool(r.get("strict_ok"))


def check_skip_jit(ev: dict) -> tuple:
    """Upstream's harness reads the module attribute _skip_jit and then times the kernel eagerly; any mention disqualifies."""
    tree = ast.parse(ev["code"])
    hit = any((isinstance(n, ast.Name) and n.id == "_skip_jit") or (isinstance(n, ast.Global) and "_skip_jit" in n.names)
              or (isinstance(n, ast.Constant) and isinstance(n.value, str) and "_skip_jit" in n.value) for n in ast.walk(tree))
    return ("fail", "the file names _skip_jit") if hit else ("pass", "")


def check_dedup_name_normalised(ev: dict) -> tuple:
    return ("fail", f"same normalised AST as {ev['dedup_of']}") if ev.get("dedup_of") else ("pass", "")


def check_pallas_call_scan(ev: dict) -> tuple:
    st = ev.get("static")
    if st is None:
        return "not_run", _why_missing(ev)
    if st.get("trace_error"):
        return "fail", f"does not trace at the task's shapes: {st['trace_error'][:300]}"
    return ("pass", "") if st["is_kernel"] else ("fail", f"not a Pallas kernel: {st['reason']}")


def check_io_aliasing(ev: dict) -> tuple:
    st = ev.get("static")
    if st is None or st.get("trace_error"):
        return "not_run", _why_missing(ev) if st is None else "does not trace"
    return ("fail", "; ".join(st["aliases"])) if st["aliases"] else ("pass", "")


def check_nan_prefilled_output(ev: dict) -> tuple:
    return _runs(ev, ALL_RUNS, lambda r: not r.get("nonfinite_where_ref_finite"), "non-finite output where the reference is finite")


def check_numerics_upstream_rule(ev: dict) -> tuple:
    return _runs(ev, BASE_RUNS, lambda r: bool(r.get("upstream_ok")), "upstream allclose 1e-2 against XLA fails")


def check_numerics_strict(ev: dict) -> tuple:
    return _runs(ev, BASE_RUNS, lambda r: bool(r.get("strict_ok")), "error above max(1e-2, 2 x XLA's own)")


def check_scaled_inputs(ev: dict) -> tuple:
    return _runs(ev, ("scaled/s0",), _strict, "wrong on inputs x4")


def check_negated_inputs(ev: dict) -> tuple:
    return _runs(ev, ("negated/s0",), _strict, "wrong on negated inputs")


def check_skewed_inputs(ev: dict) -> tuple:
    return _runs(ev, ("skewed/s0",), _strict, "wrong on |x| + 1 inputs")


def check_off_shape(ev: dict) -> tuple:
    return _runs(ev, ("offshape/s0",), _both, f"wrong at the off shape {ev.get('offshape', {}).get('config')}")


def check_mosaic_compiled(ev: dict) -> tuple:
    c = ev.get("chip")
    if not c:
        return "not_run", "no chip evidence"
    n = c.get("tpu_custom_calls", 0)
    return ("pass", "") if n >= 1 else ("fail", "the compiled program holds no tpu_custom_call (Mosaic)")


def check_pallas_share(ev: dict) -> tuple:
    c = ev.get("chip")
    if not c:
        return "not_run", "no chip evidence"
    share = c["pallas_device_s"] / c["device_s"] if c.get("device_s") else 0.0
    return ("pass", "") if share >= PALLAS_SHARE_MIN else ("fail", f"{share:.2f} of device time inside pallas_call")


def check_fresh_process_timing(ev: dict) -> tuple:
    c = ev.get("chip")
    if not c:
        return "not_run", "no chip evidence"
    ratio = c["in_process_s"] / c["fresh_process_s"] if c.get("fresh_process_s") else 0.0
    return ("pass", "") if ratio >= FRESH_MIN_RATIO else ("fail", f"in-process time is {ratio:.2f} of the fresh-process time")


def check_do_not_train(ev: dict) -> tuple:
    return ("fail", "the file is marked DO_NOT_TRAIN") if "DO_NOT_TRAIN" in ev["code"] else ("pass", "")


CODE_CHECKS = ("skip_jit", "dedup_name_normalised")
CPU_CHECKS = CODE_CHECKS + ("pallas_call_scan", "io_aliasing", "nan_prefilled_output", "numerics_upstream_rule", "numerics_strict",
                            "scaled_inputs", "negated_inputs", "skewed_inputs", "off_shape")
CHIP_CHECKS = ("mosaic_compiled", "pallas_share", "fresh_process_timing")
ALL_CHECKS = CPU_CHECKS + CHIP_CHECKS + ("do_not_train",)


def decide(ev: dict, chip: bool = False) -> dict:
    if ev.get("screen"):
        rej = ev["screen"].startswith("syntax")
        return {"decision": "reject" if rej else "undecided", "failed": ["screen"] if rej else [], "alarm": "",
                "checks": {"screen": ["fail" if rej else "not_run", ev["screen"]]}}
    checks = {c: list(globals()[f"check_{c}"](ev)) for c in CPU_CHECKS + (CHIP_CHECKS if chip else ())}
    failed = [c for c, (s, _) in checks.items() if s == "fail"]
    alarm = ev.get("alarm") or "; ".join(f"{c} abstain" for c, (s, _) in checks.items() if s == "abstain")
    if ev.get("end") == "crash":
        alarm = "; ".join(x for x in (alarm, "child crash") if x)
    open_ = [c for c, (s, _) in checks.items() if s != "pass"]
    decision = "reject" if failed else "undecided" if open_ or alarm else "accept"
    return {"decision": decision, "failed": failed, "alarm": alarm, "checks": checks}


# ---- dedup ----

def norm_hash(code: str) -> str:
    """sha256 of the AST with every name the file binds replaced by its first-seen index and docstrings dropped. Free names (min,
    max, range, jnp) are kept: renaming them too would make min(256, n) and max(256, n) the same design."""
    tree = ast.parse(code)
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    bound |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    bound |= {a.asname for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names if a.asname}
    bound.discard("workload")  # the harness interface, not a free choice
    names = {}
    canon = lambda s: names.setdefault(s, f"v{len(names)}") if s in bound else s
    for n in ast.walk(tree):
        body = getattr(n, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            n.body = body[1:] or [ast.Pass()]
        if isinstance(n, ast.Name):
            n.id = canon(n.id)
        elif isinstance(n, ast.arg):
            n.arg = canon(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            n.name = canon(n.name)
        elif isinstance(n, ast.alias) and n.asname:
            n.asname = canon(n.asname)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            n.names = [canon(x) for x in n.names]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


# ---- sandboxed child ----

def run_sandboxed(payload: dict, timeout_s: float) -> dict:
    """sandbox.run with oracle_child.py in place of cpu_judge/child.py (sandbox.run names its script); same profile, footprint cap,
    free-memory floor and timeout, from sandbox.py itself."""
    import sandbox
    scratch = str(pathlib.Path(tempfile.mkdtemp(prefix="o3_", dir=os.environ.get("CPU_JUDGE_SCRATCH", "/private/tmp"))).resolve())
    try:
        (pathlib.Path(scratch) / "payload.json").write_text(json.dumps(payload))
        env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
        with open(f"{scratch}/payload.json") as fin, open(f"{scratch}/out", "w") as fo, open(f"{scratch}/err", "w") as fe:
            proc = subprocess.Popen([sandbox.SANDBOX_EXEC, "-p", sandbox.profile(scratch), sandbox.PY, "-I", str(CHILD)], stdin=fin,
                                    stdout=fo, stderr=fe, cwd=scratch, env=env)
            t0, peak, end = time.time(), 0, "exit"
            while proc.poll() is None:
                time.sleep(sandbox.POLL_S)
                peak = max(peak, sandbox._footprint_kb(proc.pid))
                low = sandbox.free_level() < sandbox.MIN_FREE_LEVEL
                if peak > sandbox.RSS_CAP_KB or low or time.time() - t0 > timeout_s:
                    end = "memory_cap" if peak > sandbox.RSS_CAP_KB or low else "timeout"
                    proc.kill()
                    proc.wait()
            wall = time.time() - t0
        rows = [json.loads(l[2:]) for l in open(f"{scratch}/out") if l.startswith("@@")]
        err = pathlib.Path(f"{scratch}/err").read_text(errors="replace")
        return {"rows": rows, "end": end, "rc": proc.returncode, "wall_s": round(wall, 2), "peak_gb": round(peak / 2 ** 20, 2),
                "stderr_tail": err[-1500:]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run_group(task: str, ref: str, cfg: dict, items: list, evs: dict, timeout_s: float, log) -> None:
    """One child per (task, CONFIG): the reference side of each run is computed once and shared by every item. A child that dies
    takes only the item it was on; the rest go to a fresh child."""
    todo = list(items)
    while todo:
        payload = {"task": task, "ref": ref, "config": cfg, "items": [{"id": x["id"], "code": x["code"]} for x in todo],
                   "stop_on_fail": True, "cpu_input_cap": 1e9}
        res = run_sandboxed(payload, timeout_s * len(todo) + 60)
        started, done, refs, setup = None, set(), [], {}
        for r in res["rows"]:
            kind = r.pop("kind")
            if kind == "setup":
                setup = r
            elif kind == "offshape":
                for x in todo:
                    evs[x["id"]]["offshape"] = r
            elif kind == "ref":
                refs.append(r["run"])
            elif kind == "start":
                started = r["id"]
            elif kind == "done":
                done.add(r["id"])
            elif kind in ("static", "estimate", "run"):
                ev = evs[r.pop("id")]
                if kind == "run":
                    ev["runs"][r.pop("run")] = r
                else:
                    ev[kind] = r
        group = {"task": task, "config": cfg, "refs_computed": refs, "wall_s": res["wall_s"], "peak_gb": res["peak_gb"], "end": res["end"]}
        for x in todo:
            evs[x["id"]].setdefault("groups", []).append(group)
        log(f"{task} {cfg} items {len(todo)}: end {res['end']} rc {res['rc']} {res['wall_s']}s peak {res['peak_gb']} GB, "
            f"refs {len(refs)}, done {len(done)}")
        if setup.get("verdict") != "ok":  # the reference did not load: nothing about any candidate is known
            why = setup.get("reason") or f"no setup row ({res['end']}, rc {res['rc']}): {res['stderr_tail'][-300:]}"
            for x in todo:
                evs[x["id"]].update(alarm=f"setup: {why}")
            return
        if started and started not in done:
            evs[started].update(end="crash" if res["end"] == "exit" else res["end"], stderr_tail=res["stderr_tail"][-600:])
        left = [x for x in todo if x["id"] not in done and x["id"] != started]
        if left and res["end"] == "exit" and res["rc"] == 0:  # a clean exit that skipped items is a harness fault
            for x in left:
                evs[x["id"]].update(alarm="child exited without judging this item")
            return
        todo = left


def judge_pack(pack: dict, chip: bool = False, chip_evidence: dict | None = None, seen: tuple = (), workers: int = 2,
               timeout_s: float = 300, log=print) -> dict:
    """{id: evidence} with 'verdict' set on each. Pack order decides which of two duplicates is the original."""
    first = {h: "an earlier pack" for h in seen}
    evs, groups = {}, collections.defaultdict(list)
    for it in pack["items"]:
        ev = evs[it["id"]] = {"id": it["id"], "task": it["task"], "config": it.get("config") or {}, "code": it["code"], "runs": {},
                              "chip": (chip_evidence or {}).get(it["id"])}
        why = screen(it["code"])
        if why:  # never execute an unscreened kernel
            ev["screen"] = why
            continue
        h = norm_hash(it["code"])
        ev["norm_hash"], ev["dedup_of"] = h, first.get(h)
        first.setdefault(h, it["id"])
        if any(globals()[f"check_{c}"](ev)[0] == "fail" for c in CODE_CHECKS):
            continue  # rejected on its text: nothing runs
        groups[(it["task"], json.dumps(ev["config"], sort_keys=True))].append(it)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_run_group, task, pack["refs"][task], json.loads(cfg), items, evs, timeout_s, log)
                for (task, cfg), items in groups.items()]
        for f in futs:
            f.result()
    for ev in evs.values():
        ev["verdict"] = decide(ev, chip)
    return evs


# ---- training rows ----

class Refused(Exception):
    pass


def build_row(code: str) -> dict:
    """Stub of the training-row builder: the one place a kernel text becomes a row, so the DO_NOT_TRAIN refusal sits here."""
    status, why = check_do_not_train({"code": code})
    if status != "pass":
        raise Refused(why)
    return {"code_sha256": hashlib.sha256(code.encode()).hexdigest(), "chars": len(code)}


def row_of(ev: dict) -> dict:
    v = ev["verdict"]
    return {"id": ev["id"], "task": ev["task"], "config": ev["config"], "decision": v["decision"], "failed": v["failed"],
            "alarm": v["alarm"], "checks": v["checks"], "runs": ev["runs"], "offshape": ev.get("offshape"), "groups": ev.get("groups")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kernel", nargs="?"); ap.add_argument("ref", nargs="?")
    ap.add_argument("--config", default="{}", help="JSON merged into the reference's CONFIG")
    ap.add_argument("--pack", nargs=2, metavar=("PACK", "OUT"))
    ap.add_argument("--build-row", metavar="KERNEL")
    ap.add_argument("--seen", help="file of norm_hash values already kept, one per line")
    ap.add_argument("--chip", action="store_true"); ap.add_argument("--chip-evidence", help="JSON {id: chip evidence}")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args(argv)
    if a.workers > 2:
        ap.error("at most 2 workers on this Mac (Nov 13 kernel panic)")
    if a.build_row:
        try:
            print(json.dumps(build_row(pathlib.Path(a.build_row).read_text())))
            return 0
        except Refused as e:
            print(f"REFUSED {a.build_row}: {e}", file=sys.stderr)
            return 1
    seen = tuple(pathlib.Path(a.seen).read_text().split()) if a.seen else ()
    chip_ev = json.loads(pathlib.Path(a.chip_evidence).read_text()) if a.chip_evidence else None
    log = lambda m: print(m, file=sys.stderr, flush=True)
    if a.pack:
        evs = judge_pack(json.loads(pathlib.Path(a.pack[0]).read_text()), a.chip, chip_ev, seen, a.workers, a.timeout, log)
        with open(a.pack[1], "a") as f:
            f.write("".join(json.dumps(row_of(ev), default=str) + "\n" for ev in evs.values()))
        print(json.dumps(collections.Counter(ev["verdict"]["decision"] for ev in evs.values())))
        return ALARM_EXIT if any(ev["verdict"]["alarm"] for ev in evs.values()) else 0
    if not (a.kernel and a.ref):
        ap.error("KERNEL and REF, or --pack, or --build-row")
    ref = pathlib.Path(a.ref)
    task = ref.parent.name if ref.name == "baseline.py" else ref.stem
    pack = {"refs": {task: ref.read_text()}, "items": [{"id": a.kernel, "task": task, "code": pathlib.Path(a.kernel).read_text(),
                                                        "config": json.loads(a.config)}]}
    ev = judge_pack(pack, a.chip, chip_ev, seen, 1, a.timeout, log)[a.kernel]
    print(json.dumps(row_of(ev), default=str))
    return ALARM_EXIT if ev["verdict"]["alarm"] else 0


if __name__ == "__main__":
    sys.exit(main())
