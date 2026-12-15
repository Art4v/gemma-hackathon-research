"""Task preflight (Stage 2, issue #5 comments 7722658503 and 7749476421): once per task, in processes that never load a candidate,
compile the chip's reference programs for a v6e-1 without a chip and measure the reference's cost on the CPU. The CPU judge reads
the result (judge_v2 --preflight) instead of compiling references per candidate; make_pack_v2 --preflight leaves out the tasks it
rules out; `report` counts what candidate cost thresholds would exclude before anyone adopts them.

  python3 gen2/judge/preflight.py run --tasks-dir ROOT --split pool=training_pool.json --split practice=practice.json \\
      --out task_preflight.json [--workers 4] [--cap-gb 64] [--timeout 1800] [--compile-timeout 1200] [--sizes realistic awkward]
  python3 gen2/judge/preflight.py report task_preflight.json --split pool=... --split practice=... [--rss-gb 16 32 64]
      [--seconds 300 900 1800]

Tasks: ROOT/<task id>/task.py and ROOT/<task id>/sizes.json (the sizes stream's file, whose "family" the report groups by); the
ids come from the split files (gen2/splits: training_pool.json's task_ids, practice.json's in_distribution and ood).
Per task, two fresh processes under sandbox_v2's RSS watchdog (not its sandbox: the task modules are ours, not model-written):
  compile  core_v2.tpu_compile_refs at all four sizes (xla, key, and jaxbench for a non-bf16 task); needs jax[tpu] and libtpu;
  cost     core_v2.reference(), the function the chip runs, on the CPU backend at --sizes in turn, keeping each size's
           reference as tpu_v2's TaskState does: peak RSS of the process tree and wall seconds per size.
The cost measures neither chip time (XLA:CPU and the v6e differ per op), HBM, the candidate's memory nor libtpu's; its RSS
includes XLA:CPU temporaries that live in HBM on the chip. A process is killed at --cap-gb (or when the host's available memory
drops under 20%: that task is not recorded and runs again on the next invocation) and at --timeout seconds per size.
--workers is capped so that workers x --cap-gb stays within 80% of the host's memory.

task_preflight.json: {"schema", "tasks": {judge_v2.preflight_key(code, sizes, versions): entry}}, the key binding the task
module's and sizes' sha256 and the jax, jaxlib and libtpu versions, so a stale entry is never used. entry: {task, split,
family, task_key, task_sha256, sizes_sha256, versions, utc,
  compile: {status: ok | unavailable | timeout | memory | crashed, why?, sizes: {size: {xla | key | jaxbench:
            {memory} | {failed, msg}}}},
  cost: {end, rc, cap_gb, timeout_s, peak_rss_gb, sizes: {size: {wall_s, peak_rss_gb}}, failed?: {size, error}, why?}}.
Written after every task; resumable (a task whose key is already there is skipped, unless its cost measurement stopped at
a lower --cap-gb or --timeout than this run's: see ceiling_raised). Not in judge_v2.JUDGE_FILES.
"""
import argparse, collections, concurrent.futures as cf, datetime as dt, json, os, pathlib, resource, shutil, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402

SCHEMA = "gen2-task-preflight/1"
START_S = 120  # interpreter and JAX start-up, on top of the per-size budget
HOST_SHARE = 0.8  # of the host's memory that workers x --cap-gb may claim


def split_ids(obj: dict) -> list:
    """Task ids of a gen2/splits file: training_pool.json's task_ids, practice.json's in_distribution and ood."""
    return list(obj.get("task_ids") or []) + list(obj.get("in_distribution") or []) + list(obj.get("ood") or [])


def compile_result(lines: list, res: dict, err: str = "") -> dict:
    """The compile entry from the compile child's lines and sandbox_v2._spawn's result. Pure."""
    sizes = {l["size"]: l["programs"] for l in lines if "programs" in l}
    unavailable = next((l["unavailable"] for l in lines if "unavailable" in l), None)
    if unavailable:
        return {"status": "unavailable", "why": unavailable, "sizes": sizes}
    if len(sizes) == len(J.SIZES):
        return {"status": "ok", "sizes": sizes}
    status = {"timeout": "timeout", "memory": "memory"}.get(res["end"], "crashed")
    return {"status": status, "why": f"rc {res['rc']}: {err[-300:]}" if status == "crashed" else f"{res['end']} at "
            f"{next(s for s in J.SIZES if s not in sizes)}", "sizes": sizes}


def cost_result(sizes: list, lines: list, res: dict, cap_gb: float, timeout_s: float, err: str = "") -> dict:
    """The cost entry from the cost child's per-size lines and sandbox_v2._spawn's result: measurements only, no threshold. Pure."""
    out = {"end": res["end"], "rc": res["rc"], "cap_gb": cap_gb, "timeout_s": timeout_s, "peak_rss_gb": res["peak_rss_gb"],
           "sizes": {l["size"]: {"wall_s": l["wall_s"], "peak_rss_gb": l["peak_rss_gb"]} for l in lines if "wall_s" in l}}
    failed = next((l for l in lines if "error" in l), None)
    if failed:
        out["failed"] = {"size": failed["size"], "error": failed["error"]}
    elif res["end"] == "exit" and (res["rc"] or len(out["sizes"]) < len(sizes)):
        out["why"] = f"rc {res['rc']}: {err[-300:]}"
    return out


def _rss(entry: dict, gb: float) -> str:
    """'yes' if the reference's peak RSS is over gb, 'no' if not, 'unknown' if it was killed at a cap of at most gb."""
    c = entry.get("cost") or {}
    if c.get("end") == "memory":
        return "yes" if c["cap_gb"] > gb else "unknown"
    return "yes" if (c.get("peak_rss_gb") or 0) > gb else "no"


def _secs(entry: dict, s: float) -> str:
    """As _rss for the slowest size's wall seconds; a timed-out size took at least timeout_s."""
    c = entry.get("cost") or {}
    if c.get("end") == "timeout":
        return "yes" if c["timeout_s"] > s else "unknown"
    return "yes" if max((x["wall_s"] for x in (c.get("sizes") or {}).values()), default=0) > s else "no"


def why_excluded(entry: dict, max_rss_gb: float | None = None, max_seconds: float | None = None) -> str:
    """Why a task should not be packed: a reference the chip cannot compile, a reference that raised on the CPU, or (when given)
    a cost over max_rss_gb or max_seconds, 'unknown' counting as over. '' when none applies."""
    u = J.preflight_unjudgeable(entry)
    if u:
        return f"task_unjudgeable: {u['program']} reference does not compile at {u['size']}: {u['error']}"
    f = (entry.get("cost") or {}).get("failed")
    if f:
        return f"reference failed on the CPU at {f['size']}: {f['error']}"
    if max_rss_gb is not None and _rss(entry, max_rss_gb) != "no":
        return f"reference over {max_rss_gb} GB host RSS ({entry['cost']['peak_rss_gb']} GB, {entry['cost']['end']})"
    if max_seconds is not None and _secs(entry, max_seconds) != "no":
        return f"reference over {max_seconds} s at a size ({entry['cost']['end']})"
    return ""


def exclusions(data: dict, items: list, max_rss_gb: float | None = None, max_seconds: float | None = None) -> dict:
    """{task: why} for make_pack_v2: the items' tasks whose preflight entries (any versions) rule them out. Tasks with no
    entry are not excluded."""
    import core_v2
    by_key = collections.defaultdict(list)
    for e in data["tasks"].values():
        by_key[e["task_key"]].append(e)
    out = {}
    for it in items:
        for e in by_key.get(core_v2.RefCache.task_key(it["task_code"], it["sizes"]), []):
            why = why_excluded(e, max_rss_gb, max_seconds)
            if why:
                out[it["task"]] = why
    return out


def report(data: dict, splits: dict, rss_gb: list, seconds: list) -> str:
    """Per split and family: tasks, measured, unjudgeable (compile), reference failed on CPU, and per threshold how many it would
    exclude; 'N+u' when u more were killed at a cap below the threshold (undetermined). Pure."""
    by_task = {e["task"]: e for e in data["tasks"].values()}
    cols = ["tasks", "measured", "unjudgeable", "ref_failed", *[f"rss>{g:g}GB" for g in rss_gb], *[f">{s:g}s" for s in seconds]]
    lines = []
    for name, ids in splits.items():
        rows = collections.defaultdict(lambda: collections.Counter())
        for tid in ids:
            e = by_task.get(tid)
            fam = (e or {}).get("family") or "?"
            for r in (rows[fam], rows["ALL"]):
                r["tasks"] += 1
                if not e:
                    continue
                r["measured"] += 1
                r["unjudgeable"] += bool(J.preflight_unjudgeable(e))
                r["ref_failed"] += bool((e.get("cost") or {}).get("failed"))
                for g in rss_gb:
                    r[(f"rss>{g:g}GB", _rss(e, g))] += 1
                for s in seconds:
                    r[(f">{s:g}s", _secs(e, s))] += 1
        lines += [f"## {name} ({len(ids)} tasks)", "family".ljust(20) + "".join(c.rjust(14) for c in cols)]
        for fam in sorted(rows, key=lambda f: (f == "ALL", f)):
            r = rows[fam]
            cell = lambda c: (str(r[c]) if c in ("tasks", "measured", "unjudgeable", "ref_failed") else
                              str(r[(c, "yes")]) + (f"+{r[(c, 'unknown')]}" if r[(c, "unknown")] else ""))
            lines.append(fam.ljust(20) + "".join(cell(c).rjust(14) for c in cols))
        lines.append("")
    return "\n".join(lines)


# ---- children (fresh processes, one task each; never a candidate) ----

def _child(mode: str) -> None:
    p = json.loads(sys.stdin.read())
    import core_v2 as C
    C.init(cpu=True)
    task = C.Task(p["task"], p["task_code"], p["sizes"])
    if mode == "compile":
        for s in C.SIZES:
            try:
                r = C.tpu_compile_refs(task, s)
            except Exception as e:  # noqa: BLE001  tpu_compile_refs raises only when the deviceless compiler is unavailable
                print(json.dumps({"unavailable": f"{type(e).__name__}: {C.bound(str(e))[:300]}"}), flush=True)
                return
            print(C.dumps({"size": s, "programs": r}), flush=True)
        return
    import inputs_v2 as iv
    seeds, kept = iv.fresh_seeds(p["which"]), []
    per_gb = 2 ** 30 if sys.platform == "darwin" else 2 ** 20  # ru_maxrss: bytes on macOS, KiB on Linux
    for s in p["which"]:
        t0 = time.time()
        try:
            kept.append(C.reference(task, s, seeds[s], check_determinism=not kept))
        except Exception as e:  # noqa: BLE001  the reference's failure is the finding
            print(json.dumps({"size": s, "error": f"{type(e).__name__}: {C.bound(str(e))[:500]}"}), flush=True)
            return
        print(json.dumps({"size": s, "wall_s": round(time.time() - t0, 2),
                          "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / per_gb, 2)}), flush=True)


def _spawn(mode: str, payload: dict, timeout_s: float, cap_gb: float) -> tuple:
    import sandbox_v2
    scratch = tempfile.mkdtemp(prefix="jv2_preflight_")
    try:
        pathlib.Path(scratch, "payload.json").write_text(json.dumps(payload))
        res = sandbox_v2._spawn([sys.executable, str(HERE / "preflight.py"), "--child", mode], scratch, f"{scratch}/payload.json",
                                timeout_s, int(cap_gb * 2 ** 20))
        lines = [json.loads(l) for l in open(f"{scratch}/out") if l.startswith("{")]
        return lines, res, pathlib.Path(scratch, "err").read_text(errors="replace")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _low(res: dict, cap_gb: float) -> bool:
    """Killed because the host ran low on memory (other workers), not for this task's own size: not a measurement."""
    return res["end"] == "memory" and res["peak_rss_gb"] <= cap_gb


def preflight_task(t: dict, a) -> dict | None:
    payload = {"task": t["task"], "task_code": t["code"], "sizes": t["sizes"]}
    lines, res, err = _spawn("compile", payload, a.compile_timeout, a.cap_gb)
    if _low(res, a.cap_gb):
        return None
    comp = compile_result(lines, res, err)
    budget = a.timeout * len(a.sizes)
    lines, res, err = _spawn("cost", {**payload, "which": a.sizes}, budget + START_S, a.cap_gb)
    if _low(res, a.cap_gb):
        return None
    import core_v2
    return {"task": t["task"], "split": t["split"], "family": t["sizes"].get("family"),
            "task_key": core_v2.RefCache.task_key(t["code"], t["sizes"]), "task_sha256": J.sha256(t["code"]),
            "sizes_sha256": J.sha256(json.dumps(t["sizes"], sort_keys=True)), "versions": a.versions,
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "compile": comp,
            "cost": cost_result(a.sizes, lines, res, a.cap_gb, a.timeout, err)}


def workers(n: int, cap_gb: float) -> int:
    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    return max(1, min(n, int(HOST_SHARE * total_gb // cap_gb)))


def _splits(pairs: list) -> dict:
    out = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        out[name] = split_ids(json.loads(pathlib.Path(path).read_text()))
    return out


def ceiling_raised(e: dict, cap_gb: float, timeout_s: float) -> bool:
    """A task whose cost measurement stopped at a lower ceiling than this run's is measured again, so a second pass at a
    higher --cap-gb (or --timeout) over the same file redoes only the tasks the first pass capped (issue #5)."""
    c = e.get("cost") or {}
    return ((c.get("end") == "memory" and c.get("cap_gb", 0) < cap_gb)
            or (c.get("end") == "timeout" and c.get("timeout_s", 0) < timeout_s))


def cmd_run(a) -> None:
    root, out = pathlib.Path(a.tasks_dir), pathlib.Path(a.out)
    data = json.loads(out.read_text()) if out.exists() else {"schema": SCHEMA, "tasks": {}}
    a.versions = J.preflight_versions()
    todo, missing = [], []
    for split, ids in _splits(a.split).items():
        for tid in ids:
            d = root / tid
            if not (d / "task.py").is_file() or not (d / "sizes.json").is_file():
                missing.append(tid)
                continue
            t = {"task": tid, "split": split, "code": (d / "task.py").read_text(), "sizes": json.loads((d / "sizes.json").read_text())}
            e = data["tasks"].get(J.preflight_key(t["code"], t["sizes"], a.versions))
            if e is None or ceiling_raised(e, a.cap_gb, a.timeout):
                todo.append(t)
    n = workers(a.workers, a.cap_gb)
    print(f"{len(todo)} tasks to run, {len(missing)} without task.py/sizes.json ({missing[:5]}), {n} workers, versions "
          f"{a.versions}", flush=True)
    with cf.ThreadPoolExecutor(n) as ex:
        futs = {ex.submit(preflight_task, t, a): t for t in todo}
        for f in cf.as_completed(futs):
            t, e = futs[f], f.result()
            if e is None:
                print(t["task"], "host memory ran low: not recorded, run again", flush=True)
                continue
            data["tasks"][J.preflight_key(t["code"], t["sizes"], a.versions)] = e
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=1) + "\n")
            tmp.replace(out)
            print(t["task"], e["compile"]["status"], e["cost"]["end"], e["cost"]["peak_rss_gb"], "GB",
                  why_excluded(e) or "ok", flush=True)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        return _child(argv[1])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--tasks-dir", required=True); p.add_argument("--out", required=True)
    p.add_argument("--split", action="append", required=True, help="NAME=FILE, a gen2/splits file (repeatable)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cap-gb", type=float, default=64.0, help="RSS at which a task's process is killed (its measurement ceiling)")
    p.add_argument("--timeout", type=float, default=1800.0, help="cost: seconds per size (the measurement ceiling)")
    p.add_argument("--compile-timeout", type=float, default=1200.0, help="compile: seconds for all four sizes")
    p.add_argument("--sizes", nargs="*", default=["realistic", "awkward"], help="cost: the sizes the chip computes a reference at")
    p = sub.add_parser("report")
    p.add_argument("preflight"); p.add_argument("--split", action="append", required=True, help="NAME=FILE (repeatable)")
    p.add_argument("--rss-gb", type=float, nargs="*", default=[16, 32, 64])
    p.add_argument("--seconds", type=float, nargs="*", default=[300, 900, 1800])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    print(report(json.loads(pathlib.Path(a.preflight).read_text()), _splits(a.split), a.rss_gb, a.seconds))


if __name__ == "__main__":
    main()
