"""The TPU half of judge v2 for one shard of a pack (make_pack_v2.py), v1's tpu_oracle main loop with v2's sizes, variants and
timings, and with crash isolation built in. Run by the pack's run.sh through crashloop_v2.py; see judge_v2.py for the row.

  python judge/judge_v2.py tpu pack.json shards/0of1.jsonl [--shard 0/1] [--only ID ...] [--skip-file F] [--timeout 900]
                                [--cpu-smoke] [--no-jaxbench-timing] [--speed-dtype bfloat16]

Per item (first failure is the verdict): too_large_for_chip (memory_check: the sizes.json estimate over 24e9, else v1's
3 x input bytes over 28e9), static check and
fingerprint at every size it checks, then per size: reference (cached per task), compile, the three variants; then the timings at
realistic. Items are judged grouped by task (v1's order); each item's start goes to OUT.progress before it runs.
A core halt ends the process with exit 75 right after the row: in the reference stage the row is halt_victim (an earlier item
halted the core; never counted, re-run); in the kernel's own stages it is the kernel's runtime row with halt_suspect, re-run alone.
The process leaves through os._exit, so it cannot hang at exit.
--cpu-smoke: Pallas interpret mode on CPU, realistic and awkward replaced by small and small_awkward (plumbing only).
"""
import argparse, json, os, pathlib, signal, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402
import inputs_v2 as iv  # noqa: E402


def judge_order(items: list) -> list:
    """v1's order: grouped by task (stable), so each reference is computed once and one task's outputs are held at a time."""
    return sorted(items, key=lambda it: it["task"])


def select(items: list, shard: str) -> list:
    i, n = map(int, shard.split("/"))
    return [x for k, x in enumerate(items) if k % n == i]


def memory_check(sizes: dict, size: str, input_bytes: int) -> dict:
    """SPEC_CHANGES item 6 (decided Dec 9): the sampler's estimate in sizes.json, meta.probe[size].estimate_bytes (3 x input +
    output + max(XLA:CPU temporaries, largest intermediate)), against 24e9. Without it, v1's rule: 3 x input bytes > 28e9.
    The row records which rule decided."""
    est = (((sizes.get("meta") or {}).get("probe") or {}).get(size) or {}).get("estimate_bytes")
    if est is not None:
        return {"rule": "spec_change_6", "estimate_bytes": est, "cap_bytes": J.MEM_CAP_BYTES, "input_bytes": input_bytes,
                "too_large": est > J.MEM_CAP_BYTES}
    import tpu_check as tc
    return {"rule": "v1_3x_input", "input_bytes": input_bytes, "cap_bytes": tc.HBM_BUDGET_BYTES,
            "too_large": 3 * input_bytes > tc.HBM_BUDGET_BYTES}


class TaskState:
    """One task in this process: module, sizes, fresh seeds (drawn once per task per process), references cached per size."""

    def __init__(self, name: str, spec: dict, a, C):
        self.name, self.spec, self.C = name, spec, C
        self.seeds = iv.fresh_seeds(J.SIZES)
        self.refs, self.task, self.error = {}, None, None
        try:
            self.task = C.Task(name, spec["code"], spec["sizes"])
            if a.cpu_smoke:  # plumbing only: chip sizes replaced by the CPU sizes
                s = self.task.sizes
                self.task.sizes = {**s, "realistic": s["small"], "awkward": s["small_awkward"]}
        except Exception as e:  # noqa: BLE001  the task's failure, kept and re-raised for every item
            self.error = e

    def ref(self, size: str) -> dict:
        if size not in self.refs:
            try:
                self.refs[size] = self.C.reference(self.task, size, self.seeds[size], check_determinism=not self.refs)
            except Exception as e:  # noqa: BLE001
                self.refs[size] = e
        if isinstance(self.refs[size], Exception):
            raise self.refs[size]
        return self.refs[size]


def evaluate(item: dict, ts: TaskState, a, prov: dict, C) -> dict:
    jax, tc = C.jax, C.tc
    sizes = item.get("sizes_to_check") or ["realistic", "awkward"]
    dev = jax.devices()[0]
    r = {"schema": J.SCHEMA, "part": "tpu", "id": item["id"], "task": item["task"], **prov, "jax": jax.__version__,
         "platform": dev.platform, "device_kind": getattr(dev, "device_kind", "?"), "code_sha256": J.sha256(item["code"]),
         "do_not_train": J.DO_NOT_TRAIN in item["code"], "sizes_checked": sizes, "seeds": {s: ts.seeds[s] for s in sizes},
         **({"cpu_smoke": True} if a.cpu_smoke else {})}
    stage, size, checks, cbs, inputs, jb, fps, names = "ref", None, [], {}, {}, {}, {}, []
    st = {"name": "ref"}
    with tempfile.TemporaryDirectory() as d:
        try:
            if ts.error:
                raise ts.error
            task = ts.task
            r["dims"] = {s: task.dims(s) for s in sizes}
            for size in sizes:
                mem = memory_check(ts.spec["sizes"], size, task.input_bytes(size))
                r.setdefault("memory", {})[size] = mem
                if not a.cpu_smoke and mem["too_large"]:
                    return {**r, "verdict": "too_large_for_chip", "size": size, "decided_at": "setup",
                            "feedback": J.TEMPLATES["too_large_for_chip"]}
            stage = "static"
            cand = tc.load(item["code"], "cand", d)
            for size in sizes:
                sc = C.static_check(cand, task.abstract(size))
                fps[f"tpu/{size}"] = sc["jaxpr_fp"]
                names = sorted(set(names) | set(sc["kernel_names"]))
                r.setdefault("alias_coverage", {})[size] = sc["alias_coverage"]
                v, why = C.static_verdict(sc)
                if v != "ok":
                    verdict, fb = J.static_reject(v, why, size, task.dims(size))
                    return {**r, "verdict": verdict, "decided_at": "static", "size": size, "decided_by_kernel": True, "jaxpr_fp": fps,
                            "feedback": fb, "reason": why if isinstance(why, str) else json.dumps(why)}
            for size in sizes:
                stage = "ref"
                ref = ts.ref(size)
                inputs[size] = {v: {**x["record"], "legal": x["legal"]} for v, x in ref["variants"].items()}
                stage, st["name"] = "compile", "compile"
                compiled = C.compile_candidate(cand, task, size)
                st["name"] = "run"
                cs, jbs = C.check_size(task, cand, compiled, size, ref, st)
                checks += cs
                jb[size] = jbs
                cbs[size] = all(c["ok"] for c in cs if c["legal"])
                del compiled
                if not cbs[size]:
                    return {**r, "verdict": "wrong", "decided_at": "tpu", "size": size, "decided_by_kernel": True, "checks": checks,
                            "correct_by_size": cbs, "inputs": inputs, "jaxbench": {"by_size": jb}, "jaxpr_fp": fps,
                            "feedback": J.wrong_feedback(size, task.dims(size), [c for c in checks if c["size"] == size])}
            stage = "timing"
            tm = C.timings(task, cand, "realistic", task.dtype if a.speed_dtype == "task" else a.speed_dtype,
                           seed=ts.seeds["realistic"]["own"], jaxbench_timing=not a.no_jaxbench_timing,
                           names=None if a.cpu_smoke else names)

            sp = tm.get("speedup_vs_xla")
            row = {**r, "verdict": "correct", "decided_at": "tpu", "decided_by_kernel": True, "checks": checks, "correct_by_size": cbs,
                   "inputs": inputs, "jaxbench": {"by_size": jb, "speedup": sp, "timing_method": tm.get("timing_method"),
                                                  "kernel_median_ms": tm.get("kernel_median_ms"),
                                                  "baseline_median_ms": tm.get("baseline_median_ms")},
                   "jaxpr_fp": fps, **tm}
            v1 = tm.get("speed_vs_xla_v1")
            row["pass"] = bool(v1 is not None and v1 >= J.SPEED_BAR and tm.get("speed_inputs_ok"))  # the gen-1 comparison column
            shown = sp if sp is not None else v1
            row["feedback"] = (J.TEMPLATES["correct_speed"].format(speed=f"{shown:.2f}") if shown is not None
                               else J.TEMPLATES["correct_no_speed"])
            return row
        except Exception as e:  # compile, VMEM, Mosaic, HBM, runtime failures and the alarm are results, not crashes
            name = "Timeout" if isinstance(e, tc.Timeout) else type(e).__name__
            msg = str(e) or name
            where = stage if stage != "compile" or st["name"] == "compile" else "run"
            cls = J.classify_error(where, name, msg)
            halted = any(h in msg for h in J.HALT)
            row = {**r, "decided_at": where, "size": size, "error": name, "msg": msg[-3000:], "checks": checks, "correct_by_size": cbs,
                   "inputs": inputs, "jaxpr_fp": fps}
            if halted and where == "ref":  # the reference never runs a kernel: an earlier item halted the core
                return {**row, "verdict": "halt_victim", "halt": True, "feedback": J.LABELS["halt_victim"]}
            fb = J.error_feedback(cls, msg, size, ts.task.dims(size) if (ts.task and size) else None, timeout_s=a.timeout)
            return {**row, "verdict": cls, "feedback": fb, "decided_by_kernel": cls != "harness_oom",
                    **({"halt": True, "halt_suspect": True} if halted else {}), **({"harness_oom": True} if cls == "harness_oom" else {})}


def fresh_timing(item: dict, ts: TaskState, a, prov: dict, C) -> dict:
    """oracle_v3's fresh_process_timing, measured: this process judges nothing else, so v1's timing here is the kernel's time in a
    fresh process; collect_v2.py compares it with the shard's in-process time (pass if in-process >= 0.5 x fresh)."""
    r = {"schema": J.SCHEMA, "part": "fresh_timing", "id": item["id"], "task": item["task"], **prov}
    with tempfile.TemporaryDirectory() as d:
        try:
            cand = C.tc.load(item["code"], "cand", d)
            task = ts.task
            tm = C.timings(task, cand, "realistic", task.dtype if a.speed_dtype == "task" else a.speed_dtype,
                           seed=ts.seeds["realistic"]["own"], jaxbench_timing=False)
            return {**r, "fresh_t_kernel_s": tm["t_kernel_s"], "fresh_t_xla_s": tm["t_xla_s"], "speed_inputs_ok": tm["speed_inputs_ok"]}
        except Exception as e:  # noqa: BLE001
            return {**r, "error": type(e).__name__, "msg": str(e)[-500:]}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--timeout", type=int, default=J.TIMEOUT_S)
    ap.add_argument("--only", nargs="*", default=None, help="judge only these ids (a suspect alone)")
    ap.add_argument("--skip-file", help="ids to leave out (suspects set aside by crashloop_v2.py), one per line")
    ap.add_argument("--cpu-smoke", action="store_true"); ap.add_argument("--no-jaxbench-timing", action="store_true")
    ap.add_argument("--fresh-timing", action="store_true", help="with --only: v1's timing only, in this fresh process")
    ap.add_argument("--speed-dtype", default="task", help="'task' (SPEC_CHANGES item 7: each task in its own dtype) or a dtype")
    return ap.parse_args(argv)


def done_ids(out: pathlib.Path) -> set:
    """Ids with a row in OUT that counts: halt_victim rows are re-run."""
    if not out.exists():
        return set()
    return {r["id"] for r in (json.loads(l) for l in out.read_text().splitlines() if l.startswith("{"))
            if not r.get("meta") and r.get("verdict") != "halt_victim"}


def main(argv=None) -> None:
    a = parse_args(argv)
    import core_v2 as C
    C.init(cpu=a.cpu_smoke)
    jax, tc = C.jax, C.tc
    signal.signal(signal.SIGALRM, tc._alarm)
    pack = json.loads(pathlib.Path(a.pack).read_text())
    items = select(pack["items"], a.shard)
    if a.only is not None:
        items = [x for x in pack["items"] if x["id"] in set(a.only)]
    skip = set(pathlib.Path(a.skip_file).read_text().split()) if a.skip_file and pathlib.Path(a.skip_file).exists() else set()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress = pathlib.Path(str(out) + ".progress")
    done = done_ids(out)
    prov = {"judge_sha": J.judge_sha(HERE), "judge_commit": os.environ.get("JUDGE_COMMIT", "unknown"), "round": pack.get("round"), "pid": os.getpid()}
    dev0 = jax.devices()[0]
    meta = {"meta": True, "part": "tpu", **prov, "jax": jax.__version__, "platform": dev0.platform,
            "device_kind": getattr(dev0, "device_kind", "?"), "shard": a.shard, "items": len(items), "pid": os.getpid(),
            "timeout_s": a.timeout, "speed_dtype": a.speed_dtype, **({"cpu_smoke": True} if a.cpu_smoke else {})}
    print(json.dumps(meta), flush=True)
    f, pf = out.open("a"), progress.open("a")
    f.write(json.dumps(meta) + "\n"); f.flush()
    ts, code = None, 0
    for item in judge_order(items):
        if item["id"] in done or item["id"] in skip:
            continue
        pf.write(json.dumps({"started": item["id"], "pid": os.getpid(), "t": time.time()}) + "\n"); pf.flush(); os.fsync(pf.fileno())
        if ts is None or ts.name != item["task"]:
            ts = TaskState(item["task"], pack["tasks"][item["task"]], a, C)
        signal.alarm(a.timeout)
        run = fresh_timing if a.fresh_timing else evaluate
        if a.cpu_smoke:
            with C.interpret_mode():
                row = run(item, ts, a, prov, C)
        else:
            row = run(item, ts, a, prov, C)
        signal.alarm(0)
        f.write(C.dumps(J.contract(row)) + "\n"); f.flush(); os.fsync(f.fileno())
        print(row["id"], row.get("verdict", row.get("fresh_t_kernel_s")), row.get("size") or "", (row.get("feedback") or "")[:120], flush=True)
        jax.clear_caches()
        if row.get("halt"):
            print(f"core halt at {row['id']} ({row['verdict']}): leaving so the rest run in a fresh process", flush=True)
            code = J.HALT_EXIT
            break
    f.close(); pf.close()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)  # never wait on libtpu teardown: a process that judged everything must not hang at exit
