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


STAGE_MARK = "@@stage "


def mark(item_id: str, stage: str, size: str, dims: dict) -> None:
    """A line on stdout (the crashloop's log) before and after the candidate's compile, flushed, so a process that aborts inside
    the compiler (a Mosaic `Check failed`) shows where it died: crashloop_v2.abort_verdict reads it."""
    print(STAGE_MARK + json.dumps({"id": item_id, "stage": stage, "size": size, "dims": dims}), flush=True)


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
    """One task in this process: module, sizes, seeds, references per size.
    Seeds, in order of precedence: the prebuilt references' (refs_manifest.json, drawn when build_refs.py ran), the round cache's
    (--ref-cache: drawn by the first process of the round to meet this task), else fresh for this process. Each round draws anew.
    A reference comes from, in order: this process's memory; the round cache (--ref-cache: precise answer, XLA default output and
    XLA timings, written by an earlier process of the round, e.g. before a core halt); else computed here, using the prebuilt
    precise answer (--refs) when its files check out and its inputs match. ref_info records where each part came from."""

    def __init__(self, name: str, spec: dict, a, C, refs=None):
        self.name, self.spec, self.C, self.a = name, spec, C, a
        self.refs, self.task, self.error, self.info = {}, None, None, {}
        self.tkey = C.RefCache.task_key(spec["code"], spec["sizes"])
        self.prebuilt = refs  # (root, manifest) or None
        self.cache = C.RefCache(a.ref_cache, a.ref_cache_max_gb * 1e9) if a.ref_cache else None
        pre = (refs[1]["tasks"].get(self.tkey) if refs else None)
        if pre:
            self.seeds, self.seed_source = pre["seeds"], "refs_manifest"
        elif self.cache:
            self.seeds, self.seed_source = self.cache.seeds(self.tkey, J.SIZES), "round_cache"
        else:
            self.seeds, self.seed_source = iv.fresh_seeds(J.SIZES), "process"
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
                self.refs[size] = self._ref(size)
            except Exception as e:  # noqa: BLE001
                self.refs[size] = e
        if isinstance(self.refs[size], Exception):
            raise self.refs[size]
        return self.refs[size]

    def _ref(self, size: str) -> dict:
        seeds = self.seeds[size]
        precise = None
        if self.prebuilt:
            import build_refs
            precise = build_refs.load_precise(self.prebuilt[0], self.prebuilt[1], self.tkey, size, seeds)
        if self.cache:
            got, info = self.cache.load_ref(self.tkey, size, seeds)
            if got is not None:
                self.info[size] = {"round_cache": info}
                if self.a.validate_refs and precise:  # the cached answer is the chip's: put the prebuilt one beside it again
                    self.C.attach_alt(got, precise)
                return got
        ref = self.C.reference(self.task, size, seeds, check_determinism=not self.refs, precise=precise,
                               validate=self.a.validate_refs)
        info = None
        if self.cache:
            try:
                info = self.cache.save_ref(self.tkey, size, seeds, ref)
            except Exception as e:  # noqa: BLE001  a cache that cannot be written costs time, never a verdict
                info = {"hit": False, "why": f"not written: {type(e).__name__}: {str(e)[:200]}"}
        self.info[size] = {"round_cache": info}
        return ref

    def xla_times(self, size: str, dtype: str, seed: int):
        return self.cache.load_times(self.tkey, size, dtype, seed) if self.cache else None

    def save_xla_times(self, size: str, dtype: str, seed: int, times: dict) -> None:
        if self.cache and times:
            try:
                self.cache.save_times(self.tkey, size, dtype, seed, times)
            except Exception:  # noqa: BLE001
                pass


def evaluate(item: dict, ts: TaskState, a, prov: dict, C) -> dict:
    jax, tc = C.jax, C.tc
    sizes = item.get("sizes_to_check") or ["realistic", "awkward"]
    dev = jax.devices()[0]
    r = {"schema": J.SCHEMA, "part": "tpu", "id": item["id"], "task": item["task"], **prov, "jax": jax.__version__,
         "platform": dev.platform, "device_kind": getattr(dev, "device_kind", "?"), "code_sha256": J.sha256(item["code"]),
         "do_not_train": J.DO_NOT_TRAIN in item["code"], "sizes_checked": sizes, "seeds": {s: ts.seeds[s] for s in sizes},
         "seed_source": ts.seed_source,
         "seed_source": ts.seed_source,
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
                inputs[size] = {v: {**x["record"], "legal": x["legal"], "ref_source": x.get("ref_source", "chip"),
                                    **({"ref_source_why": x["ref_source_why"]} if x.get("ref_source_why") else {})}
                                for v, x in ref["variants"].items()}
                r.setdefault("ref_source", {})[size] = {v: x.get("ref_source", "chip") for v, x in ref["variants"].items()}
                r.setdefault("error_floor", {})[size] = ref.get("error_floor")
                if ts.info.get(size):
                    r.setdefault("ref_cache", {})[size] = ts.info[size]
                if not any(x["legal"] for x in ref["variants"].values()):  # nothing to compare the kernel with at this size
                    why = "the task's answer is not finite on any input variant"
                    return {**r, "verdict": "task_unjudgeable", "decided_at": "ref", "size": size, "decided_by_kernel": False,
                            "checks": checks, "correct_by_size": {**cbs, size: None}, "inputs": inputs, "jaxbench": {"by_size": jb},
                            "jaxpr_fp": fps, "error": why, "msg": why,
                            "feedback": J.error_feedback("task_unjudgeable", why, size, task.dims(size), label="harness_oom")}
                stage, st["name"] = "compile", "compile"
                mark(item["id"], "compile", size, task.dims(size))
                compiled = C.compile_candidate(cand, task, size)
                mark(item["id"], "run", size, task.dims(size))
                st["name"] = "run"
                cs, jbs = C.check_size(task, cand, compiled, size, ref, st)
                checks += cs
                jb[size] = jbs
                cbs[size] = C.size_ok(cs)
                del compiled
                if not cbs[size]:
                    return {**r, "verdict": "wrong", "decided_at": "tpu", "size": size, "decided_by_kernel": True, "checks": checks,
                            "correct_by_size": cbs, "inputs": inputs, "jaxbench": {"by_size": jb}, "jaxpr_fp": fps,
                            "feedback": J.wrong_feedback(size, task.dims(size), [c for c in checks if c["size"] == size])}
            stage = "timing"
            sdt = task.dtype if a.speed_dtype == "task" else a.speed_dtype
            sseed = ts.seeds["realistic"]["own"]
            own = ts.ref("realistic")["variants"]["own"] if "realistic" in sizes else None
            key = (own["want"], own["xla"]) if own and own.get("legal") and sdt == task.dtype else None  # reuse, don't recompute
            tm = C.timings(task, cand, "realistic", sdt, seed=sseed, jaxbench_timing=not a.no_jaxbench_timing,
                           names=None if a.cpu_smoke else names, key=key, xla_times=ts.xla_times("realistic", sdt, sseed))
            ts.save_xla_times("realistic", sdt, sseed, tm.pop("xla_times", None))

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
            sdt, sseed = task.dtype if a.speed_dtype == "task" else a.speed_dtype, ts.seeds["realistic"]["own"]
            own = ts.ref("realistic")["variants"]["own"]
            key = (own["want"], own["xla"]) if own.get("legal") and sdt == task.dtype else None
            tm = C.timings(task, cand, "realistic", sdt, seed=sseed, jaxbench_timing=False, key=key,
                           xla_times=ts.xla_times("realistic", sdt, sseed))
            tm.pop("xla_times", None)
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
    ap.add_argument("--ids-file", help="judge only the ids listed (one per line): a task group from crashloop_v2.py")
    ap.add_argument("--ref-cache", help="the round's reference cache directory (core_v2.RefCache); off when not given")
    ap.add_argument("--ref-cache-max-gb", type=float, default=float(os.environ.get("JV2_REF_CACHE_MAX_GB", 40)),
                    help="cap on the round cache; least recently used entries are evicted (env JV2_REF_CACHE_MAX_GB)")
    ap.add_argument("--refs", help="prebuilt precise references (build_refs.py output); hashes checked before use")
    ap.add_argument("--refs-manifest-sha256", help="refuse --refs unless refs_manifest.json has this sha256 (from MANIFEST.json)")
    ap.add_argument("--validate-refs", action="store_true", help="compute the precise answer here too and report both (audit-1b)")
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
    refs = None
    if a.refs:
        import build_refs
        mp = pathlib.Path(a.refs) / "refs_manifest.json"
        if a.refs_manifest_sha256 and (not mp.exists() or J.sha256(mp.read_bytes()) != a.refs_manifest_sha256):
            sys.exit(f"refusing --refs: {mp} is missing or its sha256 is not the pack MANIFEST's")
        refs = (pathlib.Path(a.refs), build_refs.read_manifest(a.refs))
    items = select(pack["items"], a.shard)
    if a.only is not None:
        items = [x for x in pack["items"] if x["id"] in set(a.only)]
    if a.ids_file:
        want = set(pathlib.Path(a.ids_file).read_text().split())
        items = [x for x in pack["items"] if x["id"] in want]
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
            ts = TaskState(item["task"], pack["tasks"][item["task"]], a, C, refs)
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
