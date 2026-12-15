"""One candidate's CPU half, inside the sandbox (sandbox_v2.py). Reads a JSON payload on stdin; writes one '@@'-prefixed JSON row
per stage to the real stdout as soon as the stage ends, so a later timeout or crash keeps the earlier stages (Karthik's child.py
protocol). The candidate's own prints go to stderr. Stages and their order: judge_v2.py's docstring. The decision is made by the
parent (judge_v2.cpu_decide) from these rows; with early_exit the child stops at the first stage that rejects.

Payload: {"task", "task_code", "sizes", "code", "seeds": {size: {variant: seed}}, "tpu_compile": bool, "topology", "early_exit",
          "stop_after": a stage name or null}
"""
import json, os, pathlib, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]


def main() -> None:
    p = json.loads(sys.stdin.read())
    import noexec
    exec_filter = noexec.install()  # before JAX and before any candidate code: raises (no rows, the run aborts) if it cannot
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    early = p.get("early_exit", True)

    def emit(stage: str, t0: float, **kw) -> None:
        import core_v2 as C
        out.write("@@" + C.dumps({"stage": stage, "s": round(time.time() - t0, 3), **kw}) + "\n")
        out.flush()
        if stage == p.get("stop_after"):  # replays that measure the compile stages only (replay_labelled.py)
            out.write("@@" + C.dumps({"stage": "done", "s": 0, "stopped_after": stage}) + "\n")
            out.flush()
            os._exit(0)

    t0 = time.time()
    import core_v2 as C
    C.init(cpu=True)
    import judge_v2 as J
    jax, np, tc = C.jax, C.np, C.tc
    SIZES = C.SIZES

    # setup: the task, its sizes and abstract inputs at all four sizes (a failure here is the task's, never the kernel's)
    try:
        task = C.Task(p["task"], p["task_code"], p["sizes"])
        abstract = {s: task.abstract(s) for s in SIZES}
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        emit("setup", t0, verdict="abstain", reason=f"task: {type(e).__name__}: {C.bound(str(e))}", jax=jax.__version__)
        return
    emit("setup", t0, verdict="ok", jax=jax.__version__, exec_filter=exec_filter, dtype=task.dtype, dims={s: task.dims(s) for s in SIZES},
         input_bytes={s: task.input_bytes(s) for s in SIZES})

    # static: load and trace at every size; v1's kernel check, aliases, VMEM estimate, fingerprint
    t0, per, d = time.time(), {}, tempfile.mkdtemp()
    size = None
    try:
        cand = tc.load(p["code"], "cand", d)
        for size in SIZES:
            per[size] = C.static_check(cand, abstract[size])
            v, why = C.static_verdict(per[size])
            if v != "ok":
                emit("static", t0, verdict=v, size=size, reason=why, per_size={s: _brief(r) for s, r in per.items()})
                return
    except BaseException as e:  # noqa: BLE001  SystemExit at module top level is the candidate's failure too
        if isinstance(e, KeyboardInterrupt):
            raise
        emit("static", t0, verdict="compile", size=size, error=type(e).__name__, msg=C.bound(str(e)))
        return
    emit("static", t0, verdict="ok", per_size={s: _brief(r) for s, r in per.items()})
    fps = {f"static/{s}": per[s]["jaxpr_fp"] for s in SIZES}

    # lower: Pallas -> Mosaic for v6e on this CPU host
    t0 = time.time()
    try:
        C.register_v6e()
    except Exception as e:  # noqa: BLE001
        emit("lower", t0, verdict="abstain", reason=f"setup: {type(e).__name__}: {C.bound(str(e))}")
    else:
        low, failed = {}, None
        for s in SIZES:
            try:
                low[s] = C.lower_for_tpu(cand, abstract[s])
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, KeyboardInterrupt):
                    raise
                failed = failed or (s, e)
                low[s] = {"failed": type(e).__name__}
                if early:
                    break
        if failed:
            s, e = failed
            emit("lower", t0, verdict="fail", size=s, cls=J.classify_error("compile", type(e).__name__, str(e)),
                 error=type(e).__name__, msg=C.bound(str(e)), per_size=low)
            if early:
                return
        else:
            emit("lower", t0, verdict="ok", per_size=low)

    # vmem: Karthik's estimate on each size's jaxpr
    t0 = time.time()
    est = {s: per[s]["vmem"] for s in SIZES}
    over = [s for s in SIZES if est[s]["verdict"] == "over"]
    if over:
        emit("vmem", t0, verdict="over", size=over[0], total_bytes=est[over[0]]["total_bytes"], limit_bytes=est[over[0]]["limit_bytes"],
             per_size=est)
        if early:
            return
    else:
        emit("vmem", t0, verdict="under" if all(e["verdict"] == "under" for e in est.values()) else "abstain",
             reason="no pallas_call at some size" if any(e["verdict"] == "abstain" for e in est.values()) else "", per_size=est)

    # tpu_compile: deviceless v6e compile (flag; GCP only). A timeout (tpu_compile_timeout, default 600 s over all sizes) is not
    # a rejection: the stage abstains and the kernel goes to the chip (Karthik's G1: timeouts are the chip's slow conv compiles).
    # At each size the task's reference programs are compiled first, as on the chip: one the chip needs (C.REF_DECISIVE) that
    # fails is the task's problem, harness_oom as the chip would record it, and decides before any candidate failure
    t0 = time.time()
    if not p.get("tpu_compile"):
        emit("tpu_compile", t0, verdict="off")
    else:
        import signal

        class _Slow(BaseException):  # BaseException: C.tpu_compile_refs records Exceptions, and must not swallow the alarm
            pass

        def _alarm(*_):
            raise _Slow()
        comp, refs, failed, ref_failed, unavailable, slow = {}, {}, None, None, None, None
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(p.get("tpu_compile_timeout") or 600))
        try:
            for s in SIZES:
                try:
                    refs[s] = C.tpu_compile_refs(task, s, p.get("topology") or "v6e:1x1")
                    bad = [k for k in C.REF_DECISIVE if "failed" in refs[s].get(k, {})]
                    if bad and not ref_failed:
                        ref_failed = (s, bad[0], refs[s][bad[0]])
                    if ref_failed and early:
                        break
                    comp[s] = C.tpu_compile(cand, abstract[s], p.get("topology") or "v6e:1x1")
                    fps[f"tpu_compile/{s}"] = comp[s]["jaxpr_fp"]
                except _Slow:
                    slow = s
                    break
                except BaseException as e:  # noqa: BLE001
                    if isinstance(e, KeyboardInterrupt):
                        raise
                    if C.tpu_compile_unavailable(e):
                        unavailable = f"{type(e).__name__}: {C.bound(str(e))[:300]}"
                        break
                    failed = failed or (s, e)
                    if early:
                        break
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        if unavailable:
            emit("tpu_compile", t0, verdict="abstain", reason=f"no libtpu here: {unavailable}")
        elif ref_failed:
            s, prog, r = ref_failed
            emit("tpu_compile", t0, verdict="fail", size=s, cls=J.classify_error("ref", r["failed"], r["msg"]), program=f"reference/{prog}",
                 error=f"reference {prog}: {r['failed']}", msg=r["msg"], per_size=comp, references=refs)
            if early:
                return
        elif failed:
            s, e = failed
            emit("tpu_compile", t0, verdict="fail", size=s, cls=J.classify_error("compile", type(e).__name__, str(e)),
                 error=type(e).__name__, msg=C.bound(str(e)), per_size=comp, references=refs)
            if early:
                return
        elif slow:
            emit("tpu_compile", t0, verdict="abstain", reason=f"timeout at {slow} after {p.get('tpu_compile_timeout') or 600} s: "
                 "send to the chip", per_size=comp, references=refs)
        else:
            emit("tpu_compile", t0, verdict="ok", per_size=comp, references=refs)

    # interpret: small and small_awkward, three variants each, in TPU interpret mode
    t0 = time.time()
    checks, inputs, jb, cbs, notes, first_wrong, error, fallback = [], {}, {}, {}, [], None, None, []
    for s in C.CPU_SIZES:
        stage = {"name": "ref"}
        try:
            pe = C.peak_estimate(task, cand, s)
            if max(pe.values()) > C.MEM_BUDGET:
                cbs[s] = None
                notes.append(f"{s}: too_large {pe}")
                continue
            ref = C.reference(task, s, p["seeds"][s], check_determinism=(s == "small"))
        except BaseException as e:  # noqa: BLE001  the reference failing is the task's problem
            if isinstance(e, KeyboardInterrupt):
                raise
            cbs[s] = None
            notes.append(f"{s}: reference failed: {type(e).__name__}: {C.bound(str(e))[:300]}")
            continue
        inputs[s] = {v: {**r["record"], "legal": r["legal"], **({"level": r["level"]} if r["legal"] else {})}
                     for v, r in ref["variants"].items()}
        inputs[s]["_inputs_distinct"] = ref["inputs_distinct"]
        inputs[s]["_error_floor"] = ref.get("error_floor")
        try:
            try:
                with C.interpret_mode():
                    stage["name"] = "trace"
                    fps[f"interpret/{s}"] = C.fingerprint(C.trace(cand, abstract[s]))
                    stage["name"] = "compile"
                    compiled = C.compile_candidate(cand, task, s)
                    cs, jbs = C.check_size(task, cand, compiled, s, ref, stage)
            except Exception as e:  # noqa: BLE001
                if not C.interpreter_artifact(e):
                    raise
                fallback.append(f"{s}: TPU interpret mode failed verification; re-run in HLO interpret mode")
                jax.clear_caches()  # the cached trace holds interpret=False; the HLO interpreter needs a fresh one
                with C.hlo_interpret_mode():
                    fps[f"interpret/{s}"] = C.fingerprint(C.trace(cand, abstract[s]))
                    compiled = C.compile_candidate(cand, task, s)
                    cs, jbs = C.check_size(task, cand, compiled, s, ref, stage)
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            if C.unsupported(e) or C.interpreter_artifact(e):
                cbs[s] = None
                notes.append(f"{s}: interpreter: {type(e).__name__}: {C.bound(str(e))[:300]}")
                continue
            error = error or (s, e)
            cbs[s] = False
            if early:
                break
            continue
        checks += cs
        jb[s] = jbs
        cbs[s] = all(c["ok"] for c in cs if c["legal"])
        if not cbs[s] and first_wrong is None:
            first_wrong = s
            if early:
                break
    kw = {"checks": checks, "inputs": inputs, "jaxbench": jb, "correct_by_size": cbs, "notes": notes, "fallback": fallback}
    if error:
        s, e = error
        emit("interpret", t0, verdict="error", size=s, error=type(e).__name__, msg=C.bound(str(e)), **kw)
        if early:
            return
    elif first_wrong:
        s = first_wrong
        emit("interpret", t0, verdict="wrong", size=s, feedback=J.wrong_feedback(s, task.dims(s), [c for c in checks if c["size"] == s]),
             **kw)
        if early:
            return
    elif notes:
        emit("interpret", t0, verdict="abstain", reason="; ".join(notes), **kw)
    else:
        emit("interpret", t0, verdict="correct", **kw)

    # consistency: one fingerprint per size across every stage that traced it
    t0 = time.time()
    for s in SIZES:
        got = {k: v for k, v in fps.items() if k.endswith("/" + s)}
        if len(set(got.values())) > 1:
            a, b = [k.split("/")[0] for k in sorted(got)][:2]
            emit("consistency", t0, verdict="differs", size=s, pair=[a, b], fps=got, fps_all=fps)
            break
    else:
        emit("consistency", t0, verdict="ok", fps_all=fps)
    emit("done", t0)


def _brief(r: dict) -> dict:
    return {k: r[k] for k in ("is_kernel", "reason", "pallas_calls", "outside_disallowed", "outside_metadata_ok", "aliases", "donation",
                              "alias_coverage", "kernel_names", "vmem", "jaxpr_fp") if k in r}


if __name__ == "__main__":
    main()
