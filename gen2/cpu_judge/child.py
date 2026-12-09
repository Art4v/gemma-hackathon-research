"""One (item, dtype mode) inside the sandbox: stage 1 static check, 2 TPU lowering on the CPU host, 4 VMEM estimate, 3 numerics in
TPU interpret mode. Reads a JSON payload on stdin; writes one '@@'-prefixed JSON line per stage to the real stdout as soon as the
stage ends, so a later timeout keeps the earlier stages. The candidate's own prints go to stderr. Never edits kernel text: it only
traces, lowers, and runs the module under pltpu.force_tpu_interpret_mode.

Payload: {"task", "ref", "code", "mode": "chip"|"bf16", "err_xla_chip": float|None, "cpu_input_cap": bytes}
  chip: create_inputs() as the team's oracle called it (k-tasks float32), so verdicts compare like for like.
  bf16: upstream's rule, create_inputs(dtype=jnp.bfloat16) when 'dtype' is in create_inputs.__code__.co_varnames.
"""
import json, os, pathlib, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "oracle_copy")]

DEFAULT_SCOPED_VMEM = 32 * 2 ** 20  # v6e scoped VMEM when a kernel sets no vmem_limit_bytes [team figure, v3_block_bytes.py]
V6E_VMEM = 128 * 2 ** 20  # tpu_info.py, TPU_V6E vmem_capacity_bytes
KEEP = 1500  # characters kept from each end of an error


def _bound(msg: str) -> str:
    return msg if len(msg) <= 2 * KEEP else msg[:KEEP] + " ... " + msg[-KEEP:]


def _vmem_limit(cp, depth: int = 0):
    """The kernel's own vmem_limit_bytes from compiler_params (dict or dataclass, maybe nested), else None. From v3_block_bytes.py."""
    if cp is None or depth > 3:
        return None
    v = cp.get("vmem_limit_bytes") if isinstance(cp, dict) else getattr(cp, "vmem_limit_bytes", None)
    if isinstance(v, int):
        return v
    for s in (cp.values() if isinstance(cp, dict) else []):
        v = _vmem_limit(s, depth + 1)
        if v is not None:
            return v
    return None


def vmem_walk(jaxpr, np, out: list, tiles: set | None = None) -> list:
    """Per pallas_call: (2 x VMEM block bytes, VMEM scratch bytes, own limit). Copied from dataset/scripts/v3_block_bytes.py (repo
    commit 1c10e7a); blocks in ANY/SMEM skipped, squeezed dims count 1, in-kernel temporaries not counted (a lower bound).
    tiles, when given, collects (array dim, block dim) for every blocked dimension with an int block above 1 that is smaller than
    the array dim or does not divide it (second_config/ derives its non-dividing sizes from these)."""
    for e in jaxpr.eqns:
        if e.primitive.name == "pallas_call":
            gm, total = e.params["grid_mapping"], 0
            for bm in gm.block_mappings:
                if tiles is not None:
                    for d, b in zip(getattr(bm.array_aval, "shape", ()), getattr(bm, "block_shape", ()) or ()):
                        b = getattr(b, "block_size", b)
                        if isinstance(d, int) and isinstance(b, int) and 1 < b and (b < d or d % b):
                            tiles.add((d, b))
                ms = str(getattr(getattr(bm, "block_aval", None), "memory_space", "default")).lower()
                if ms not in ("default", "vmem", "none"):
                    continue
                shape = [getattr(d, "block_size", d) if not isinstance(d, int) else d for d in getattr(bm, "block_shape", ())]
                n = 1
                for d in shape:
                    n *= d if isinstance(d, int) else 1
                total += n * np.dtype(bm.array_aval.dtype).itemsize
            ns, scratch = getattr(gm, "num_scratch_operands", 0) or 0, 0
            for v in (e.params["jaxpr"].invars[-ns:] if ns else []):
                if "vmem" in str(getattr(v.aval, "memory_space", "")).lower():
                    try:
                        scratch += int(np.prod(v.aval.shape)) * np.dtype(v.aval.dtype).itemsize
                    except Exception:  # noqa: BLE001  a semaphore or odd aval has no byte size: not VMEM data
                        pass
            out.append((2 * total, scratch, _vmem_limit(e.params.get("compiler_params"))))
        for p in e.params.values():
            for s in (p if isinstance(p, (list, tuple)) else [p]):
                j = getattr(s, "jaxpr", s)
                if hasattr(j, "eqns"):
                    vmem_walk(j, np, out, tiles)
    return out


REL_FLOOR = 1e-3  # per-element relative error divides by |ref| + REL_FLOOR x max|ref|, so outputs near zero do not dominate


def rel_elem(jax, np, want, got):
    """Max over output elements of |got - ref| / (|ref| + REL_FLOOR x max|ref|), against the float32 key; None if the output
    structure differs, inf if got is non-finite where ref is finite. Reported only (second_config/ flags on it); no verdict reads it."""
    w, g = jax.tree_util.tree_leaves(want), jax.tree_util.tree_leaves(got)
    if len(w) != len(g) or any(np.shape(a) != np.shape(b) for a, b in zip(w, g)):
        return None
    worst = 0.0
    for a, b in zip(w, g):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        fin = np.isfinite(a)
        if not fin.any():
            continue
        r = np.abs(b - a) / (np.abs(a) + REL_FLOOR * max(float(np.abs(a[fin]).max()), 1e-30))
        r = np.where(fin, np.where(np.isnan(r), np.inf, r), 0.0)
        worst = max(worst, float(r.max()))
    return worst


MEM_BUDGET = 3 * 2 ** 30  # per-process compiled-memory budget; sandbox.py kills at a 4 GiB footprint


def _xla_bytes(jax, f, args, static) -> int:
    m = jax.jit(f, static_argnums=static).lower(*args).compile().memory_analysis()
    return m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes


def peak_estimates(jax, jnp, pltpu, task, cand) -> dict:
    """Compile-time XLA memory (temp + args + outputs) of the three programs stage 3 runs, without allocating: the key (float32 inputs,
    precision highest), CPU XLA default, and the candidate in interpret mode. A program that fails to compile here gets 0 and is left to
    fail on the real run. ponytail: the interpreter's own NumPy copies of kernel buffers are outside XLA's count; approximated as
    2 x (args + outputs) on the candidate; measure if the footprint cap still fires."""
    f32 = lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x
    out = {}
    for name, f, args in (("key", task.ref.workload, [f32(x) for x in task.abstract]), ("xla", task.ref.workload, task.abstract),
                          ("cand", cand.workload, task.abstract)):
        try:
            if name == "cand":
                with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
                    m = jax.jit(f, static_argnums=task.static).lower(*args).compile().memory_analysis()
                out[name] = m.temp_size_in_bytes + 3 * (m.argument_size_in_bytes + m.output_size_in_bytes)
            else:
                with jax.default_matmul_precision("highest" if name == "key" else "default"):
                    out[name] = _xla_bytes(jax, f, args, task.static)
        except Exception:  # noqa: BLE001  compile failures are measured by the real run, not here
            out[name] = 0
    return out


def main() -> None:
    p = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    seen = {"screen": {"verdict": "ok"}}  # the rows as cascade.py will read them back (json round trip)

    def emit(stage: str, t0: float, **kw) -> None:
        line = json.dumps({"stage": stage, "s": round(time.time() - t0, 3), **kw}, default=str)
        out.write("@@" + line + "\n")
        out.flush()
        seen[stage] = json.loads(line)

    def decided() -> bool:
        """With early_exit (cascade.py sets it), True once cascade.decide() on the rows so far settles at a stage already emitted.
        decide() reads stages in pipeline order and returns at the first that decides, so the rows a later stage would add cannot
        change its result; run.py and selfcheck.py leave it unset and keep every stage for the fidelity rows."""
        if not p.get("early_exit"):
            return False
        sys.path.append(str(HERE))
        import cascade
        return cascade.decide(seen)["stage"] in seen

    t0 = time.time()
    import tpu_oracle as o
    o.init(cpu_smoke=True)
    jax, jnp, np, tc = o.jax, o.jnp, o.np, o.tc
    from jax.experimental.pallas import tpu as pltpu
    if p["mode"] == "bf16":
        def make_bf16(ref, seed):  # upstream's rule, on the reference module only
            f = ref.create_inputs
            with o.seeded(seed):
                return f(dtype=jnp.bfloat16) if "dtype" in f.__code__.co_varnames else f()
        o.make_inputs = make_bf16
    if p.get("config"):  # rescaled run: the reference's CONFIG shrunk before create_inputs; kernel text untouched
        inner = o.make_inputs

        def make_scaled(ref, seed):
            ref.CONFIG.update(p["config"])
            return inner(ref, seed)
        o.make_inputs = make_scaled
    d = tempfile.mkdtemp()
    task = o.Task(p["task"], p["ref"])
    try:
        task.load()
    except Exception as e:  # noqa: BLE001  the reference failing is the harness's problem: every stage abstains
        emit("setup", t0, verdict="abstain", reason=f"reference: {type(e).__name__}: {_bound(str(e))}")
        return
    emit("setup", t0, verdict="ok", input_dtype=task.info["input_dtype"], input_bytes=task.info["full_input_bytes"], jax=jax.__version__)

    # stage 1: the oracle's own kernel check at full abstract shapes
    t0, jaxpr = time.time(), None
    try:
        cand = tc.load(p["code"], "cand", d)
        jaxpr = jax.make_jaxpr(cand.workload, static_argnums=task.static)(*task.abstract).jaxpr
        kc = o.kernel_check(jaxpr)
        emit("static", t0, verdict="static_ok" if kc["is_kernel"] else "not_a_kernel", reason=kc["reason"], pallas_calls=kc["pallas_calls"])
    except BaseException as e:  # noqa: BLE001  SystemExit at module top level is the candidate's failure too
        if isinstance(e, KeyboardInterrupt):
            raise
        emit("static", t0, verdict="compile", error=type(e).__name__, msg=_bound(str(e)))
        return  # nothing traces, so nothing lowers or runs: later stages are decided by this one
    if decided():  # not_a_kernel
        return

    # stage 2: Pallas -> Mosaic lowering for TPU v6e on the CPU host, plus Mosaic dialect verification (mosaic-serde pass)
    t0 = time.time()
    try:
        from jax._src.pallas.mosaic import tpu_info
        info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_V6E, 1)
        tpu_info.registry[jax.devices()[0].device_kind] = lambda: info
    except Exception as e:  # noqa: BLE001
        emit("lower", t0, verdict="abstain", reason=f"setup: {type(e).__name__}: {_bound(str(e))}")
    else:
        try:
            low = jax.jit(cand.workload, static_argnums=task.static).trace(*task.abstract).lower(lowering_platforms=("tpu",))
            txt = low.as_text()
            emit("lower", t0, verdict="lowered", tpu_custom_calls=txt.count("tpu_custom_call"))
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            emit("lower", t0, verdict="fail", cls=o.classify_error("compile", type(e).__name__, str(e)), error=type(e).__name__,
                 msg=_bound(str(e)))
    if decided():  # lowering failed, or its setup abstained
        return

    # stage 4: VMEM block-bytes estimate from the stage-1 jaxpr
    t0 = time.time()
    try:
        tiles = set()
        calls = vmem_walk(jaxpr, np, [], tiles)
        worst = max(calls, key=lambda c: c[0] + c[1]) if calls else None
        if worst is None:
            emit("vmem", t0, verdict="abstain", reason="no pallas_call")
        else:
            total, limit = worst[0] + worst[1], worst[2] or DEFAULT_SCOPED_VMEM
            emit("vmem", t0, verdict="over" if total > limit else "under", total_bytes=total, limit_bytes=limit, own_limit=worst[2],
                 over_physical=total > V6E_VMEM, calls=len(calls), tiles=sorted(tiles))
    except Exception as e:  # noqa: BLE001
        emit("vmem", t0, verdict="abstain", reason=f"{type(e).__name__}: {_bound(str(e))}")
    if decided():  # over the VMEM limit, or the estimate abstained
        return

    # stage 3: numerics on seed 0 in TPU interpret mode (NaN-filled uninitialized memory, out-of-bounds reads raise)
    t0 = time.time()
    if task.info["full_input_bytes"] > p.get("cpu_input_cap", 1e9):
        emit("interpret", t0, verdict="too_large", input_bytes=task.info["full_input_bytes"])
        return
    est = peak_estimates(jax, jnp, pltpu, task, cand)
    if max(est.values()) > MEM_BUDGET:
        emit("interpret", t0, verdict="too_large", input_bytes=task.info["full_input_bytes"], est_bytes=est)
        return
    inputs = task.inputs(0)
    tk = time.time()
    state = {"precision": "f32_highest", "failed": []}
    want = task._key(inputs, state)  # the team's key: float32 inputs at matmul precision highest
    tx = time.time()
    xla = o._host(jax.block_until_ready(task.jit(task.ref.workload)(*inputs)))  # CPU XLA default, upstream's reference
    want = xla if want is None else want
    ref_s, split = time.time() - t0, {"inputs_s": round(tk - t0, 2), "key_s": round(tx - tk, 2), "xla_s": round(time.time() - tx, 2)}
    t1 = time.time()
    params = pltpu.InterpretParams(uninitialized_memory="nan", out_of_bounds_reads="raise", detect_races=bool(p.get("races")))
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got = o._host(jax.block_until_ready(jax.jit(cand.workload, static_argnums=task.static)(*inputs)))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        unsupported = isinstance(e, NotImplementedError) or "not implemented" in str(e).lower() or "unsupported" in str(e).lower()
        emit("interpret", t0, verdict="abstain" if unsupported else "error", error=type(e).__name__, msg=_bound(str(e)),
             ref_s=round(ref_s, 3), kernel_s=round(time.time() - t1, 3), **split)
        return
    kernel_s = time.time() - t1
    ek, ex = tc.rel_err(want, got), tc.rel_err(want, xla)
    close_key = tc.close(want, got)
    w, g = jax.tree_util.tree_leaves(xla), jax.tree_util.tree_leaves(got)
    f32 = lambda x: np.asarray(x, np.float32)
    up = len(w) == len(g) and all(np.shape(a) == np.shape(b) and bool(np.allclose(f32(a), f32(b), atol=1e-2, rtol=1e-2)) for a, b in zip(w, g))
    nonfinite = any(not np.isfinite(f32(x)).all() for x in g if np.issubdtype(np.asarray(x).dtype, np.inexact) or "float" in str(np.asarray(x).dtype))
    eq_chip = p.get("err_xla_chip") is not None and o.xla_eq(ek, p["err_xla_chip"])
    team = close_key or eq_chip or (p.get("err_xla_chip") is None and o.xla_eq(ek, ex))
    emit("interpret", t0, verdict="correct" if team else "wrong", upstream_ok=up, close_key=close_key, xla_eq_chip=eq_chip,
         err_kernel=ek, err_xla_cpu=ex, err_xla_chip=p.get("err_xla_chip"), nonfinite=nonfinite, ref_precision=state["precision"],
         rel_elem=rel_elem(jax, np, want, got), rel_elem_xla=rel_elem(jax, np, want, xla),
         ref_s=round(ref_s, 3), kernel_s=round(kernel_s, 3), **split)


if __name__ == "__main__":
    main()
