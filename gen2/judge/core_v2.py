"""The JAX side of judge v2, shared by the CPU child (child_v2.py) and the TPU runner (tpu_v2.py). See judge_v2.py for the design.

Everything that runs a candidate is here: loading a task and its sizes, the static check and jaxpr fingerprint, TPU lowering on a
CPU host, the deviceless v6e compile, the reference (answer key, XLA default, variant legality) and the candidate's checks at one
size, and the two timings. Imported only after the platform is chosen (init).
"""
import contextlib, hashlib, json, pathlib, re, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import inputs_v2 as iv  # noqa: E402
import judge_v2 as J  # noqa: E402  (pure at import)
import vmem  # noqa: E402

SIZES = ("small", "small_awkward", "realistic", "awkward")
CPU_SIZES, TPU_SIZES = SIZES[:2], SIZES[2:]
KEEP = 1500  # characters kept from each end of an error message (Karthik's child.py)
MEM_BUDGET = 3 * 2 ** 30  # CPU: compiled-memory pre-flight per program (Karthik's child.py); above it the size is too_large

jax = jnp = np = tc = None


def init(cpu: bool) -> None:
    global jax, jnp, np, tc
    if tc is not None:
        return
    if cpu:
        import os
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax as _jax, jax.numpy as _jnp, numpy as _np
    import tpu_check as _tc  # verbatim copy of oracle/tpu_check.py
    jax, jnp, np, tc = _jax, _jnp, _np, _tc


def bound(msg: str) -> str:
    return msg if len(msg) <= 2 * KEEP else msg[:KEEP] + " ... " + msg[-KEEP:]


def host(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


# ---- task and sizes ----

def read_sizes(obj: dict, default_dtype: str | None = None) -> dict:
    """{"dtype", "sizes": {name: dims}} from a sizes.json: either {"dtype", "small": {...}, ...} or {"dtype", "sizes": {...}}."""
    s = obj.get("sizes", obj)
    sizes = {k: dict(s[k]) for k in SIZES if k in s}
    missing = [k for k in SIZES if k not in sizes]
    if missing:
        raise ValueError(f"sizes.json lacks {missing}")
    return {"dtype": obj.get("dtype") or default_dtype, "sizes": sizes}


class Task:
    """A gen-2 task module (DIMS, DTYPE, create_inputs(dims, dtype), workload) with its sizes.json."""

    def __init__(self, name: str, code: str, sizes: dict):
        self.name, self.code, self.raw_sizes = name, code, sizes
        self.dir = tempfile.TemporaryDirectory()
        self.mod = tc.load(code, "task_" + hashlib.sha256(code.encode()).hexdigest()[:12], self.dir.name)
        s = read_sizes(sizes, getattr(self.mod, "DTYPE", None))
        self.sizes, self.dtype = s["sizes"], s["dtype"] or "float32"

    def dims(self, size: str) -> dict:
        return self.sizes[size]

    def create(self, size: str, dtype: str | None = None):
        return self.mod.create_inputs(dict(self.dims(size)), dtype or self.dtype)

    def abstract(self, size: str, dtype: str | None = None):
        xs = jax.eval_shape(lambda: self.create(size, dtype))
        return tuple(xs) if isinstance(xs, (tuple, list)) else (xs,)

    def build(self, size: str, variant: str, seed: int, level: int, dtype: str | None = None):
        xs, rec = iv.build(lambda d, t: self.mod.create_inputs(d, t), dict(self.dims(size)), dtype or self.dtype, variant, seed, level)
        return (tuple(xs) if isinstance(xs, (tuple, list)) else (xs,)), rec

    def input_bytes(self, size: str) -> int:
        return int(sum(np.prod(x.shape) * np.dtype(x.dtype).itemsize for x in jax.tree_util.tree_leaves(self.abstract(size))))


# ---- static: trace, kernel check, aliases, VMEM, fingerprint ----

_INTERP = re.compile(r"^(\s*)interpret=.*$", re.M)
_ADDR = re.compile(r" at 0x[0-9a-f]+")


def fingerprint(closed_jaxpr) -> str:
    """sha256 of the printed jaxpr with the interpret flag and object addresses blanked: equal iff the kernel traced the same."""
    t = _ADDR.sub("", _INTERP.sub(r"\1interpret=<>", str(closed_jaxpr)))
    return hashlib.sha256(t.encode()).hexdigest()[:16]


def aliases(jaxpr, out: list) -> list:
    """Every pallas_call with input_output_aliases and every jit with donated inputs, at any depth. Copied from Karthik's
    gen2/oracle/oracle_child.py (karthik/gen2-cpu-judge @ 3054954)."""
    for e in jaxpr.eqns:
        if e.primitive.name == "pallas_call" and e.params.get("input_output_aliases"):
            out.append(f"pallas_call input_output_aliases={[list(a) for a in e.params['input_output_aliases']]}")
        if any(e.params.get("donated_invars") or ()):
            out.append(f"{e.primitive.name} donated_invars={list(e.params['donated_invars'])}")
        for p in e.params.values():
            for s in (p if isinstance(p, (list, tuple)) else [p]):
                j = getattr(s, "jaxpr", s)
                if hasattr(j, "eqns"):
                    aliases(j, out)
    return out


def trace(cand, abstract):
    return jax.make_jaxpr(cand.workload)(*abstract)


def static_check(cand, abstract) -> dict:
    """v1's kernel check on the jaxpr at these shapes, plus aliases, the VMEM estimate and the fingerprint."""
    cj = trace(cand, abstract)
    kc = J.kernel_check(cj.jaxpr)
    return {**kc, "aliases": aliases(cj.jaxpr, []), "vmem": vmem.estimate(cj.jaxpr, np), "jaxpr_fp": fingerprint(cj)}


# ---- TPU lowering on a CPU host (curation/lower_filter.py's method) ----

def register_v6e() -> None:
    from jax._src.pallas.mosaic import tpu_info
    info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion("v6e"), 1)
    tpu_info.registry[jax.devices()[0].device_kind] = lambda: info
    tpu_info.registry["cpu"] = lambda: info


def lower_for_tpu(cand, abstract) -> dict:
    low = jax.jit(cand.workload).trace(*abstract).lower(lowering_platforms=("tpu",))
    return {"tpu_custom_calls": low.as_text().count("tpu_custom_call")}


# ---- deviceless v6e compile (SPEC_CHANGES 2026-12-09 item 3): needs jax[tpu]==0.10.2 and libtpu, runs on GCP only ----

def tpu_compile(cand, abstract, topology: str = "v6e:1x1") -> dict:
    """Compile for a v6e on a host with no chip: jax.experimental.topologies.get_topology_desc. Raises what the compiler raises
    (Mosaic, VMEM); a missing libtpu raises RuntimeError("JAX TPU support not installed ..."), which the caller turns into abstain.
    Returns the fingerprint of the jaxpr traced here, for the backend-consistency check. Not run on a real libtpu yet."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    topo = topologies.get_topology_desc(topology_name=topology, platform="tpu")
    mesh = topologies.make_mesh(topo, (1,), ("x",))
    sh = NamedSharding(mesh, P())
    args = [jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=sh) for a in abstract]
    cj = trace(cand, args)
    compiled = jax.jit(cand.workload).lower(*args).compile()
    out = {"jaxpr_fp": fingerprint(cj), "tpu_custom_calls": compiled.as_text().count("tpu_custom_call")}
    try:
        m = compiled.memory_analysis()
        out["memory"] = {k: int(getattr(m, k)) for k in ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes")}
    except Exception:  # noqa: BLE001  memory analysis is informational
        pass
    return out


def tpu_compile_unavailable(e: BaseException) -> bool:
    m = str(e)
    return isinstance(e, (ImportError, NotImplementedError)) or "TPU support not installed" in m or "libtpu" in m.lower() and "not" in m.lower()


# ---- interpret mode ----

def interpret_params():
    """Karthik's settings, chosen so a CPU run behaves like the chip where it matters: unwritten memory is NaN (a dropped
    remainder or a partial write shows), out-of-bounds reads raise."""
    from jax.experimental.pallas import tpu as pltpu
    return pltpu.InterpretParams(uninitialized_memory="nan", out_of_bounds_reads="raise")


def interpret_mode():
    from jax.experimental.pallas import tpu as pltpu
    return pltpu.force_tpu_interpret_mode(interpret_params())


def interpreter_artifact(e: BaseException) -> bool:
    """TPU interpret mode's own failure, seen on correct kernels: input_output_aliases with a partial edge block (cdiv grid) makes
    the interpreter emit HLO that fails verification ("Cannot lower jaxpr with verifier errors", audit Dec 9). The size is then
    re-run in the older HLO interpret mode."""
    return "Cannot lower jaxpr with verifier errors" in str(e)


@contextlib.contextmanager
def hlo_interpret_mode():
    """v1's interpret(): every pallas_call module attribute lookup gets interpret=True (the HLO interpreter). Unwritten output
    memory is NaN there too (checked on the dropped-remainder fixture)."""
    from jax.experimental import pallas as pl
    orig = pl.pallas_call
    pl.pallas_call = lambda *a, **k: orig(*a, **{**k, "interpret": True})
    try:
        yield
    finally:
        pl.pallas_call = orig


def unsupported(e: BaseException) -> bool:
    """The interpreter does not implement something: abstain, never the kernel's fault (Karthik's rule)."""
    m = str(e).lower()
    return isinstance(e, NotImplementedError) or "not implemented" in m or "unsupported" in m


def peak_estimate(task, cand, size: str) -> dict:
    """Compile-time XLA memory of the key (float32, highest), CPU XLA default and the interpreted candidate at this size, without
    allocating (Karthik's child.peak_estimates, adapted to sizes). A program that fails to compile here counts 0."""
    abstract = task.abstract(size)
    f32 = lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x
    out = {}
    for name, f, args in (("key", task.mod.workload, [f32(x) for x in abstract]), ("xla", task.mod.workload, abstract),
                          ("cand", cand.workload, abstract)):
        try:
            if name == "cand":
                with interpret_mode():
                    m = jax.jit(f).lower(*args).compile().memory_analysis()
                out[name] = m.temp_size_in_bytes + 3 * (m.argument_size_in_bytes + m.output_size_in_bytes)
            else:
                with jax.default_matmul_precision("highest" if name == "key" else "default"):
                    m = jax.jit(f).lower(*args).compile().memory_analysis()
                out[name] = m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes
        except Exception:  # noqa: BLE001
            out[name] = 0
    return out


# ---- reference side ----

def answer_key(task, xs, state: dict):
    """v1's Task._key, copied: float32 inputs at matmul precision highest; then the native dtypes at highest; then None (the
    caller uses XLA default). A level that fails once is not retried."""
    f32 = lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x
    f = jax.jit(task.mod.workload)
    while state["precision"] != "native_default":
        ys = jax.tree_util.tree_map(f32, xs) if state["precision"] == "f32_highest" else xs
        try:
            with jax.default_matmul_precision("highest"):
                return host(jax.block_until_ready(f(*ys)))
        except Exception as e:  # noqa: BLE001
            state["failed"].append(f"{state['precision']}: {type(e).__name__}")
            state["precision"] = "native_highest" if state["precision"] == "f32_highest" else "native_default"
    return None


def _same(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(bool(jnp.array_equal(x, y, equal_nan=True)) for x, y in zip(la, lb))


def _fp_inputs(xs) -> str:
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(xs):
        h.update(np.asarray(x).tobytes())
    return h.hexdigest()[:16]


def reference(task, size: str, seeds: dict, check_determinism: bool = False) -> dict:
    """The reference side at one size, for the three variants: answer key, XLA default output, XLA default's own error, and
    whether the variant is legal (finite key) at some level. Inputs are rebuilt from (seed, level) when a candidate runs, as v1
    rebuilt them per seed, so nothing input-sized is held. Also upstream's reference (XLA default on bf16 own inputs)."""
    f_ref = jax.jit(task.mod.workload)
    out = {"size": size, "dims": task.dims(size), "dtype": task.dtype, "variants": {}}
    fps = []
    for v in iv.VARIANTS:
        seed, tried = seeds[v], []
        level, chosen = 0, None
        while iv.plan(v, seed, level) is not None:
            xs, rec = task.build(size, v, seed, level)
            if check_determinism and v == "own" and not _same(xs, task.build(size, v, seed, level)[0]):
                raise RuntimeError("create_inputs is not deterministic for a fixed seed (an unseeded RNG?)")
            state = {"precision": "f32_highest", "failed": []}
            want = answer_key(task, xs, state)
            xla = host(jax.block_until_ready(f_ref(*xs)))
            want = xla if want is None else want
            finite = iv.all_finite(want)
            if v == "own" or finite:
                chosen = {"legal": True, "level": level, "record": rec, "want": want, "xla": xla,
                          "err_xla_default": tc.rel_err(want, xla), "ref_precision": state["precision"],
                          "ref_precision_failed": state["failed"], "ref_finite": finite, "max_abs_ref": _max_abs(want)}
                fps.append(_fp_inputs(xs))
                break
            tried.append({"level": level, "why": "the float32 reference is not finite"})
            level += 1
        out["variants"][v] = chosen or {"legal": False, "record": {"variant": v, "seed": seed}, "tried": tried}
        if chosen and tried:
            chosen["record"]["milder_after"] = tried
    out["inputs_distinct"] = len(set(fps)) == len(fps)
    # upstream JAXBench's reference: jit(workload) at default precision on the own-distribution inputs in bfloat16
    own = out["variants"]["own"]
    if task.dtype == "bfloat16":
        out["jaxbench_xla"] = own["xla"]
    else:
        xs, _ = task.build(size, "own", seeds["own"], 0, dtype="bfloat16")
        out["jaxbench_xla"] = host(jax.block_until_ready(f_ref(*xs)))
    return out


def _max_abs(tree) -> float:
    return max((float(np.nanmax(np.abs(np.asarray(x, np.float32)))) for x in jax.tree_util.tree_leaves(tree)
                if np.asarray(x).size), default=0.0)


def nonfinite_where_ref_finite(want, got) -> bool:
    w, g = jax.tree_util.tree_leaves(want), jax.tree_util.tree_leaves(got)
    if len(w) != len(g):
        return False
    for a, b in zip(w, g):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        if a.shape == b.shape and bool((np.isfinite(a) & ~np.isfinite(b)).any()):
            return True
    return False


# ---- candidate side at one size ----

def compile_candidate(cand, task, size: str, dtype: str | None = None):
    return jax.jit(cand.workload).lower(*task.abstract(size, dtype)).compile()


def check_size(task, cand, compiled, size: str, ref: dict, stage: dict) -> tuple:
    """(checks, jaxbench) for one compiled candidate at one size, over the three variants. stage['name'] tracks run/compare for
    the caller's error class. Raises what the candidate raises."""
    checks, own_got = [], None
    for v in iv.VARIANTS:
        r = ref["variants"][v]
        seed = r["record"]["seed"]
        if not r["legal"]:
            checks.append({"size": size, "variant": v, "seed": seed, "legal": False, "ok": None})
            continue
        xs, _ = task.build(size, v, seed, r["level"])
        stage["name"] = "run"
        got = host(jax.block_until_ready(compiled(*xs)))
        del xs
        stage["name"] = "compare"
        ek = tc.rel_err(r["want"], got)
        close = tc.close(r["want"], got)
        eq = (not close) and J.xla_eq(ek, r["err_xla_default"])
        checks.append({"size": size, "variant": v, "seed": seed, "level": r["level"], "legal": True, "ok": bool(close or eq),
                       "close": bool(close), "xla_eq": bool(eq), "err_kernel": ek, "err_xla_default": r["err_xla_default"],
                       "nonfinite_where_ref_finite": nonfinite_where_ref_finite(r["want"], got), "max_abs_ref": r["max_abs_ref"],
                       "ref_precision": r["ref_precision"]})
        if v == "own" and task.dtype == "bfloat16":
            own_got = got
        del got
    # upstream's correctness column: one draw (own seed) in bfloat16, against XLA default on the same inputs. A float32 task needs
    # a second, bf16 program: upstream always calls create_inputs(dtype=bfloat16)
    import jaxbench_compat as jb
    if task.dtype == "bfloat16":
        g16 = own_got
    else:
        stage["name"] = "run_bf16"
        xs, _ = task.build(size, "own", ref["variants"]["own"]["record"]["seed"], 0, dtype="bfloat16")
        g16 = host(jax.block_until_ready(jax.jit(cand.workload)(*xs)))
        del xs
    stage["name"] = "compare"
    jbc = jb.check_correctness(ref["jaxbench_xla"], g16)
    return checks, {"correct": bool(jbc["correct"]), "max_diff": jbc.get("max_diff"), "reason": jbc.get("reason")}


# ---- timing (TPU) ----

def timings(task, cand, size: str = "realistic", dtype: str = "bfloat16", seed: int = 0, jaxbench_timing: bool = True) -> dict:
    """Both timing columns on the own-distribution inputs at `size` in `dtype`.
    primary (SPEC_CHANGES item 2): upstream JAXBench's benchmark_fn, 5 warm-ups and 50 iterations, device time from the profiler
      (wall-clock fallback), speedup_vs_xla = baseline median / kernel median;
    second: v1's tc.timed_stats, median of 20 after 3 warm-ups, speed_vs_xla_v1 = t_xla / t_kernel.
    Also whether the kernel is correct on these inputs (speed_inputs_ok), against the float32 key."""
    import jaxbench_compat as jb
    xs, rec = task.build(size, "own", seed, 0, dtype=dtype)
    f_ref, f_k = jax.jit(task.mod.workload), jax.jit(cand.workload)
    state = {"precision": "f32_highest", "failed": []}
    want = answer_key(task, xs, state)
    xla = host(jax.block_until_ready(f_ref(*xs)))
    want = xla if want is None else want
    got = host(jax.block_until_ready(f_k(*xs)))
    ek, ex = tc.rel_err(want, got), tc.rel_err(want, xla)
    ok = bool(tc.close(want, got) or J.xla_eq(ek, ex))
    del want, xla, got
    t_k, t_x = tc.timed_stats(f_k, xs), tc.timed_stats(f_ref, xs)
    out = {"speed_size": size, "speed_dtype": dtype, "speed_seed": seed, "speed_inputs_ok": ok,
           "t_kernel_s": t_k[0], "t_kernel_p10_s": t_k[1], "t_kernel_p90_s": t_k[2],
           "t_xla_s": t_x[0], "t_xla_p10_s": t_x[1], "t_xla_p90_s": t_x[2],
           "speed_vs_xla_v1": t_x[0] / t_k[0] if t_k[0] else None}
    if jaxbench_timing:
        jax.clear_caches()
        b = jb.benchmark_fn(task.mod.workload, xs, label="baseline")
        b.pop("output", None)
        jax.clear_caches()
        k = jb.benchmark_fn(cand.workload, xs, label="kernel")
        k.pop("output", None)
        out.update(speedup_vs_xla=(b["median_ms"] / k["median_ms"]) if k["median_ms"] > 0 else None,
                   timing_method=k["timing_method"], baseline_timing_method=b["timing_method"],
                   kernel_median_ms=k["median_ms"], baseline_median_ms=b["median_ms"],
                   kernel_wall_median_ms=k["wall_clock_median_ms"], baseline_wall_median_ms=b["wall_clock_median_ms"])
    return out


def dumps(x) -> str:
    return json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
