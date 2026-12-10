"""The JAX side of judge v2, shared by the CPU child (child_v2.py) and the TPU runner (tpu_v2.py). See judge_v2.py for the design.

Everything that runs a candidate is here: loading a task and its sizes, the static check and jaxpr fingerprint, TPU lowering on a
CPU host, the deviceless v6e compile, the reference (answer key, XLA default, variant legality) and the candidate's checks at one
size, and the two timings. Imported only after the platform is chosen (init).
"""
import collections, contextlib, hashlib, json, pathlib, re, sys, tempfile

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


def _pallas_eqns(jaxpr, out: list) -> list:
    for e in jaxpr.eqns:
        if e.primitive.name == "pallas_call":
            out.append(e)
            continue
        for p in e.params.values():
            for s in (p if isinstance(p, (list, tuple)) else [p]):
                j = getattr(s, "jaxpr", s)
                if hasattr(j, "eqns"):
                    _pallas_eqns(j, out)
    return out


def kernel_names(jaxpr) -> list:
    """The Python names of the kernel bodies (for pallas_share's op matching on the chip's trace)."""
    out = []
    for e in _pallas_eqns(jaxpr, []):
        info = getattr(e.params.get("jaxpr"), "debug_info", None)
        src = getattr(info, "func_src_info", None) or ""
        if src:
            out.append(src.split(" at ")[0])
        if e.params.get("name"):
            out.append(str(e.params["name"]))
    return sorted(set(out))


MAX_GRID_POINTS = 4_000_000


def _block_sizes(block_shape):
    out = []
    for b in block_shape:
        if isinstance(b, int):
            out.append(b)
        elif b is None or type(b).__name__ == "Squeezed":
            out.append(1)
        elif type(b).__name__ == "Blocked":
            out.append(int(b.block_size))
        else:  # Element, BoundedSlice: offsets in elements, not blocks
            return None
    return out


def alias_coverage(jaxpr) -> list:
    """For every pallas_call output that is aliased to an input (input_output_aliases): enumerate the grid, evaluate the output's
    index_map, and check the blocks written cover the whole output, remainder blocks included (Karthik's side, issue #5 comment
    7568567610). An aliased output keeps the input's contents wherever the kernel does not write, so a block the grid never
    visits is silently stale. Writes skipped inside the kernel (pl.when) are not visible here; numerics catch those.
    Each entry: {output, input, status: pass | fail | abstain, blocks, missing, why}."""
    from jax._src import core as jcore
    out = []
    for e in _pallas_eqns(jaxpr, []):
        al = e.params.get("input_output_aliases") or ()
        if not al:
            continue
        gm = e.params["grid_mapping"]
        grid = tuple(gm.grid)
        for i_in, o in al:
            entry = {"output": int(o), "input": int(i_in)}
            if gm.num_index_operands or getattr(gm, "num_dynamic_grid_bounds", 0) or not all(isinstance(g, int) for g in grid):
                out.append({**entry, "status": "abstain", "why": "scalar prefetch or a dynamic grid: data-dependent index_map"})
                continue
            n = int(np.prod(grid)) if grid else 1
            if n > MAX_GRID_POINTS:
                out.append({**entry, "status": "abstain", "why": f"{n} grid points"})
                continue
            bm = list(gm.block_mappings)[gm.num_inputs + o]
            bs, shape = _block_sizes(bm.block_shape), tuple(bm.array_aval.shape)
            if bs is None or len(bs) != len(shape):
                out.append({**entry, "status": "abstain", "why": f"block shape {bm.block_shape} is not blocked"})
                continue
            ij = bm.index_map_jaxpr
            idx = [jnp.asarray(x.reshape(-1), jnp.int32) for x in np.indices(grid)] if grid else []
            f = lambda *g: jcore.eval_jaxpr(ij.jaxpr, ij.consts, *g)
            res = jax.vmap(f)(*idx) if idx else f()
            cols = [np.broadcast_to(np.asarray(r), (n,)) for r in res]
            got = {tuple(int(c[k]) for c in cols) for k in range(n)} if cols else {()}
            need = [-(-d // b) for d, b in zip(shape, bs)]
            covered = {t for t in got if all(0 <= t[d] < need[d] for d in range(len(need)))}
            total = int(np.prod(need)) if need else 1
            missing = total - len(covered)
            out.append({**entry, "status": "pass" if missing == 0 else "fail", "blocks": total, "missing": missing,
                        "block_shape": bs, "array_shape": list(shape)})
    return out


def trace(cand, abstract):
    return jax.make_jaxpr(cand.workload)(*abstract)


def static_check(cand, abstract) -> dict:
    """v1's kernel check on the jaxpr at these shapes, plus aliases, the VMEM estimate and the fingerprint."""
    cj = trace(cand, abstract)
    kc = J.kernel_check(cj.jaxpr)
    al = aliases(cj.jaxpr, [])
    try:
        cov = alias_coverage(cj.jaxpr)
    except Exception as e:  # noqa: BLE001  the judge's own failure abstains; it is never the kernel's compile error
        cov = [{"status": "abstain", "why": f"coverage check failed: {type(e).__name__}: {str(e)[:300]}"}]
    return {**kc, "aliases": al, "donation": [a for a in al if "donated_invars" in a], "alias_coverage": cov,
            "kernel_names": kernel_names(cj.jaxpr), "vmem": vmem.estimate(cj.jaxpr, np), "jaxpr_fp": fingerprint(cj)}


def static_verdict(sc: dict) -> tuple:
    """(verdict, detail) of one size's static check: ok, not_a_kernel (the kernel check), donation (jit buffer donation, rejected
    outright: Dec 9), or alias_coverage (an aliased output the grid does not fully write)."""
    if not sc["is_kernel"]:
        return "not_a_kernel", sc["reason"]
    if sc["donation"]:
        return "donation", "; ".join(sc["donation"])
    bad = [c for c in sc["alias_coverage"] if c["status"] == "fail"]
    if bad:
        return "alias_coverage", bad[0]
    return "ok", ""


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

TOPOLOGY = dict(platform="tpu", topology_name="v6e:1x1", chip_config_name="default", chips_per_host_bounds=(1, 1, 1),
                num_slices=1, wrap=(False, False, False))  # Karthik's G1 recipe (gen2/deviceless/compile.py @ 64c2b96)
_V6E = {}


def tpu_compile(cand, abstract, topology: str = "v6e:1x1") -> dict:
    """Compile for a v6e-1 on a host with no chip (libtpu's real Mosaic and XLA:TPU compilers), Karthik's G1 recipe, copied from
    karthik/gen2-cpu-judge @ 64c2b96 gen2/deviceless/compile.py: the compile-only device from get_topology_desc(**TOPOLOGY),
    every input rewrapped with SingleDeviceSharding(v6e), lowered and compiled under jax.default_device(v6e) (otherwise Pallas
    sees the CPU and raises "Unsupported TPU device kind"). Needs jax[tpu]==0.10.2 and libtpu 0.0.42.1, on GCP only; with
    ALLOW_MULTIPLE_LIBTPU_LOAD=1 for parallel children (sandbox_v2 sets it) and about 15 GB of host RAM per worker.
    Measured there: 25/26 chip Mosaic/VMEM false accepts caught at 300 s (26/26 at 1200 s), 0/114 false rejects.
    Raises what the compiler raises; a missing libtpu raises, and the caller abstains. Returns the jaxpr fingerprint traced under
    the v6e device (the backend-consistency check) and the compiled memory."""
    from jax.experimental import topologies
    from jax._src.pallas.mosaic import tpu_info
    kw = {**TOPOLOGY, "topology_name": topology}
    if "dev" not in _V6E:
        _V6E["dev"] = topologies.get_topology_desc(**kw).devices[0]
    dev = _V6E["dev"]
    sh = jax.sharding.SingleDeviceSharding(dev)
    args = [jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=sh) if isinstance(a, jax.ShapeDtypeStruct) else a for a in abstract]
    with jax.default_device(dev):
        kind = tpu_info.get_device_kind()
        cj = trace(cand, args)
        compiled = jax.jit(cand.workload).trace(*args).lower().compile()
    out = {"jaxpr_fp": fingerprint(cj), "device_kind": str(kind), "tpu_custom_calls": compiled.as_text().count("tpu_custom_call")}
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


def reference(task, size: str, seeds: dict, check_determinism: bool = False, precise: dict | None = None,
              validate: bool = False) -> dict:
    """The reference side at one size, for the three variants: answer key, XLA default output, XLA default's own error, and
    whether the variant is legal (finite key) at some level. Inputs are rebuilt from (seed, level) when a candidate runs, as v1
    rebuilt them per seed, so nothing input-sized is held. Also upstream's reference (XLA default on bf16 own inputs).
    precise: {variant: prebuilt precise answer} from build_refs.py (CPU). A prebuilt answer is used only when the inputs rebuilt
    here hash to the inputs it was built from (inputs_sha); otherwise, or when missing, the answer is computed here. Each
    variant records ref_source: cpu_prebuilt | chip, and why. validate: also compute the answer here and keep the prebuilt one
    as want_alt (the verdict then uses this machine's answer; check_size reports both)."""
    f_ref = jax.jit(task.mod.workload)
    out = {"size": size, "dims": task.dims(size), "dtype": task.dtype, "variants": {}}
    fps = []
    for v in iv.VARIANTS:
        seed, tried = seeds[v], []
        p = (precise or {}).get(v)
        if p is not None and not p.get("legal"):
            out["variants"][v] = {"legal": False, "record": p.get("record") or {"variant": v, "seed": seed}, "tried": p.get("tried", []),
                                  "ref_source": "cpu_prebuilt"}
            continue
        level, chosen = (p["level"] if p else 0), None
        while iv.plan(v, seed, level) is not None:
            xs, rec = task.build(size, v, seed, level)
            if check_determinism and v == "own" and not _same(xs, task.build(size, v, seed, level)[0]):
                raise RuntimeError("create_inputs is not deterministic for a fixed seed (an unseeded RNG?)")
            sha = _fp_inputs(xs)
            source, why, alt = "chip", "no prebuilt answer" if p is None else "", None
            state = {"precision": "f32_highest", "failed": []}
            if p is not None and p.get("inputs_sha") == sha and p.get("want") is not None:
                source, want = "cpu_prebuilt", p["want"]
                state["precision"] = p.get("ref_precision", "f32_highest")
                if validate:
                    alt, want = want, answer_key(task, xs, state)
                    source = "chip (validate: prebuilt kept as want_alt)"
            else:
                if p is not None:
                    why = p.get("load_error") or f"inputs differ from the prebuilt ones ({sha} here, {p.get('inputs_sha')} built)"
                want = answer_key(task, xs, state)
            xla = host(jax.block_until_ready(f_ref(*xs)))
            want = xla if want is None else want
            finite = iv.all_finite(want)
            if v == "own" or finite or p is not None:
                chosen = {"legal": True, "level": level, "record": rec, "want": want, "xla": xla,
                          "err_xla_default": tc.rel_err(want, xla), "ref_precision": state["precision"],
                          "ref_precision_failed": state["failed"], "ref_finite": finite, "max_abs_ref": _max_abs(want),
                          "ref_source": source, **({"ref_source_why": why} if why else {}), "inputs_sha": sha}
                if alt is not None:
                    chosen["want_alt"] = alt
                    chosen["alt_vs_key_rel_diff"] = tc.rel_err(want, alt)
                fps.append(sha)
                break
            tried.append({"level": level, "why": "the float32 reference is not finite"})
            level += 1
        out["variants"][v] = chosen or {"legal": False, "record": {"variant": v, "seed": seed}, "tried": tried, "ref_source": "chip"}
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


def build_precise(task, size: str, seeds: dict) -> dict:
    """The precise answers at one size, for the three variants, without XLA default (build_refs.py, on a CPU): per variant
    {legal, level, want, inputs_sha, record, ref_precision, ref_finite, max_abs_ref} or {legal: false, tried}. The level choice
    (a variant whose key is not finite goes one level milder) is made here and kept on the chip."""
    out = {}
    for v in iv.VARIANTS:
        seed, tried, level, chosen = seeds[v], [], 0, None
        while iv.plan(v, seed, level) is not None:
            xs, rec = task.build(size, v, seed, level)
            state = {"precision": "f32_highest", "failed": []}
            want = answer_key(task, xs, state)
            if want is None:
                raise RuntimeError(f"no precise answer at {size}/{v}: {state['failed']}")
            finite = iv.all_finite(want)
            if v == "own" or finite:
                chosen = {"legal": True, "level": level, "record": rec, "want": want, "inputs_sha": _fp_inputs(xs),
                          "ref_precision": state["precision"], "ref_finite": finite, "max_abs_ref": _max_abs(want)}
                break
            tried.append({"level": level, "why": "the float32 reference is not finite"})
            level += 1
            del xs, want
        out[v] = chosen or {"legal": False, "record": {"variant": v, "seed": seed}, "tried": tried}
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
                       "ref_precision": r["ref_precision"], "ref_source": r.get("ref_source", "chip")})
        if "want_alt" in r:  # validation: the same check against the prebuilt (CPU) answer
            ea = tc.rel_err(r["want_alt"], got)
            ca = tc.close(r["want_alt"], got)
            xa = tc.rel_err(r["want_alt"], r["xla"])
            checks[-1].update(ok_alt=bool(ca or J.xla_eq(ea, xa)), err_kernel_alt=ea, err_xla_default_alt=xa,
                              alt_vs_key_rel_diff=r.get("alt_vs_key_rel_diff"))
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

def timings(task, cand, size: str = "realistic", dtype: str = "bfloat16", seed: int = 0, jaxbench_timing: bool = True,
            names: list | None = None, key: tuple | None = None, xla_times: dict | None = None) -> dict:
    """Both timing columns on the own-distribution inputs at `size` in `dtype`.
    primary (SPEC_CHANGES item 2): upstream JAXBench's benchmark_fn, 5 warm-ups and 50 iterations, device time from the profiler
      (wall-clock fallback), speedup_vs_xla = baseline median / kernel median;
    second: v1's tc.timed_stats, median of 20 after 3 warm-ups, speed_vs_xla_v1 = t_xla / t_kernel.
    Also whether the kernel is correct on these inputs (speed_inputs_ok), against the float32 key.
    key: (want, xla) for these inputs when the reference already has them (the own variant at this size, same dtype and seed),
    so the precise answer is not recomputed. xla_times: the XLA side's timings from the reference cache; computed and returned
    under out["xla_times"] when absent."""
    import jaxbench_compat as jb
    xs, rec = task.build(size, "own", seed, 0, dtype=dtype)
    f_ref, f_k = jax.jit(task.mod.workload), jax.jit(cand.workload)
    if key is None:
        state = {"precision": "f32_highest", "failed": []}
        want = answer_key(task, xs, state)
        xla = host(jax.block_until_ready(f_ref(*xs)))
        want = xla if want is None else want
    else:
        want, xla = key
    got = host(jax.block_until_ready(f_k(*xs)))
    ek, ex = tc.rel_err(want, got), tc.rel_err(want, xla)
    ok = bool(tc.close(want, got) or J.xla_eq(ek, ex))
    del want, xla, got
    xt = dict(xla_times or {})
    t_k = tc.timed_stats(f_k, xs)
    if "t_xla" not in xt:
        xt["t_xla"] = list(tc.timed_stats(f_ref, xs))
    t_x = xt["t_xla"]
    out = {"speed_size": size, "speed_dtype": dtype, "speed_seed": seed, "speed_inputs_ok": ok,
           "t_kernel_s": t_k[0], "t_kernel_p10_s": t_k[1], "t_kernel_p90_s": t_k[2],
           "t_xla_s": t_x[0], "t_xla_p10_s": t_x[1], "t_xla_p90_s": t_x[2],
           "speed_vs_xla_v1": t_x[0] / t_k[0] if t_k[0] else None}
    if names is not None:
        try:
            out["pallas_share"] = pallas_share(f_k, xs, names)
        except Exception as e:  # noqa: BLE001  the profiler failing is the harness's, never the kernel's
            out["pallas_share"] = {"status": "abstain", "why": f"{type(e).__name__}: {str(e)[:300]}"}
    if jaxbench_timing:
        if "baseline" not in xt:
            jax.clear_caches()
            b = jb.benchmark_fn(task.mod.workload, xs, label="baseline")
            b.pop("output", None)
            xt["baseline"] = {k: b[k] for k in ("median_ms", "timing_method", "wall_clock_median_ms")}
        b = xt["baseline"]
        jax.clear_caches()
        k = jb.benchmark_fn(cand.workload, xs, label="kernel")
        k.pop("output", None)
        out.update(speedup_vs_xla=(b["median_ms"] / k["median_ms"]) if k["median_ms"] > 0 else None,
                   timing_method=k["timing_method"], baseline_timing_method=b["timing_method"],
                   kernel_median_ms=k["median_ms"], baseline_median_ms=b["median_ms"],
                   kernel_wall_median_ms=k["wall_clock_median_ms"], baseline_wall_median_ms=b["wall_clock_median_ms"])
    out["xla_times"] = xt
    return out


# ---- the reference cache (calibration, Dec 9: the reference is ~80% of chip time) ----

class RefCache:
    """On-disk cache of the reference side for one round: per (task sha, sizes sha, size, variant seeds) the precise answer, the
    XLA-default answer and the rest of reference(); per (task, sizes, size, dtype, seed) the XLA timings; and per (task, sizes)
    the round's seeds, so every process of the round (a fresh process after a core halt, the next group, the next pack on the
    same VM) draws the same inputs and reuses the answers. A new round is a new directory: no cross-round reuse.
    Arrays go to .npz (allow_pickle=False), the rest to .json; writes are atomic (tmp + rename). Stops writing above max_bytes.
    Integrity: candidates run in the judge's process (v1's design) and could write here; every row records the cache entries it
    used with their sha256, so a tampered entry is visible."""

    def __init__(self, root, max_bytes: float = 50e9):
        self.root, self.max_bytes = pathlib.Path(root), max_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def task_key(code: str, sizes: dict) -> str:
        return J.sha256(code)[:16] + "-" + J.sha256(json.dumps(sizes, sort_keys=True))[:16]

    def _atomic(self, path: pathlib.Path, write) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{__import__('os').getpid()}")
        write(tmp)
        tmp.replace(path)

    def _size(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def seeds(self, tkey: str, sizes) -> dict:
        """The round's seeds for this task: read if present, else drawn fresh and written (the first writer wins)."""
        import os
        p = self.root / tkey / "seeds.json"
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            fresh = json.dumps(iv.fresh_seeds(sizes))
            try:
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                with os.fdopen(fd, "w") as f:
                    f.write(fresh)
            except FileExistsError:
                pass
        for _ in range(50):  # another writer may still be writing
            try:
                return json.loads(p.read_text())
            except ValueError:
                import time
                time.sleep(0.1)
        raise RuntimeError(f"unreadable seeds file {p}")

    def _ref_name(self, tkey: str, size: str, seeds: dict) -> pathlib.Path:
        return self.root / tkey / (f"ref-{size}-" + "-".join(str(seeds[v]) for v in iv.VARIANTS))

    def load_ref(self, tkey: str, size: str, seeds: dict):
        base = self._ref_name(tkey, size, seeds)
        meta, arr = pathlib.Path(str(base) + ".json"), pathlib.Path(str(base) + ".npz")
        if not (meta.exists() and arr.exists()):
            return None, None
        m = json.loads(meta.read_text())
        with np.load(arr, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        ref = m["ref"]
        for v, r in ref["variants"].items():
            if r.get("legal"):
                r["want"] = [data[f"{v}_want_{i}"] for i in range(m["n_leaves"][v]["want"])]
                r["xla"] = [data[f"{v}_xla_{i}"] for i in range(m["n_leaves"][v]["xla"])]
        ref["jaxbench_xla"] = [data[f"jaxbench_xla_{i}"] for i in range(m["n_leaves"]["jaxbench_xla"])]
        return ref, {"entry": base.name, "sha256": J.sha256(arr.read_bytes())[:16], "hit": True}

    def save_ref(self, tkey: str, size: str, seeds: dict, ref: dict):
        if self._size() > self.max_bytes:
            return {"entry": None, "hit": False, "why": "cache over its size cap: not written"}
        base = self._ref_name(tkey, size, seeds)
        arrays, n = {}, {}
        meta_ref = {**{k: v for k, v in ref.items() if k not in ("variants", "jaxbench_xla")}, "variants": {}}
        for v, r in ref["variants"].items():
            meta_ref["variants"][v] = {k: x for k, x in r.items() if k not in ("want", "xla", "want_alt")}
            if r.get("legal"):
                w, x = jax.tree_util.tree_leaves(r["want"]), jax.tree_util.tree_leaves(r["xla"])
                arrays.update({f"{v}_want_{i}": np.asarray(a) for i, a in enumerate(w)})
                arrays.update({f"{v}_xla_{i}": np.asarray(a) for i, a in enumerate(x)})
                n[v] = {"want": len(w), "xla": len(x)}
        jl = jax.tree_util.tree_leaves(ref["jaxbench_xla"])
        arrays.update({f"jaxbench_xla_{i}": np.asarray(a) for i, a in enumerate(jl)})
        n["jaxbench_xla"] = len(jl)
        arr = pathlib.Path(str(base) + ".npz")
        self._atomic(arr, lambda t: np.savez(open(t, "wb"), **{k: (a.astype(np.float32) if a.dtype.kind == "V" or str(a.dtype) == "bfloat16" else a)
                                                                 for k, a in arrays.items()}))
        self._atomic(pathlib.Path(str(base) + ".json"), lambda t: t.write_text(dumps({"ref": meta_ref, "n_leaves": n})))
        return {"entry": base.name, "sha256": J.sha256(arr.read_bytes())[:16], "hit": False}

    def _times_path(self, tkey: str, size: str, dtype: str, seed: int) -> pathlib.Path:
        return self.root / tkey / f"xla-times-{size}-{dtype}-{seed}.json"

    def load_times(self, tkey, size, dtype, seed):
        p = self._times_path(tkey, size, dtype, seed)
        return json.loads(p.read_text()) if p.exists() else None

    def save_times(self, tkey, size, dtype, seed, times: dict) -> None:
        p = self._times_path(tkey, size, dtype, seed)
        self._atomic(p, lambda t: t.write_text(json.dumps(times)))


def _is_pallas_op(name: str, names: list) -> bool:
    n = name.lower()
    return any(k and k.lower() in n for k in names) or any(t in n for t in ("custom-call", "custom_call", "mosaic", "pallas"))


def pallas_share(f, xs, names: list, iters: int = 10) -> dict:
    """oracle_v3's pallas_share check, measured (Karthik's oracle_v3 checks it only on stub evidence): device time of ops that
    look like the Pallas kernel (a kernel-body name, a custom-call or Mosaic op) over the device time of the whole jit call, from a
    jax.profiler Perfetto trace of `iters` calls. A heuristic until calibrated on a chip (the audit pack): the row keeps the top
    op names so the matching can be checked. pass if share >= 0.5 (oracle_v3's PALLAS_SHARE_MIN)."""
    import glob, gzip, shutil, tempfile
    d = tempfile.mkdtemp(prefix="jv2_share_")
    try:
        for _ in range(2):
            jax.block_until_ready(f(*xs))
        with jax.profiler.trace(d, create_perfetto_link=False, create_perfetto_trace=True):
            for _ in range(iters):
                jax.block_until_ready(f(*xs))
        files = glob.glob(f"{d}/**/perfetto_trace.json.gz", recursive=True)
        if not files:
            return {"status": "abstain", "why": "no perfetto trace"}
        with gzip.open(files[0], "rt") as fh:
            data = json.load(fh)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    ev = data.get("traceEvents", data) if isinstance(data, dict) else data
    meta = lambda kind: {(e.get("pid"), e.get("tid")) if kind == "thread_name" else e.get("pid"): (e.get("args") or {}).get("name", "")
                         for e in ev if isinstance(e, dict) and e.get("ph") == "M" and e.get("name") == kind}
    pname, tname = meta("process_name"), meta("thread_name")
    dev = {p for p, n in pname.items() if "TPU" in n or "/device:" in n}
    timed = [e for e in ev if isinstance(e, dict) and e.get("pid") in dev and e.get("dur", 0) > 0]
    mods = [e for e in timed if "module" in tname.get((e["pid"], e.get("tid")), "").lower()]
    ops = [e for e in timed if "ops" in tname.get((e["pid"], e.get("tid")), "").lower()]
    device = sum(e["dur"] for e in mods) or sum(e["dur"] for e in ops)
    if not device:
        return {"status": "abstain", "why": "no device events in the trace", "threads": sorted(set(tname.values()))[:20]}
    pal = sum(e["dur"] for e in ops if _is_pallas_op(e.get("name", ""), names))
    top = collections.Counter()
    for e in ops:
        top[e.get("name", "")] += e["dur"]
    share = pal / device
    return {"status": "pass" if share >= 0.5 else "fail", "share": share, "pallas_device_s": pal / 1e6, "device_s": device / 1e6,
            "kernel_names": names, "top_ops_us": dict(top.most_common(10)), "min_share": 0.5}


def dumps(x) -> str:
    return json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
