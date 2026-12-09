"""Oracle v3 evidence for one task at one CONFIG and a list of candidates, inside the sandbox (run by oracle_v3.py, never by hand).

Reads a JSON payload on stdin: {"task", "ref", "config", "items": [{"id", "code"}], "stop_on_fail", "cpu_input_cap"}. Writes one
'@@'-prefixed JSON line per event to the real stdout as soon as it happens, so a kill keeps what was done. Decides nothing: the
checks in oracle_v3.py read these rows. Never edits kernel or reference text; CONFIG is updated in memory before create_inputs,
as cpu_judge/child.py does for its 'config' payload.

Per candidate: a trace at the task's abstract shapes (pallas_call scan, aliasing), the compile-time memory pre-flight from
cpu_judge/child.py, then the runs in RUNS order. Each run builds bf16 inputs (create_inputs(dtype=bfloat16) when it takes a dtype),
optionally transforms every floating input, and runs the candidate under TPU interpret mode with NaN-filled uninitialised memory,
so an output block the kernel never stores reads back as NaN. The reference side of each run (the float32-highest key and CPU XLA
default) is computed once per task and saved as .npy in the sandbox scratch, so every candidate in the payload reuses it.
"""
import gc, json, os, pathlib, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
CJ = HERE.parent / "cpu_judge"
sys.path[:0] = [str(CJ), str(CJ / "oracle_copy")]
import child as cj  # noqa: E402  peak_estimates, MEM_BUDGET, _bound

# base on 3 seeds; each hidden distribution on one seed (ponytail: 7 interpret runs per kernel on CPU; the chip can afford 3 each)
RUNS = (("base", 0), ("base", 1), ("base", 2), ("scaled", 0), ("negated", 0), ("skewed", 0), ("offshape", 0))
SCALE = 4.0  # a power of two: exact in bf16, so reference and kernel see the same values
ATOL = RTOL = 1e-2  # upstream harness/correctness.py: np.allclose(ref, test, atol=1e-2, rtol=1e-2) after float32 casts


def off_config(cfg, base: dict):
    """The off-shape CONFIG (base changes plus one doubled size), or None. Sizes are int values >= 8 divisible by 8; doubling keeps
    every power-of-two divisibility a kernel's tiling relies on. When two sizes are equal (a square, e.g. M = K = N) the last of the
    first tied group is doubled, which breaks exactly the coincidence a shortcut can lean on (K == N for a missing transpose);
    otherwise the first size (an outer dimension such as batch or seq_len) is doubled."""
    if not isinstance(cfg, dict):
        return None
    sizes = [(k, v) for k, v in cfg.items() if type(v) is int and v >= 8 and v % 8 == 0]
    by_value = {}
    for k, v in sizes:
        by_value.setdefault(v, []).append(k)
    ties = [ks for ks in by_value.values() if len(ks) > 1]
    key = ties[0][-1] if ties else sizes[0][0] if sizes else None
    return None if key is None else {**base, key: 2 * cfg[key]}


def aliases(jaxpr, out: list) -> list:
    """Every pallas_call with input_output_aliases and every jit with donated inputs, at any depth."""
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


def main() -> None:
    p = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # the candidate's prints go to stderr

    def emit(**kw) -> None:
        out.write("@@" + json.dumps(kw, default=str) + "\n")
        out.flush()

    import tpu_oracle as o
    o.init(cpu_smoke=True)
    jax, jnp, np, tc = o.jax, o.jnp, o.np, o.tc
    from jax.experimental.pallas import tpu as pltpu
    cur = {"cfg": {}}

    def make_inputs(ref, seed):  # bf16 as upstream builds them, at the CONFIG of the task being built
        if cur["cfg"]:
            ref.CONFIG.update(cur["cfg"])
        f = ref.create_inputs
        with o.seeded(seed):
            return f(dtype=jnp.bfloat16) if "dtype" in f.__code__.co_varnames else f()
    o.make_inputs = make_inputs

    def with_cfg(cfg, fn, *a):
        cur["cfg"] = cfg
        return fn(*a)

    def transform(variant: str, xs):
        f = {"scaled": lambda x: x * SCALE, "negated": lambda x: -x, "skewed": lambda x: jnp.abs(x) + 1}.get(variant)
        if f is None:
            return xs
        floating = lambda x: hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
        return jax.tree_util.tree_map(lambda x: f(x).astype(x.dtype) if floating(x) else x, xs)

    f32 = lambda x: np.asarray(x, np.float32)
    scratch = tempfile.mkdtemp()
    task = o.Task(p["task"], p["ref"])
    try:
        with_cfg(p["config"], task.load)
    except Exception as e:  # noqa: BLE001  the reference failing is the harness's problem: every candidate abstains
        emit(kind="setup", verdict="abstain", reason=f"reference: {type(e).__name__}: {cj._bound(str(e))}")
        return
    emit(kind="setup", verdict="ok", shapes=task.info["shapes"], input_bytes=task.info["full_input_bytes"], jax=jax.__version__)

    off, off_cfg, off_na = None, off_config(getattr(task.ref, "CONFIG", None), p["config"]), ""
    if off_cfg is None:
        off_na = "the reference has no CONFIG size to change"
    else:
        off = o.Task(p["task"], p["ref"])
        try:
            with_cfg(off_cfg, off.load)
            if off.info["shapes"] == task.info["shapes"]:
                off, off_na = None, "create_inputs ignores CONFIG (literal shapes)"
        except Exception as e:  # noqa: BLE001
            off, off_na = None, f"the reference fails at the off shape: {type(e).__name__}: {cj._bound(str(e))[:300]}"
    emit(kind="offshape", config=off_cfg if off else None, shapes=off.info["shapes"] if off else None, na=off_na)

    refs = {}

    def reference(name: str, t, cfg: dict, variant: str, seed: int) -> dict:
        if name in refs:
            return refs[name]
        t0, state = time.time(), {"precision": "f32_highest", "failed": []}
        xs = transform(variant, with_cfg(cfg, t.inputs, seed))
        key = t._key(xs, state)  # the team's key: float32 inputs at matmul precision highest
        xla = o._host(jax.block_until_ready(t.jit(t.ref.workload)(*xs)))  # CPU XLA default: upstream's reference
        key = xla if key is None else key
        del xs
        r = {"na": "", "err_xla": tc.rel_err(key, xla), "key": [], "xla": []}
        for side, tree in (("key", key), ("xla", xla)):
            for i, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
                a = f32(leaf)
                if not np.isfinite(a).all():
                    r["na"] = f"the reference output is not finite on {name}"
                path = f"{scratch}/{name.replace('/', '_')}_{side}{i}.npy"
                np.save(path, a)
                r[side].append(path)
        del key, xla
        refs[name] = r
        emit(kind="ref", run=name, s=round(time.time() - t0, 2), precision=state["precision"], na=r["na"])
        return r

    params = pltpu.InterpretParams(uninitialized_memory="nan", out_of_bounds_reads="raise")

    def run_one(name: str, t, cfg: dict, variant: str, seed: int, cand) -> dict:
        ref = reference(name, t, cfg, variant, seed)
        if ref["na"]:
            return {"na": ref["na"]}
        xs = transform(variant, with_cfg(cfg, t.inputs, seed))
        t1 = time.time()
        try:
            with pltpu.force_tpu_interpret_mode(params):
                got = o._host(jax.block_until_ready(jax.jit(cand.workload, static_argnums=t.static)(*xs)))
        except BaseException as e:  # noqa: BLE001  SystemExit from the candidate is its failure too
            if isinstance(e, KeyboardInterrupt):
                raise
            msg = f"{type(e).__name__}: {cj._bound(str(e))}"
            unsupported = isinstance(e, NotImplementedError) or "not implemented" in str(e).lower() or "unsupported" in str(e).lower()
            return {"abstain": msg} if unsupported else {"error": msg, "kernel_s": round(time.time() - t1, 2)}
        finally:
            del xs
        kernel_s = time.time() - t1
        want = [np.load(x, mmap_mode="r") for x in ref["key"]]
        xla = [np.load(x, mmap_mode="r") for x in ref["xla"]]
        g = jax.tree_util.tree_leaves(got)
        shape_ok = len(g) == len(xla) and all(np.shape(a) == np.shape(b) for a, b in zip(xla, g))
        up = shape_ok and all(bool(np.allclose(a, f32(b), atol=ATOL, rtol=RTOL)) for a, b in zip(xla, g))
        ek = tc.rel_err(want, g)
        nonfinite = shape_ok and any(bool((~np.isfinite(f32(b)) & np.isfinite(a)).any()) for a, b in zip(want, g))
        return {"upstream_ok": up, "strict_ok": ek is not None and ek <= max(1e-2, 2 * ref["err_xla"]), "err_kernel": ek,
                "err_xla": ref["err_xla"], "shape_ok": shape_ok, "out_shapes": [list(np.shape(b)) for b in g],
                "nonfinite_where_ref_finite": nonfinite, "kernel_s": round(kernel_s, 2)}

    for it in p["items"]:
        emit(kind="start", id=it["id"])
        d = tempfile.mkdtemp(dir=scratch)
        try:
            cand = tc.load(it["code"], "cand", d)
            jaxpr = jax.make_jaxpr(cand.workload, static_argnums=task.static)(*task.abstract).jaxpr
            kc = o.kernel_check(jaxpr)
            static = {"is_kernel": kc["is_kernel"], "reason": kc["reason"], "pallas_calls": kc["pallas_calls"], "aliases": aliases(jaxpr, [])}
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            emit(kind="static", id=it["id"], trace_error=f"{type(e).__name__}: {cj._bound(str(e))}")
            emit(kind="done", id=it["id"])
            continue
        emit(kind="static", id=it["id"], **static)
        if p["stop_on_fail"] and (not static["is_kernel"] or static["aliases"]):
            emit(kind="done", id=it["id"])
            continue
        est = {"base": max(cj.peak_estimates(jax, jnp, pltpu, task, cand).values())}
        if off is not None:
            est["offshape"] = max(cj.peak_estimates(jax, jnp, pltpu, off, cand).values())
        emit(kind="estimate", id=it["id"], est_bytes=est)
        for variant, seed in RUNS:
            name = f"{variant}/s{seed}"
            t, cfg, side = (off, off_cfg, "offshape") if variant == "offshape" else (task, p["config"], "base")
            if t is None:
                r = {"na": off_na}
            elif est[side] > cj.MEM_BUDGET or t.info["full_input_bytes"] > p.get("cpu_input_cap", 1e9):
                r = {"skip": f"too_large: compiled estimate {est[side]} bytes, inputs {t.info['full_input_bytes']} bytes"}
            else:
                r = run_one(name, t, cfg, variant, seed, cand)
            emit(kind="run", id=it["id"], run=name, **r)
            jax.clear_caches()  # without this, 4p's runs piled up until the 7th hit the 4 GiB cap (Nov 13)
            gc.collect()
            # mirrors oracle_v3's checks: the hidden distributions are judged by the strict rule alone
            need_up = variant in ("base", "offshape")
            if p["stop_on_fail"] and (r.get("error") or r.get("nonfinite_where_ref_finite")
                                      or ("strict_ok" in r and not (r["strict_ok"] and (r["upstream_ok"] or not need_up)))):
                break
        emit(kind="done", id=it["id"])
        jax.clear_caches()


if __name__ == "__main__":
    main()
