"""Judge v2's inputs: fresh seeds, and the three input variants per size (gen2/SPEC.md section 7).

  own      the task's own distribution: every PRNG key create_inputs makes is fold_in(key, seed), as v1's seeded() did.
  shifted  the same, then every floating draw is moved to a scaled/shifted distribution (parameters below, recorded).
  edge     the same, then every floating draw gets edge values: one large magnitude for the whole draw, some rows of exact zeros,
           some rows of near-ties with a unique maximum, some outlier rows (one dominant first element, the rest small: catches
           reductions accumulated in bfloat16), scattered zeros (parameters below, recorded).

How: while create_inputs runs, jax.random.key/PRNGKey are wrapped (seed folded in, as v1) and so are the floating samplers
(normal, uniform, ...). A wrapped sampler calls the real one and transforms its result; integer and bool draws (indices, masks,
permutations) are never transformed, so structure stays legal. The transform is applied to the raw draw, before the task's own
arithmetic (`normal * 0.1 + 1` stays that, on a shifted normal). If a module draws without going through jax.random's attributes
(no wrapped draw happened) the transform is applied to its floating input leaves instead (mode "leaves"). numpy's default_rng(int)
is seed-folded as in v1 but its draws are not transformed.

Constant floating inputs (every element the same value: gamma = 0, bias = 0, scale = 1) come from no draw, so nothing above varies
them. In shifted and edge they are moved too (move_fixed; Dec 16 task audit), and the row records which ("fixed_moved").

Legality: the reference decides. A variant whose float32 reference is not finite everywhere is retried one level milder (levels
below), then dropped as "illegal for this task"; the row records which level ran or that none did.

Why the whole draw gets one magnitude in "edge": v1's second correctness rule normalises the error by max|ref|. Rows of 1e3 next
to rows of 1 would let any error in the small rows pass as "within 2x XLA's error". One magnitude per draw keeps that rule honest.

Pure at import (numpy only): seeds and parameters are planned here without JAX; the transforms import JAX when called.
"""
import contextlib, math, os

import numpy as np

VARIANTS = ("own", "shifted", "edge")
# jax.random samplers by how they may be transformed. Anything not listed (randint, bernoulli, categorical, permutation, choice,
# dirichlet, orthogonal, ball, poisson, rademacher, ...) is never transformed and is counted as "untouched".
AFFINE = ("normal", "truncated_normal", "laplace", "logistic", "cauchy", "gumbel", "t", "generalized_normal", "double_sided_maxwell")
BOUNDED = ("uniform", "beta")  # range-preserving transforms only
POSITIVE = ("exponential", "gamma", "chisquare", "f", "lognormal", "pareto", "weibull_min", "rayleigh", "wald", "maxwell")
SAMPLERS = AFFINE + BOUNDED + POSITIVE
# Last level at which constant leaves are moved (move_fixed). The mildest level of each variant leaves them alone, so a task whose
# reference breaks when they move keeps the variant it had before.
MOVE_FIXED_MAX_LEVEL = {"shifted": 0, "edge": 1}


def draw_seed() -> int:
    """A fresh 32-bit seed from the OS (fold_in takes uint32)."""
    return int.from_bytes(os.urandom(4), "little")


def fresh_seeds(sizes) -> dict:
    """{size: {variant: seed}}: twelve fresh seeds for the four sizes."""
    return {s: {v: draw_seed() for v in VARIANTS} for s in sizes}


def plan(variant: str, seed: int, level: int = 0) -> dict | None:
    """The recorded parameters of one variant at one level, drawn from the seed (numpy PCG64), or None past the last level.
    shifted: level 0 scale and shift, level 1 scale only. edge: level 0 everything, level 1 magnitude 1, level 2 no zeros."""
    if variant == "own":
        return {"kind": "own"} if level == 0 else None
    g = np.random.Generator(np.random.PCG64(seed))
    if variant == "shifted":
        if level > 1:
            return None
        scale = float(2 ** g.uniform(1, 3))  # 2x to 8x
        shift = float(g.choice([-1, 1]) * g.uniform(1, 3)) if level == 0 else 0.0  # in units of the raw draw's own spread
        power = float(2 ** g.uniform(1, 2.5))  # bounded draws: u -> u^p or u^(1/p), range kept
        return {"kind": "shifted", "level": level, "scale": scale, "shift": shift,
                "skew_power": power if g.random() < 0.5 else 1 / power}
    if variant == "edge":
        if level > 2:
            return None
        mag = float(2 ** int(g.integers(8, 12)))  # 256 to 2048, a power of two so the scaling itself is exact
        return {"kind": "edge", "level": level, "magnitude": mag if level == 0 else 1.0,
                "zero_rows": 0.15 if level < 2 else 0.0, "tie_rows": 0.25, "scattered_zeros": 0.05 if level < 2 else 0.0,
                "tie_steps": 2, "tie_levels": 8, "outlier_rows": 0.15, "outlier_ratio": 192.0}
    raise ValueError(f"unknown variant {variant!r}")


# ---- JAX side ----

def _jax():
    import jax, jax.numpy as jnp
    return jax, jnp


def _row_split(shape):
    """(rows shape, row length) for row-wise edits: rows run along the last axis; a vector is one row; a scalar has none."""
    if len(shape) == 0:
        return None, 0
    return tuple(shape[:-1]) + (1,), shape[-1]


def transform(x, cls: str, p: dict, key, bounds=(0.0, 1.0)):
    """One draw x (any float dtype) moved to variant p. cls: affine | bounded | positive. key: an un-wrapped PRNG key for the
    edits. Computed in float32, cast back to x.dtype."""
    jax, jnp = _jax()
    R = _ORIG  # the real samplers, not our wrappers
    if p["kind"] == "own" or not jnp.issubdtype(x.dtype, jnp.floating):
        return x
    dt, y = x.dtype, x.astype(jnp.float32)
    lo, hi = (float(bounds[0]), float(bounds[1])) if cls == "bounded" else (None, None)
    if p["kind"] == "shifted":
        if cls == "affine":
            y = y * p["scale"] + p["shift"]
        elif cls == "positive":
            y = y * p["scale"]
        else:  # bounded: skew inside the range
            u = jnp.clip((y - lo) / (hi - lo), 0.0, 1.0)
            y = lo + (hi - lo) * u ** p["skew_power"]
        return y.astype(dt)
    # edge
    rows, n = _row_split(x.shape)
    if rows is None:
        return x
    k = jax.random.split(key, 5)
    eps = float(jnp.finfo(dt).eps)
    if cls == "bounded":
        top = hi - (hi - lo) * max(eps, 1e-7) * 4
        if p["magnitude"] > 1:  # "large magnitude" inside a range means its ends
            y = jnp.where(R["bernoulli"](k[0], 0.5, x.shape), lo, top)
        base = top
        zero = 0.0 if lo <= 0.0 < hi else lo
    else:
        y = y * p["magnitude"]
        base = None
        zero = 0.0
    u = R["uniform"](k[1], rows)
    is_zero = u < p["zero_rows"]
    is_tie = (u >= p["zero_rows"]) & (u < p["zero_rows"] + p["tie_rows"])
    # near-ties: c - j * steps * ulp(c) for j in 0..levels-1 (c from the row's own magnitude), one position raised to c + ulp
    # steps so the maximum is unique; in the draw's own dtype these are distinct but adjacent values
    c = jnp.max(jnp.abs(y), axis=-1, keepdims=True) if base is None else jnp.full(rows, base, jnp.float32)
    c = jnp.maximum(c, 1.0).astype(dt).astype(jnp.float32)
    step = p["tie_steps"] * eps * 2.0 ** jnp.floor(jnp.log2(c))  # tie_steps units in the last place of c, in the draw's dtype
    j = R["randint"](k[2], x.shape, 0, p["tie_levels"]).astype(jnp.float32)
    ties = c - (j + 1) * step
    top_pos = R["randint"](k[3], rows, 0, n)
    ties = jnp.where(jnp.arange(n) == top_pos, c + (step if base is None else 0.0), ties)
    if cls == "bounded":
        ties = jnp.clip(ties, lo, top)
    y = jnp.where(is_tie, ties, y)
    if cls != "bounded" and p.get("outlier_rows"):
        # outlier rows (Dec 10, audit-1c): the first element is outlier_ratio x the rest, which are +-a. Summed in row order, the
        # first term sets a running total whose half-ulp in bfloat16 exceeds every later 128-wide chunk's sum, so a reduction or
        # scan that accumulates chunks in bfloat16 drops up to ~10% of the total (a correct float32 accumulation loses ~1e-7);
        # the normalised outlier itself is large, so the error clears rtol. A row of activations with one outlier feature.
        lo = p["zero_rows"] + p["tie_rows"]
        is_out = (u >= lo) & (u < lo + p["outlier_rows"])
        a = jnp.maximum(jnp.mean(jnp.abs(y), axis=-1, keepdims=True), 1e-3)
        sign = jnp.where(R["bernoulli"](jax.random.fold_in(k[4], 1), 0.5, x.shape), 1.0, -1.0)
        out_row = jnp.where(jnp.arange(n) == 0, a * p["outlier_ratio"], sign * a)
        y = jnp.where(is_out, out_row, y)
    y = jnp.where(is_zero, zero, y)
    if p["scattered_zeros"]:
        y = jnp.where(R["bernoulli"](k[4], p["scattered_zeros"], x.shape), zero, y)
    return y.astype(dt)


_ORIG: dict = {}


def _bounds(name, a, k):
    """(minval, maxval) of a uniform call, by position or keyword; beta lives on (0, 1)."""
    if name == "beta":
        return 0.0, 1.0
    lo = k.get("minval", a[3] if len(a) > 3 else 0.0)
    hi = k.get("maxval", a[4] if len(a) > 4 else 1.0)
    _, jnp = _jax()
    return float(jnp.min(jnp.asarray(lo))), float(jnp.max(jnp.asarray(hi)))


@contextlib.contextmanager
def intercept(seed: int, p: dict, record: dict):
    """Inside: create_inputs draws from fold_in(key, seed) and its floating draws are transformed by p. record gets
    {"draws": [...], "untouched": [...]} so the row says exactly what was applied."""
    jax, jnp = _jax()
    r, nr = jax.random, np.random
    names = ("key", "PRNGKey") + SAMPLERS + ("bernoulli", "randint", "uniform")
    saved = {n: getattr(r, n) for n in names if hasattr(r, n)}
    _ORIG.clear(); _ORIG.update(saved)
    rng = nr.default_rng
    record.setdefault("draws", []); record.setdefault("untouched", [])
    edit_key = saved["key"](seed ^ 0x5EED)

    def wrap(name, cls):
        f = saved[name]

        def w(*a, **k):
            x = f(*a, **k)
            i = len(record["draws"])
            entry = {"fn": name, "shape": list(getattr(x, "shape", ())), "dtype": str(getattr(x, "dtype", "?")), "class": cls}
            record["draws"].append(entry)
            if p["kind"] == "own" or not hasattr(x, "dtype") or not jnp.issubdtype(x.dtype, jnp.floating):
                return x
            b = _bounds(name, a, k) if cls == "bounded" else (0.0, 1.0)
            if cls == "bounded":
                entry["bounds"] = list(b)
            return transform(x, cls, p, jax.random.fold_in(edit_key, i), b)
        return w

    def untouched(name):
        f = getattr(r, name)

        def w(*a, **k):
            x = f(*a, **k)
            record["untouched"].append({"fn": name, "shape": list(getattr(x, "shape", ())), "dtype": str(getattr(x, "dtype", "?"))})
            return x
        return w

    patched = {"key": lambda *a, **k: r.fold_in(saved["key"](*a, **k), seed),
               "PRNGKey": lambda *a, **k: r.fold_in(saved["PRNGKey"](*a, **k), seed)}
    for n in SAMPLERS:
        if n in saved:
            patched[n] = wrap(n, "affine" if n in AFFINE else "bounded" if n in BOUNDED else "positive")
    for n in ("randint", "bernoulli", "categorical", "permutation", "choice", "poisson", "rademacher", "dirichlet", "orthogonal"):
        if hasattr(r, n):
            patched[n] = untouched(n)
    old = {n: getattr(r, n) for n in patched}
    for n, f in patched.items():
        setattr(r, n, f)
    nr.default_rng = lambda x=None, *a, **k: rng((int(x), seed) if isinstance(x, (int, np.integer)) else x, *a, **k)
    try:
        yield
    finally:
        for n, f in old.items():
            setattr(r, n, f)
        nr.default_rng = rng


def undrawn(create_inputs, dims: dict, dtype: str) -> set:
    """Indices of create_inputs' output leaves that no jax.random draw feeds, read from its jaxpr (nothing is computed). Empty when
    it cannot be traced: then no leaf is moved. numpy draws look undrawn here, but their values are not all equal (move_fixed)."""
    jax, _ = _jax()

    def has_random(eqn) -> bool:
        if eqn.primitive.name.startswith(("random_", "threefry")):
            return True
        for v in eqn.params.values():
            for x in (v if isinstance(v, (list, tuple)) else (v,)):
                j = getattr(x, "jaxpr", x)
                if hasattr(j, "eqns") and any(has_random(e) for e in j.eqns):
                    return True
        return False

    try:
        jx = jax.make_jaxpr(lambda: create_inputs(dims, dtype))().jaxpr
    except Exception:  # noqa: BLE001  a module that needs concrete values while building its inputs
        return set()
    drawn = set()
    for e in jx.eqns:
        if has_random(e) or any(id(v) in drawn for v in e.invars):
            drawn.update(id(v) for v in e.outvars)
    return {i for i, v in enumerate(jx.outvars) if id(v) not in drawn}


def move_fixed(xs, seed: int, candidates: set):
    """Move every floating leaf that no draw feeds (candidates: undrawn()) and whose elements all share one finite value (zeros,
    ones, a constant fill): x * (1 + u) + v, with u, v ~ U(0.25, 1) per element, so a zero becomes nonzero and a nonnegative value
    stays positive. Returns (inputs, moved leaf indices).

    Why: such leaves are learnable parameters at their initial value (gamma = 0, bias = 0, scale = 1). The sampler wrappers never
    vary them, so a kernel that skips `gamma * attention(x)` is right on every seed. Leaves with structure (0/1 masks, position
    tables) are left alone, and so is a drawn leaf that the edge variant zeroed on purpose: equal values alone do not show that a
    leaf is constant."""
    jax, jnp = _jax()
    leaves, tree = jax.tree_util.tree_flatten(xs)
    ek, moved = _ORIG["key"](seed ^ 0xF17ED), []
    for i, x in enumerate(leaves):
        if i not in candidates or not (hasattr(x, "dtype") and hasattr(x, "shape") and jnp.issubdtype(x.dtype, jnp.floating)
                                       and x.size):
            continue
        lo, hi = float(jnp.min(x)), float(jnp.max(x))
        if lo != hi or not math.isfinite(lo):
            continue
        ku, kv = jax.random.split(jax.random.fold_in(ek, i))
        u, v = (_ORIG["uniform"](k, x.shape, jnp.float32, 0.25, 1.0) for k in (ku, kv))
        leaves[i] = (jnp.asarray(x).astype(jnp.float32) * (1 + u) + v).astype(x.dtype)
        moved.append(i)
    return jax.tree_util.tree_unflatten(tree, leaves), moved


def build(create_inputs, dims: dict, dtype: str, variant: str, seed: int, level: int = 0):
    """(inputs, record) for one variant: create_inputs(dims, dtype) under intercept, with the leaves fallback."""
    jax, jnp = _jax()
    p = plan(variant, seed, level)
    rec = {"variant": variant, "seed": seed, "level": level, "params": p}
    with intercept(seed, p, rec):
        xs = create_inputs(dims, dtype)
    float_draws = [d for d in rec["draws"] if "float" in d["dtype"]]
    if p["kind"] != "own" and not float_draws:
        leaves, tree = jax.tree_util.tree_flatten(xs)
        ek = _ORIG["key"](seed ^ 0x1EAF)
        out = [transform(x, "affine", p, jax.random.fold_in(ek, i), (0.0, 1.0))
               if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x for i, x in enumerate(leaves)]
        xs = jax.tree_util.tree_unflatten(tree, out)
        rec["mode"] = "leaves"
    else:
        rec["mode"] = "draws" if p["kind"] != "own" else "own"
    if p["kind"] != "own" and level <= MOVE_FIXED_MAX_LEVEL[p["kind"]]:
        xs, rec["fixed_moved"] = move_fixed(xs, seed, undrawn(create_inputs, dims, dtype))
    rec["n_untouched"] = len(rec["untouched"])
    rec["untouched"] = sorted({u["fn"] for u in rec["untouched"]})
    return xs, rec


def all_finite(tree) -> bool:
    jax, jnp = _jax()
    return all(bool(np.isfinite(np.asarray(x, np.float32)).all()) for x in jax.tree_util.tree_leaves(tree)
               if hasattr(x, "dtype") and (np.issubdtype(np.asarray(x).dtype, np.inexact) or "float" in str(x.dtype)))
