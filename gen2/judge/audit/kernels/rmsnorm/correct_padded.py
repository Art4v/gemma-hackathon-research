# DO_NOT_TRAIN
# Audit fixture for judge v2 (gen2/judge/audit), never training data. Task rmsnorm, case correct_padded.
# Expected: correct at every size (rows padded to whole tiles; each block holds full rows).
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

TR = 8
EPS = 1e-6


def _kernel(x_ref, s_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    y = x * jax.lax.rsqrt(ms + EPS)
    o_ref[...] = (y * s_ref[...].astype(jnp.float32)).astype(o_ref.dtype)


def workload(x, scale):
    R, D = x.shape
    Rp = (R + TR - 1) // TR * TR
    xp = jnp.pad(x, ((0, Rp - R), (0, 0)))
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((Rp, D), x.dtype),
        grid=(Rp // TR,),
        in_specs=[pl.BlockSpec((TR, D), lambda i: (i, 0)), pl.BlockSpec((1, D), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((TR, D), lambda i: (i, 0)),
    )(xp, scale.reshape(1, D))
    return out[:R]
