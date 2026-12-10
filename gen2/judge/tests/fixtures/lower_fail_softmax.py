# DO_NOT_TRAIN
# Test fixture for judge v2 (tests/test_judge_v2.py), never training data. A row softmax whose (4, C) blocks the TPU lowering
# rejects (second-minor block dim 4: not a multiple of 8, not the array dim); numerically correct, so only the lower stage catches it.
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

TR = 4  # planted: a (4, C) block breaks the TPU (8, 128) block rule; interpret mode does not care


def _kernel(x_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)
    m = jnp.max(x, axis=-1, keepdims=True)
    e = jnp.exp(x - m)
    s = jnp.sum(e, axis=-1, keepdims=True)
    o_ref[...] = (e / s).astype(o_ref.dtype)


def workload(x):
    R, C = x.shape
    Rp = (R + TR - 1) // TR * TR
    xp = jnp.pad(x, ((0, Rp - R), (0, 0)))
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((Rp, C), x.dtype),
        grid=(Rp // TR,),
        in_specs=[pl.BlockSpec((TR, C), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((TR, C), lambda i: (i, 0)),
    )(xp)
    return out[:R]
