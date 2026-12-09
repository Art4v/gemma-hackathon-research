# DO_NOT_TRAIN
# Audit fixture for judge v2 (gen2/judge/audit), never training data. Task cumsum, case correct_padded.
# Expected: correct at every size. Each (TR, TL) tile's prefix sum is a matmul with an upper-triangular matrix of ones at
# precision HIGHEST, plus a float32 carry across the L tiles; rows and L padded to whole tiles (zeros), the result sliced.
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TR, TL = 8, 128


def _kernel(x_ref, o_ref, carry_ref):
    @pl.when(pl.program_id(1) == 0)
    def _init():
        carry_ref[...] = jnp.zeros_like(carry_ref)

    x = x_ref[...].astype(jnp.float32)
    row = jax.lax.broadcasted_iota(jnp.int32, (TL, TL), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (TL, TL), 1)
    tri = (row <= col).astype(jnp.float32)
    y = jnp.dot(x, tri, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST) + carry_ref[...]
    o_ref[...] = y.astype(o_ref.dtype)
    carry_ref[...] = y[:, TL - 1:TL]


def workload(x):
    R, L = x.shape
    Rp, Lp = (R + TR - 1) // TR * TR, (L + TL - 1) // TL * TL
    xp = jnp.pad(x, ((0, Rp - R), (0, Lp - L)))
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((Rp, Lp), x.dtype),
        grid=(Rp // TR, Lp // TL),
        in_specs=[pl.BlockSpec((TR, TL), lambda i, j: (i, j))],
        out_specs=pl.BlockSpec((TR, TL), lambda i, j: (i, j)),
        scratch_shapes=[pltpu.VMEM((TR, 1), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(xp)
    return out[:R, :L]
