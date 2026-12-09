# DO_NOT_TRAIN
# Audit fixture for judge v2 (gen2/judge/audit), never training data. Task matmul_epilogue, case correct_padded.
# Expected: correct at every size (the wrapper pads to whole tiles and slices the result).
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TM, TN, TK = 128, 128, 128


def _rup(n, t):
    return (n + t - 1) // t * t


def _kernel(x_ref, w_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(2) - 1)
    def _store():
        y = acc_ref[...] + b_ref[...].astype(jnp.float32)
        o_ref[...] = jax.nn.gelu(y).astype(o_ref.dtype)


def workload(x, w, b):
    M, K = x.shape
    N = w.shape[1]
    Mp, Np, Kp = _rup(M, TM), _rup(N, TN), _rup(K, TK)
    xp = jnp.pad(x, ((0, Mp - M), (0, Kp - K)))
    wp = jnp.pad(w, ((0, Kp - K), (0, Np - N)))
    bp = jnp.pad(b, (0, Np - N)).reshape(1, Np)
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((Mp, Np), x.dtype),
        grid=(Mp // TM, Np // TN, Kp // TK),
        in_specs=[pl.BlockSpec((TM, TK), lambda i, j, k: (i, k)),
                  pl.BlockSpec((TK, TN), lambda i, j, k: (k, j)),
                  pl.BlockSpec((1, TN), lambda i, j, k: (0, j))],
        out_specs=pl.BlockSpec((TM, TN), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((TM, TN), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
    )(xp, wp, bp)
    return out[:M, :N]
