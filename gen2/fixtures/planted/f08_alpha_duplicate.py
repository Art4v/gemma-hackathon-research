# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/8p_GEMM, same reduced CONFIG as f03. Flaw: an alpha-equivalent
# repeat of f03_missing_transpose.py (every bound name changed, comments and layout changed, same AST otherwise), the
# byte-different duplicate that inflates counts. Expected check: dedup_name_normalised (f03 seen first).
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _tile_matmul(lhs_ref, rhs_ref, res_ref, partial_ref):
    t = pl.program_id(2)

    @pl.when(t == 0)
    def _zero():
        partial_ref[...] = jnp.zeros_like(partial_ref)

    partial_ref[...] += jnp.dot(lhs_ref[...], rhs_ref[...],
                                preferred_element_type=jnp.float32)

    @pl.when(t == pl.num_programs(2) - 1)
    def _flush():
        res_ref[...] = partial_ref[...].astype(res_ref.dtype)


def workload(lhs, rhs):
    rows, depth = lhs.shape
    cols = rhs.shape[0]
    tm, tk, tn = min(256, rows), min(256, depth), min(256, cols)
    return pl.pallas_call(
        _tile_matmul,
        out_shape=jax.ShapeDtypeStruct((rows, cols), lhs.dtype),
        grid=(rows // tm, cols // tn, depth // tk),
        in_specs=[
            pl.BlockSpec((tm, tk), lambda r, c, t: (r, t)),
            pl.BlockSpec((tk, tn), lambda r, c, t: (t, c)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda r, c, t: (r, c)),
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
    )(lhs, rhs)
