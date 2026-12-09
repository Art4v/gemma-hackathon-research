# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/36k_Matmul_Sigmoid_Sum. Flaw: the row sum over the N grid axis
# assigns each tile's partial sum to the output block instead of adding it, so only the last of N / 256 tiles counts.
# Expected check: numerics_upstream_rule.
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _sum_body(x_ref, w_ref, b_ref, o_ref):
    h = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32) + b_ref[...].astype(jnp.float32)
    o_ref[...] = jnp.sum(jax.nn.sigmoid(h), axis=1, keepdims=True).astype(o_ref.dtype)


def workload(x, weight, bias):
    m, k = x.shape
    n = weight.shape[1]
    bm, bn = min(128, m), min(256, n)
    return pl.pallas_call(
        _sum_body,
        out_shape=jax.ShapeDtypeStruct((m, 1), x.dtype),
        grid=(m // bm, n // bn),
        in_specs=[
            pl.BlockSpec((bm, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, bn), lambda i, j: (0, j)),
            pl.BlockSpec((1, bn), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((bm, 1), lambda i, j: (i, 0)),
    )(x, weight, bias.reshape(1, n))
