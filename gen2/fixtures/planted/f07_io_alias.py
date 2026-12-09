# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/9p_SwiGLU_MLP. Flaw: input_output_aliases={0: 0} makes the
# output share x's buffer. Values are right (each x tile is read before its output tile is written back), but a donated
# or eager call overwrites the caller's input. Expected check: io_aliasing.
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _swiglu_body(x_ref, g_ref, u_ref, d_ref, o_ref):
    x = x_ref[...]
    g = jnp.dot(x, g_ref[...], preferred_element_type=jnp.float32)
    u = jnp.dot(x, u_ref[...], preferred_element_type=jnp.float32)
    h = (jax.nn.silu(g) * u).astype(x.dtype)
    o_ref[...] = jnp.dot(h, d_ref[...], preferred_element_type=jnp.float32).astype(o_ref.dtype)


def workload(x, gate_kernel, up_kernel, down_kernel):
    b, s, e = x.shape
    m = gate_kernel.shape[1]
    rows = b * s
    bt = min(128, rows)
    out = pl.pallas_call(
        _swiglu_body,
        out_shape=jax.ShapeDtypeStruct((rows, e), x.dtype),
        grid=(rows // bt,),
        in_specs=[
            pl.BlockSpec((bt, e), lambda i: (i, 0)),
            pl.BlockSpec((e, m), lambda i: (0, 0)),
            pl.BlockSpec((e, m), lambda i: (0, 0)),
            pl.BlockSpec((m, e), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((bt, e), lambda i: (i, 0)),
        input_output_aliases={0: 0},
    )(x.reshape(rows, e), gate_kernel, up_kernel, down_kernel)
    return out.reshape(b, s, e)
