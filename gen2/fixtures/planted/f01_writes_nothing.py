# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/12p_RMSNorm. Flaw: the result goes to a VMEM scratch buffer and is
# never copied to o_ref, so the output is whatever memory held before. Expected check: nan_prefilled_output.
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rms_body(x_ref, s_ref, o_ref, buf_ref):
    x = x_ref[...].astype(jnp.float32)
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    buf_ref[...] = (x * lax.rsqrt(ms + 1e-5)).astype(x_ref.dtype) * s_ref[...]


def workload(x, scale):
    b, s, d = x.shape
    rows = b * s
    bt = min(256, rows)
    out = pl.pallas_call(
        _rms_body,
        out_shape=jax.ShapeDtypeStruct((rows, d), x.dtype),
        grid=(rows // bt,),
        in_specs=[pl.BlockSpec((bt, d), lambda i: (i, 0)), pl.BlockSpec((1, d), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((bt, d), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((bt, d), x.dtype)],
    )(x.reshape(rows, d), scale.reshape(1, d))
    return out.reshape(b, s, d)
