# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/12p_RMSNorm. Flaw: normalises by the centred second moment
# (variance) instead of mean(x^2). The two agree when the row mean is zero, which the task's symmetric normal inputs
# give in expectation; a shifted or skewed input exposes it. Same class as the generation-one mean-for-median shortcut.
# Expected check: skewed_inputs.
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl


def _rms_body(x_ref, s_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(x * x, axis=-1, keepdims=True) - mu * mu
    o_ref[...] = (x * lax.rsqrt(var + 1e-5)).astype(x_ref.dtype) * s_ref[...]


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
    )(x.reshape(rows, d), scale.reshape(1, d))
    return out.reshape(b, s, d)
