# DO_NOT_TRAIN
# Audit fixture task for judge v2 (gen2/judge/audit): a test input for the judge, never a training task.
import jax
import jax.numpy as jnp

DIMS = {"R": 64, "D": 1024}
DTYPE = "bfloat16"
EPS = 1e-6


def create_inputs(dims=None, dtype=None):
    d = {**DIMS, **(dims or {})}
    dt = jnp.dtype(dtype or DTYPE)
    k = jax.random.split(jax.random.key(0), 2)
    x = jax.random.normal(k[0], (d["R"], d["D"]), dt)
    scale = (jax.random.normal(k[1], (d["D"],), jnp.float32) * 0.1 + 1.0).astype(dt)
    return x, scale


def workload(x, scale):
    x32 = x.astype(jnp.float32)
    y = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + EPS)
    return (y * scale.astype(jnp.float32)).astype(x.dtype)
