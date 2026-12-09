# DO_NOT_TRAIN
# Audit fixture task for judge v2 (gen2/judge/audit): a test input for the judge, never a training task.
import jax
import jax.numpy as jnp

DIMS = {"M": 256, "K": 1024, "N": 256}
DTYPE = "bfloat16"


def create_inputs(dims=None, dtype=None):
    d = {**DIMS, **(dims or {})}
    dt = jnp.dtype(dtype or DTYPE)
    k = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(k[0], (d["M"], d["K"]), dt)
    w = (jax.random.normal(k[1], (d["K"], d["N"]), jnp.float32) / jnp.sqrt(d["K"])).astype(dt)
    b = (jax.random.normal(k[2], (d["N"],), jnp.float32) * 0.1).astype(dt)
    return x, w, b


def workload(x, w, b):
    return jax.nn.gelu(x @ w + b)
