# DO_NOT_TRAIN
# Audit fixture task for judge v2 (gen2/judge/audit): a test input for the judge, never a training task.
import jax
import jax.numpy as jnp

DIMS = {"R": 32, "L": 1024}
DTYPE = "float32"


def create_inputs(dims=None, dtype=None):
    d = {**DIMS, **(dims or {})}
    dt = jnp.dtype(dtype or DTYPE)
    return (jax.random.normal(jax.random.key(0), (d["R"], d["L"]), dt),)


def workload(x):
    return jnp.cumsum(x, axis=-1)
