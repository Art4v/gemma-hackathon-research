# DO_NOT_TRAIN
# Audit fixture task for judge v2 (gen2/judge/audit): a test input for the judge, never a training task.
import jax
import jax.numpy as jnp

DIMS = {"R": 64, "C": 512}
DTYPE = "bfloat16"


def create_inputs(dims=None, dtype=None):
    d = {**DIMS, **(dims or {})}
    dt = jnp.dtype(dtype or DTYPE)
    return (jax.random.normal(jax.random.key(0), (d["R"], d["C"]), dt),)


def workload(x):
    return jax.nn.softmax(x, axis=-1)
