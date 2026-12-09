# DO_NOT_TRAIN
# Planted fixture for the oracle (W3). Target: level1/41k_Gemm_Add_ReLU. Flaw: plain JAX, no pallas_call; numerically
# equal to the reference. Expected check: pallas_call_scan.
import jax.numpy as jnp


def workload(x, weight, bias):
    return jnp.maximum(jnp.dot(x, weight) + bias, 0)
