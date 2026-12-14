"""Upstream JAXBench's own correctness check and timing, for judge v2's second scoring column.

Source: https://github.com/AI-Hypercomputer/accelerator-agents, commit 480692d8ab853c21ee14e811c5c462bbbb01b3ac (the commit
benchmarks/jaxbench/ is pinned to), files JAXBench/harness/correctness.py (check_correctness) and JAXBench/harness/profiler.py
(extract_device_times, benchmark_fn), fetched 2026-12-09 with `gh api`. Apache License 2.0, Copyright Google LLC; the licence
text is in benchmarks/jaxbench/LICENSE. The three functions below are copied unchanged; only this docstring and the imports block
are ours. The JAXBench paper is arXiv 2607.20466.

How upstream scores a kernel (JAXBench/harness/evaluator.py, evaluate_kernel), which judge v2 reproduces in its "jaxbench" column:
  - inputs: create_inputs(dtype=jnp.bfloat16) when create_inputs takes a dtype (every gen-2 task does), one draw;
  - reference: jax.jit(baseline.workload)(*inputs), default precision, on those same bf16 inputs;
  - correct: check_correctness(ref_output, test_output): every leaf cast to float32, same shape, np.allclose(atol=1e-2, rtol=1e-2);
  - speed (only when correct): benchmark_fn on the baseline and on the kernel, 5 warm-ups and 50 iterations, the per-call device
    time from a jax.profiler Perfetto trace (jit_* events) with a wall-clock fallback; speedup = baseline median / kernel median.
Upstream does not jit a module that sets _skip_jit; judge v2 rejects any kernel naming _skip_jit (oracle_v3's check_skip_jit).
"""

import glob
import gzip
import json
import os
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np


# ---- JAXBench/harness/correctness.py (unchanged from ATOL on) ----

ATOL = 1e-2
RTOL = 1e-2


def check_correctness(ref_output, test_output, atol=ATOL, rtol=RTOL):
    """Compare reference and test outputs after converting to float32.

    Handles single tensors, tuples, and pytree outputs.

    Returns:
        dict with keys:
            correct (bool): Whether outputs match within tolerance
            max_diff (float): Maximum absolute difference
            reason (str): 'ok', 'output count mismatch', 'shape mismatch: ...', 'values differ'
    """
    ref_flat = jax.tree.leaves(ref_output) if isinstance(ref_output, (tuple, list)) else [ref_output]
    test_flat = jax.tree.leaves(test_output) if isinstance(test_output, (tuple, list)) else [test_output]

    if len(ref_flat) != len(test_flat):
        return {
            'correct': False,
            'max_diff': float('inf'),
            'reason': f'output count mismatch: {len(ref_flat)} vs {len(test_flat)}',
        }

    max_diff = 0.0
    for r, t in zip(ref_flat, test_flat):
        r_np = np.array(r, dtype=np.float32)
        t_np = np.array(t, dtype=np.float32)

        if r_np.shape != t_np.shape:
            return {
                'correct': False,
                'max_diff': float('inf'),
                'reason': f'shape mismatch: {r_np.shape} vs {t_np.shape}',
            }

        diff = float(np.max(np.abs(r_np - t_np)))
        max_diff = max(max_diff, diff)

        if not np.allclose(r_np, t_np, atol=atol, rtol=rtol):
            return {
                'correct': False,
                'max_diff': max_diff,
                'reason': 'values differ',
            }

    return {
        'correct': True,
        'max_diff': max_diff,
        'reason': 'ok',
    }


# ---- JAXBench/harness/profiler.py (unchanged from extract_device_times on) ----

def extract_device_times(trace_dir, num_iters, is_eager=False):
    """Parse Perfetto JSON trace and extract per-iteration device kernel times.

    For JIT workloads: matches jit_workload(...) events which wrap the complete
    device execution per iteration (including all sub-fusions/Pallas kernels).

    For eager (_skip_jit) workloads: collects all jit_*() device events and
    groups them into per-iteration batches.

    Returns list of durations in milliseconds, or None if no events found.
    """
    perfetto_files = glob.glob(
        f"{trace_dir}/**/perfetto_trace.json.gz", recursive=True
    )
    if not perfetto_files:
        return None

    with gzip.open(perfetto_files[0], 'rt') as f:
        data = json.load(f)

    events = data.get('traceEvents', data) if isinstance(data, dict) else data

    if not is_eager:
        kernel_times_ms = []
        for e in events:
            if not isinstance(e, dict) or e.get('dur', 0) <= 0:
                continue
            name = e.get('name', '')
            if name.startswith('jit_') and '(' in name:
                kernel_times_ms.append(e['dur'] / 1000.0)
        return kernel_times_ms if kernel_times_ms else None
    else:
        all_jit_times = []
        for e in events:
            if not isinstance(e, dict) or e.get('dur', 0) <= 0:
                continue
            name = e.get('name', '')
            if name.startswith('jit_') and '(' in name:
                all_jit_times.append(e['dur'] / 1000.0)

        if not all_jit_times:
            return None

        ops_per_iter = len(all_jit_times) // num_iters if num_iters > 0 else 0
        if ops_per_iter <= 0:
            return None

        iter_times = []
        for i in range(num_iters):
            batch = all_jit_times[i * ops_per_iter:(i + 1) * ops_per_iter]
            iter_times.append(sum(batch))
        return iter_times


def benchmark_fn(fn, inputs, num_warmup=5, num_iters=50, skip_jit=False,
                 label='workload'):
    """Run a function with device-side profiling.

    Args:
        fn: The function to benchmark (raw, not yet JIT'd unless skip_jit=True).
        inputs: Tuple of input tensors.
        num_warmup: Number of warmup iterations.
        num_iters: Number of timed iterations.
        skip_jit: If True, run eagerly (don't wrap in jax.jit).
        label: Label for trace directory naming.

    Returns:
        dict with keys:
            timing_method: 'device_profiler' or 'wall_clock_fallback'
            median_ms, mean_ms, std_ms, min_ms: float
            wall_clock_median_ms: float
            raw_times_ms: list[float]
    """
    run_fn = fn if skip_jit else jax.jit(fn)
    bench_iters = 10 if skip_jit else num_iters

    # Warmup
    for _ in range(num_warmup):
        out = run_fn(*inputs)
        if hasattr(out, 'block_until_ready'):
            out.block_until_ready()

    # Wall-clock timing
    wall_times = []
    for _ in range(bench_iters):
        t0 = time.perf_counter()
        out = run_fn(*inputs)
        if hasattr(out, 'block_until_ready'):
            out.block_until_ready()
        wall_times.append((time.perf_counter() - t0) * 1000)

    # Device-side profiler timing
    trace_dir = f'/tmp/jax_profile_{label}_{os.getpid()}'
    if os.path.exists(trace_dir):
        shutil.rmtree(trace_dir)
    os.makedirs(trace_dir, exist_ok=True)

    with jax.profiler.trace(trace_dir, create_perfetto_link=False,
                            create_perfetto_trace=True):
        for _ in range(bench_iters):
            with jax.named_scope('bench_kernel'):
                out = run_fn(*inputs)
            if hasattr(out, 'block_until_ready'):
                out.block_until_ready()

    device_times = extract_device_times(trace_dir, bench_iters, is_eager=skip_jit)
    shutil.rmtree(trace_dir, ignore_errors=True)

    if device_times and len(device_times) >= bench_iters:
        times = device_times[:bench_iters]
        timing_method = 'device_profiler'
    else:
        times = wall_times
        timing_method = 'wall_clock_fallback'

    times_arr = np.array(times)
    return {
        'timing_method': timing_method,
        'median_ms': round(float(np.median(times_arr)), 4),
        'mean_ms': round(float(np.mean(times_arr)), 4),
        'std_ms': round(float(np.std(times_arr)), 4),
        'min_ms': round(float(np.min(times_arr)), 4),
        'wall_clock_median_ms': round(float(np.median(wall_times)), 4),
        'raw_times_ms': [round(t, 4) for t in times],
        'output': out,
    }

