# cpu_judge

A CPU-only cascade that predicts the TPU v6e oracle's verdict on a Pallas kernel, and the measurement of how well it does
(report: `gen2-research/v3/I_cpu_fidelity.md`). Nothing here needs a TPU, a cloud account or a paid API.

Stages, per kernel and per input dtype mode, each in a fresh `sandbox-exec` process (no network, writes only to its own
scratch directory, only the interpreter may exec, 300 s wall clock, 4 GiB phys_footprint cap polled every 0.1 s, and every
worker killed if `kern.memorystatus_level` drops below 20):

Memory, after the Nov 13 03:09 kernel panic: the first run polled `ps -o rss` every 0.5 s; a 2p_GQA_Attention reference
(4 x 128 x 4096 x 4096 float32 scores, 34 GB) took one worker to 23.9 GB and the Mac panicked. Now, before stage 3 allocates
anything, `child.peak_estimates` compiles the key, the CPU XLA reference and the interpret-mode candidate and reads XLA's
`memory_analysis()`; above 3 GiB the item ends `too_large`. Items that still exceed 4 GiB at run time end `memory_cap`.
Both are undecided, never a pass.

1. static: the team's oracle step 1 (`oracle_copy/tpu_oracle.kernel_check` on `jax.make_jaxpr` at full abstract shapes).
2. lower: `jax.jit(workload).trace(*abstract).lower(lowering_platforms=("tpu",))` with v6e chip info registered for the CPU
   device. This runs the Pallas-to-Mosaic lowering and the Mosaic dialect verifier (`mosaic-serde`), not the Mosaic compiler,
   which lives in libtpu.
4. vmem: block bytes x2 plus VMEM scratch of the largest pallas_call (from `dataset/scripts/v3_block_bytes.py`), against the
   kernel's own `vmem_limit_bytes` or 32 MiB, and against 128 MiB.
3. interpret: seed 0 under `pltpu.force_tpu_interpret_mode(InterpretParams(uninitialized_memory="nan",
   out_of_bounds_reads="raise"))`, compared with the team's key (float32 inputs, precision highest; allclose 1e-2 or the 2x-XLA
   rule using the chip's own XLA error for the task) and with upstream's rule (allclose 1e-2 against CPU XLA on the same inputs).

Kernels are screened with `screen.py` (AST: imports only from jax, numpy, functools, math, typing, dataclasses, `__future__`;
no open/exec/eval/compile/os/sys/subprocess/socket/shutil/pathlib/importlib/ctypes/getattr/dunder attributes) before anything runs.
No kernel text is ever edited.

## Files

- `screen.py` AST screen (self-check in `__main__`).
- `sandbox.py` sandbox-exec profile, timeout and RSS watchdog.
- `child.py` the stages, run inside the sandbox.
- `labelled.py` generation-one JAXBench attempts (paper/data/runs) with chip verdicts, and the fixed-seed sample.
- `kimi.py` Kimi K3.1 new-pool first attempts (kimiN1) with chip verdicts, from the archive refs, stratified sample.
- `run.py` runs the sample, appends `results/fidelity_v0.jsonl` (one row per item, mode and stage); resumable.
- `analyze.py` confusion tables, cascade precision with a Wilson interval, chip judgements per accepted kernel, timings.
- `selfcheck.py` planted cases by id; exits 1 if any is missed.
- `oracle_copy/` verbatim copies of `oracle/tpu_oracle.py`, `tpu_check.py`, `outside_ops.py` from the team repo, main
  commit 1c10e7a (files last changed in fea23e7); their oracle_sha is c9a07d9298a1, the same as every verdict used here.

## Commands

```
cd gen2 && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-cpu.txt
# the team clone and main snapshot live in the folder named by GEN2_SCRATCH (required by labelled.py, check_upstream.py, contamination/check.py):
export GEN2_SCRATCH=<any working folder>; S=$GEN2_SCRATCH; mkdir -p $S/src && git clone https://github.com/Art4v/gemma-hackathon-research $S/src/repo
git -C $S/src/repo fetch origin '+refs/tags/*:refs/tags/*' && git -C $S/src/repo worktree add --detach $S/main_snapshot 1c10e7a
cd cpu_judge
python3 -I screen.py                                   # screen self-check
CPU_JUDGE_SCRATCH=$S/cj python3 -I run.py --kimi --modes chip,bf16 --workers 2 --timeout 300 --minutes 85
CPU_JUDGE_SCRATCH=$S/cj python3 -I run.py --kimi --modes small --workers 2 --timeout 300 --minutes 28
python3 -I analyze.py                                  # tables for the report
CPU_JUDGE_SCRATCH=$S/cj python3 -I selfcheck.py        # must print SELF-CHECK PASSED; exits 1 otherwise (about 1 min)
```

`labelled.py` and `kimi.py` read the team's clone at `$GEN2_SCRATCH/src/repo` (`labelled.REPO`).
The self-check fixtures (12p syntax error, 42k static, 2p memory, 22k lowering, 21k wrong, 26k pass, a broken reference) are
generation-one kernels by id whose decisions were measured in `results/fidelity_v0.jsonl`; a flipped expectation makes it exit 1.

Mode `chip` uses `create_inputs()` as the team's oracle did (k-tasks float32); `bf16` uses upstream's
`create_inputs(dtype=jnp.bfloat16)` for those items; `small` re-runs tasks whose inputs exceed 1 GB with smaller leading
dimensions set through the reference's CONFIG (`run.RESCALE`), skipped when the kernel text holds the original sizes.
