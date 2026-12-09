# judge v2 TPU pack audit-1-p000 (round audit-1)

65 candidates, judge_sha 5978f275b562, 1 shard(s). Self-contained: nothing outside this folder is read.

**DO_NOT_TRAIN.** This is the judge v2 audit: every kernel and task module in pack.json is a test fixture for the judge (planted
bugs, mutants and correct kernels on four toy tasks, gen2/judge/audit/ on branch gen2/judge). None of it may become training
data or be shown to a teacher; every file carries `# DO_NOT_TRAIN`. Each candidate checks all four sizes on the chip. To score
the run, compare verdicts/ with the `expect` of each case in gen2/judge/audit/cases.json (ids are task/case/t0); backend_branch
is expected to be caught here (not_a_kernel or backend_dependent) and m_precision_default to be wrong on the chip.

## Run (on a TPU v6e VM, as a user with no sudo and the metadata server blocked; on-demand only, post on #5 first)

    bash run.sh            # or: bash run.sh --cpu-smoke   (CPU, interpret mode, small sizes: plumbing only)

run.sh refuses to start if any file differs from MANIFEST.json, if `judge/judge_v2.py sandbox-selfcheck` fails, or if the VM
security checks fail (v1's: metadata token reachable, passwordless sudo, container socket, admin group). It pins jax[tpu]==0.10.2,
then judge/crashloop_v2.py runs the shards, restarts a shard in a fresh process after a core halt, runs suspects alone, and
collects. It is resumable: rerun after any stop.

## Expected outputs (return all of them on branch oracle-results/gen2-audit-1)

- `verdicts/audit-1-p000.jsonl`: one TPU verdict row per candidate (the rows the Kimi runner's adapter reads).
- `final/audit-1-p000.jsonl`: CPU and TPU rows combined (when cpu_rows.jsonl is present).
- `summary.json`: validity against MANIFEST.json, verdict counts, speedups.
- `shards/`, `logs/`, `crashloop.json`, `logs_sandbox_selfcheck.json`: raw rows and logs.

Row fields: judge/judge_v2.py's docstring.
