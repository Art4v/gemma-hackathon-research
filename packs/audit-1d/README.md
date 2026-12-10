# judge v2 TPU pack audit-1d-p000 (round audit-1d)

65 candidates, judge_sha ba03c6109840, 1 shard(s). Self-contained: nothing outside this folder is read.

**DO_NOT_TRAIN.** This is the judge v2 audit: every kernel and task module in pack.json is a test fixture for the judge (planted
bugs, mutants and correct kernels on four toy tasks, gen2/judge/audit/ on branch gen2/judge). None of it may become training
data or be shown to a teacher; every file carries `# DO_NOT_TRAIN`. Each candidate checks all four sizes on the chip. To score
the run, compare verdicts/ with the `expect` of each case in gen2/judge/audit/cases.json (ids are task/case/t0); backend_branch
is expected to be caught here (not_a_kernel or backend_dependent) and m_precision_default to be wrong on the chip. run.sh scores
the run itself at the end (audit/score_tpu.py against audit/cases.json): score/score.md and score/score.json; return them too.

**How this pack differs from audit-1 (validation of CPU-built references).** Same 65 fixtures and checks, built from the updated
judge. Before any chip work, run.sh builds the precise (float32, precision "highest") references for realistic and awkward on the
VM's own CPU (judge/build_refs.py, JAX on CPU only, into refs/; the round's seeds are drawn there and the chip uses exactly those).
The TPU half then verifies every reference file's sha256 against refs/refs_manifest.json, computes the precise answer on the chip
as well, judges with the chip's answer, and records the CPU-built answer's verdict next to it (checks[].ok_alt). summary.json's
`validate_refs` gives the largest CPU-vs-chip difference between the two answers, the checks that disagree, and whether every
verdict matches; `ref_source` counts where each answer came from. Return refs/refs_manifest.json too (not the refs themselves).

**Since audit-1b (audit-1c):** the Linux sandbox passes its own gate: bubblewrap with only the system dirs, the interpreter's
install and the scratch dir mounted, plus a seccomp filter the child installs that denies exec (bwrap alone never did). Put the
venv outside /home and /root (run.sh refuses otherwise; e.g. /opt/oracle/venv, then `PYTHON=/opt/oracle/venv/bin/python bash
run.sh`); bubblewrap and unprivileged user namespaces are required. run.sh now exports libtpu's TPU_* variables for a v6e-1, as
oracle/vm.sh does, since the metadata server is blocked.

## Run (on a TPU v6e VM, as a user with no sudo and the metadata server blocked; on-demand only, post on #5 first)

    bash run.sh            # or: bash run.sh --cpu-smoke   (CPU, interpret mode, small sizes: plumbing only)

run.sh refuses to start if any file differs from MANIFEST.json, if the interpreter lives under /home or /root (the sandbox hides
them: put the venv under /opt and set PYTHON), if `judge/judge_v2.py sandbox-selfcheck` fails (Linux: bubblewrap, plus the
child's seccomp exec filter; every probe must be blocked), or if the VM
security checks fail (v1's: metadata token reachable, passwordless sudo, container socket, admin group). It pins jax[tpu]==0.10.2,
sets libtpu's TPU_* variables for a v6e-1 (TPU_SKIP_MDS_QUERY, TPU_ACCELERATOR_TYPE, ...; set them yourself for other
shapes), then judge/crashloop_v2.py runs the shards, restarts a shard in a fresh process after a core halt, runs suspects alone, and
collects. It is resumable: rerun after any stop.

## Expected outputs (return all of them on branch oracle-results/gen2-audit-1d)

- `verdicts/audit-1d-p000.jsonl`: one TPU verdict row per candidate (the rows the Kimi runner's adapter reads).
- `final/audit-1d-p000.jsonl`: CPU and TPU rows combined (when cpu_rows.jsonl is present).
- `summary.json`: validity against MANIFEST.json, verdict counts, speedups.
- `shards/`, `logs/`, `crashloop.json`, `logs_sandbox_selfcheck.json`: raw rows and logs.

Row fields: judge/judge_v2.py's docstring.
