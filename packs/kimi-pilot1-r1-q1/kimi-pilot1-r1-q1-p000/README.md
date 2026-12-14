# judge v2 TPU pack kimi-pilot1-r1-q1-p000 (round kimi-pilot1-r1-q1)

1 candidates, judge_sha 8da096ef3065, 1 shard(s). Self-contained: nothing outside this folder is read.

## Run (on a TPU v6e VM, as a user with no sudo and the metadata server blocked; on-demand only, post on #5 first)

    bash run.sh            # or: bash run.sh --cpu-smoke   (CPU, interpret mode, small sizes: plumbing only)

run.sh refuses to start if any file differs from MANIFEST.json, if the interpreter lives under /home or /root (the sandbox hides
them: put the venv under /opt and set PYTHON), if `judge/judge_v2.py sandbox-selfcheck` fails (Linux: bubblewrap, plus the
child's seccomp exec filter; every probe must be blocked), or if the VM
security checks fail (v1's: metadata token reachable, passwordless sudo, container socket, admin group). It pins jax[tpu]==0.10.2,
sets libtpu's TPU_* variables for a v6e-1 (TPU_SKIP_MDS_QUERY, TPU_ACCELERATOR_TYPE, ...; set them yourself for other
shapes), then judge/crashloop_v2.py runs the shards, restarts a shard in a fresh process after a core halt, runs suspects alone, and
collects. It is resumable: rerun after any stop.

## Expected outputs (return all of them on branch oracle-results/gen2-kimi-pilot1-r1-q1)

- `verdicts/kimi-pilot1-r1-q1-p000.jsonl`: one TPU verdict row per candidate (the rows the Kimi runner's adapter reads).
- `final/kimi-pilot1-r1-q1-p000.jsonl`: CPU and TPU rows combined (when cpu_rows.jsonl is present).
- `summary.json`: validity against MANIFEST.json, verdict counts, speedups.
- `shards/`, `logs/`, `crashloop.json`, `logs_sandbox_selfcheck.json`: raw rows and logs.

Row fields: judge/judge_v2.py's docstring.
