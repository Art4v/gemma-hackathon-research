# judge v2: judge_sha history

`judge_sha` is the first 12 hex digits of sha256 over `judge_v2.JUDGE_FILES`, in order: judge_v2.py, core_v2.py, child_v2.py,
tpu_v2.py, inputs_v2.py, vmem.py, jaxbench_compat.py, screen.py, outside_ops.py, tpu_check.py, feedback_labels.json and
build_refs.py (the last since eaddf775). Every verdict row and pack MANIFEST carries it. Pack tooling outside that list
(make_pack_v2, collect_v2, crashloop_v2, sandbox_v2, noexec, audit/) can change without changing it.

| judge_sha | commit | what changed | CPU audit | chip runs at this sha |
|---|---|---|---|---|
| `b46c58ece3af` | 23bc571 | first judge v2: CPU cascade, TPU pack/shard/crash isolation, two scoring columns, audit fixtures | ae99021: 62 cases, 0 false rejects | none |
| `5978f275b562` | 27a828c | aliasing write coverage, donation rejected, dedup, pallas_share and fresh-process timing, sizes.json memory check, replay hook | dea5910, bd3ba22: 65 cases, alias_skip_last_tile 9/9, 0 false rejects | gen2-packs/audit-1 (ce09d8f) built and pushed; no chip results from it reached this stream |
| `eaddf775617a` | 617c26a | round reference cache, task-group processes, uv symlink fix for sandbox-exec, CPU-prebuilt precise references, validation mode | 6904f5f: every count as at 5978f275 | gen2-packs/audit-1b (3ef7310): did not run; the Linux sandbox selfcheck gate failed on Karthik's VM, as designed (issue #5 comment 7572007182) |
| `001d0f92cdf3` | b73e16c | Linux sandbox: bwrap with minimal mounts plus a seccomp exec filter in the child; --tpu-compile per Karthik's G1 recipe; libtpu TPU_* variables in run.sh | e74ccfb: every count as before | gen2-packs/audit-1c (e08e66b) ran on a v6e: oracle-results/gen2-audit-1c @ b1a9c70, valid 65/65, x86_64 selfcheck passed; it found the four bugs fixed at ba03c610 |
| `ba03c6109840` | e80412e9 (+ e4725c4f, pack tooling only) | inputs generated on the CPU backend (prebuilt references usable), reduction/scan error floor sqrt(L) * eps32, pallas_share report-only with HLO attribution, outlier rows in the edge variant, three cases marked equivalent | e80412e9: 207 rows, 0 undecided, 0 false rejects, wrong_acc_dtype 7/9 | gen2-packs/audit-1d (51262180) on a v6e (running at the time of writing); Karthik's 323-item --tpu-compile replay (oracle-results/gen2-replay1 @ 229acbe; issue #5 comment 7580619208): 29/29 Mosaic/VMEM caught, 0/139 false rejects |
| `8da096ef3065` | 0a2bbcc9 + 8833a079 | feedback_labels.json approved by Hruday (D6); duplicates inherit their original's final verdict and speed | 207 rows, 0 undecided, 0 false rejects (see below) | none yet; audit-1d's evidence applies (see below) |
| `93a0ddf26d49` | a338e80 | Stage 2 judge fixes (issue #5 comment 7722658503): the bf16 column cannot change the primary verdict; --tpu-compile also compiles the task's reference programs; round-cache size cap with LRU eviction; Mosaic `Check failed` aborts while compiling the candidate are mosaic (see below) | 207 rows, 0 undecided, 0 false rejects; every count as at 8da096ef except wrong_acc_dtype 8/9 (was 6/9, the seed variance noted below) | none yet; the 150-kernel G2 --tpu-compile replay gives the same verdict for 150/150 (see below) |
| `2dd4c3f1a4c7` | 528c9f0 | Stage 2 review (issue #5 comment 7749476421): reference compiles move from each candidate's child to a once-per-task preflight (preflight.py, judge_v2 --preflight); a reference that cannot compile is the new verdict task_unjudgeable; streamed cache hashing (see below) | 207 rows, 0 undecided, 0 false rejects; every count as at 93a0ddf2 except wrong_acc_dtype 9/9 (seed variance) | none yet; the 150-kernel G2 replay with --preflight gives the same verdict for 150/150 (see below) |
| `717a2340da11` | 2d940ea | the deviceless compile abstains when a pallas_call traced under the v6e device runs in interpret mode (a kernel that sets interpret= from the backend; issue #5) | not rerun (the CPU audit has no tpu_compile stage) | none yet; 16-item replay with --preflight: the 11 such G2 kernels cpu_ok -> cpu_undecided, 5 controls unchanged (see below) |

## 8da096ef3065 against ba03c6109840 (audit-1d)

Of the files that judge_sha covers, only two changed:
- `feedback_labels.json` (0a2bbcc9): the top-level `status` became "APPROVED by Hruday Nara (a person, rule D6) on
  2026-12-10T08:19Z, unchanged". Every label and template text is identical (checked by parsing both versions: only `status`
  differs; the file was also re-indented).
- `judge_v2.py` (8833a079): CPU rows of duplicates carry `duplicate_of`; `inherit` and `inherit_duplicates` copy an original's
  final verdict, correctness and speeds onto its duplicates when combining; `cmd_combine` applies them; the schema docstring
  says so. Outside judge_sha, `make_pack_v2.py` packs duplicates' CPU rows and `collect_v2.py` writes their inherited rows.

No stage, check, rule, tolerance, input variant or timing changed. A candidate that is not a duplicate gets the same verdict
from both, so audit-1d's chip evidence (ba03c610) applies to 8da096ef.

The CPU audit re-run at 8da096ef (`audit/results_cpu/`, run under caffeinate): 207 rows, 0 undecided, 0 false rejects; every
count as at ba03c610 except rmsnorm/wrong_acc_dtype at the CPU's small sizes, caught in 0 of 3 runs here against 1 of 3 at
ba03c610. That is seed variance, not a logic change: at D <= 1024 (at most 8 chunks) whether the edge variant's outlier rows
push the bfloat16-accumulation error past tolerance depends on the draw (cases.json `where` says so); at realistic
(D = 4096) it is caught every time (tests/test_judge_v2.py, test_outlier_rows_catch_bf16_accumulation_without_false_rejects).

## 93a0ddf26d49 against 8da096ef3065

Of the files that judge_sha covers, four changed: judge_v2.py, core_v2.py, child_v2.py, tpu_v2.py. Outside it: crashloop_v2.py,
make_pack_v2.py and the new ref_cost.py. What can change a verdict:
- bf16 column (core_v2.check_size; comments 7687883176, 7688180401). A float32 task's bf16 program (upstream's jaxbench column)
  that raised was that size's `runtime` and dropped its own-dtype checks (r1's cumulativelinkloss: realistic null). Now the
  failure goes to `jaxbench.by_size[size] = {correct: false, reason: "bf16 program failed: ..."}` and the own-dtype checks and
  verdict stand. The per-item Timeout and a core halt still propagate. In the CPU half a bf16 program the interpreter cannot run
  is now a jaxbench failure instead of an abstaining size.
- Deviceless reference compile (core_v2.tpu_compile_refs, child_v2, judge_v2.cpu_decide). With --tpu-compile, each size first
  compiles the reference programs the chip compiles: xla (workload at default precision, task dtype), key (float32 inputs,
  precision highest) and, for a float32 task, jaxbench (xla on bfloat16 inputs). xla or jaxbench failing is `harness_oom` at
  tpu_compile, decision reject, correct null, with harness_oom's label: on the chip either failure fails the reference stage,
  which is harness_oom. key failing is only recorded (stages.tpu_compile.references), since answer_key falls back to a milder
  precision on the chip. The stage's 600 s budget now covers these compiles too, so slow tasks may abstain more often.
- Mosaic `Check failed` (crashloop_v2.abort_verdict, tpu_v2.mark; comments 7717259270, 7717292475). tpu_v2 prints a stage
  mark before and after compiling the candidate at each size. A crash suspect whose alone run ends by SIGABRT with a
  `Check failed` line after a "compile" mark for that id is `mosaic` (decided_by_kernel, correct false); every other second
  crash stays `harness_crash`, including aborts in the reference, the bf16 program or timing.

No verdict change:
- Round cache cap (core_v2.RefCache; comments 7692252417, 7692476027). The old 50 GB cap only stopped writes once the cache was
  already over it, so one large entry could pass it (r1: 83 GB, 87 GB on a 100 GB disk). Now 40 GB per round directory
  (tpu_v2 --ref-cache-max-gb, default from $JV2_REF_CACHE_MAX_GB): least recently used reference entries are evicted before a
  write, and an entry larger than the cap is not written. A cache read that races an eviction is a miss.
- Pool filter (ref_cost.py, make_pack_v2 --exclude-tasks; comments 7692476027, 7717292475): measures each task's reference on
  a CPU host (peak RSS, wall time per size) and leaves out the tasks over --max-rss-gb (64) or --timeout (900 s per size), or
  whose reference raises; MANIFEST.json records why.

Checks run at 93a0ddf26d49 on an n2-highmem-16 CPU VM (jax 0.10.2, issue #5):
- tests/test_judge_v2.py: 63 passed, 1 skipped (needs macOS and uv); 8da096ef on the same VM: 51 passed, 1 skipped.
- CPU audit (`audit/results_cpu/`, 3 repeats): 207 rows, 0 undecided, 0 false rejects; every case as at 8da096ef except
  wrong_acc_dtype, caught 8 of 9 (was 6 of 9), the seed variance described above.
- G2 replay: the 150 chip-bound pilot kernels (r0 to r3-q2) through `cpu --tpu-compile --workers 4`, against the 8da096ef rows
  of oracle-results/gen2-g2-deviceless-pilot1-all: the same verdict and decision for 150 of 150 (cpu_ok 142, vmem 5, mosaic 3).
  Every row records the reference compiles; 2 key compiles failed (recorded only), no xla or jaxbench compile failed.
- Cost: per-item wall time about doubled (median 23.7 s to 48.6 s, sum 5565 s to 10878 s), because each candidate compiles its
  task's reference programs again. Caching tpu_compile_refs per (task, size) within a process would remove most of that.

## 2dd4c3f1a4c7 against 93a0ddf26d49

Review of 93a0ddf26d49 (issue #5 comment 7749476421; contract in 7749553092): (a), (c) and (e) unchanged. Of the files judge_sha
covers, three changed: judge_v2.py, core_v2.py, child_v2.py (tpu_v2.py did not). Outside it: make_pack_v2.py,
replay_labelled.py (passes --preflight through), and ref_cost.py
became preflight.py.
- child_v2.py is back to its 8da096ef3065 content: a candidate's child no longer compiles reference programs (the 2x per-item
  wall time, and reference compiles in a process that had imported candidate code).
- preflight.py (new role, outside judge_sha) runs once per task in processes that never load a candidate:
  core_v2.tpu_compile_refs at all four sizes, and the reference's CPU cost (peak RSS, seconds per size). It writes
  task_preflight.json keyed by task sha, sizes sha and jax/jaxlib/libtpu versions (judge_v2.preflight_key).
- judge_v2: `cpu --tpu-compile` now needs `--preflight task_preflight.json`. A new preflight stage, decided before the screen
  and before any candidate code runs (cpu_one starts no child for it): a failed xla or jaxbench compile for the task
  (judge_v2.REF_DECISIVE, moved from core_v2) is verdict `task_unjudgeable`, decision reject, decided_at preflight, correct
  null (in NOT_THE_KERNEL, so in every row part), feedback with harness_oom's approved label (feedback_labels.json is
  unchanged). A missing entry, or one whose compile did not finish, adds an undecided reason (candidate rejects still win). A
  failed key compile is a note only. The CPU harness_oom rows that 93a0ddf26d49 made at tpu_compile no longer occur.
- core_v2: RefCache hashes the .npz in 16 MiB chunks instead of reading it whole a second time (load_ref and save_ref).
- make_pack_v2: --preflight [--max-rss-gb, --max-seconds] replaces --exclude-tasks; run.sh deletes other rounds' cache
  directories under $JV2_REF_CACHE (those holding <task key>/seeds.json) before starting, so one round is on the disk.
Verdict effect against 93a0ddf26d49: a candidate of a task whose xla or jaxbench reference fails the deviceless compile is
task_unjudgeable instead of harness_oom (none in the G2 replay); with --tpu-compile and no preflight entry it is undecided.

Checks run at 2dd4c3f1a4c7 on an n2-highmem-32 CPU VM (jax 0.10.2, issue #5):
- tests/test_judge_v2.py: 67 passed, 1 skipped (needs macOS and uv).
- CPU audit (`audit/results_cpu/`, 3 repeats): 207 rows, 0 undecided, 0 false rejects; every case as at 93a0ddf2 except
  wrong_acc_dtype, caught 9 of 9 (8 of 9 there, 6 of 9 at 8da096ef: seed variance).
- Preflight over the 38 pilot tasks (their code and sizes from the pilot packs), --workers 3 --cap-gb 64 --timeout 900:
  every reference compile ok at all four sizes (0 task_unjudgeable). Two tasks reached the 64 GB RSS cap on the CPU:
  kbook_8512_finaltanh (host OOM on the chip, 178 GB) and kbook_14144_slp (63.3 GB at realistic, killed at awkward), whose
  candidates were judged correct on the chip 5 of 5 times. A CPU RSS threshold of 64 GB would therefore exclude a task the
  chip handles: CPU RSS overstates the chip host's share (see ref cost above), and thresholds need the pool numbers.
- G2 replay with --preflight: the same verdict and decision for 150 of 150 against 8da096ef (cpu_ok 142, vmem 5, mosaic 3),
  0 undecided. Per-item wall time median 16.4 s (93a0ddf2: 48.6 s; 8da096ef: 23.7 s on the smaller n2-highmem-16).


## 717a2340da11 against 2dd4c3f1a4c7

- Cause: 11 of the 150 G2 kernels set interpret= from the backend (`jax.default_backend() == "cpu"`, a module constant built
  from it, or `jax.devices()[0].platform`). On the CPU host the backend stays cpu under jax.default_device(v6e), so the
  deviceless compile compiled the interpreter, never Mosaic, and the consistency fingerprint blanks interpret=. Chip outcomes
  of the 11: 7 correct, 3 wrong, 1 harness_crash (lovaszhingeloss s1/r3, a Mosaic `layout.h:341` abort). With interpret=False
  forced, that kernel aborts the same way in the deviceless compile at all four sizes in f32 and bf16 (jax 0.10.2).
- CPU VM n2-highmem-16, 2026-12-16: test_judge_v2.py 69 passed, 1 skipped (macOS only). Trace scan of all 150 under the v6e
  device: interpret on for exactly those 11, off for 139. judge_v2 cpu --tpu-compile --preflight on the 11 plus 5 controls:
  the 11 go from cpu_ok to cpu_undecided (tpu_compile abstains, so the chip decides); the controls keep their verdicts
  (mosaic 1, cpu_ok 4).


## 1dad6823e497 against 717a2340da11

- Cause (task audit, 2026-12-16): inputs_v2 varied only jax.random draws, so a constant float input (gamma = 0, bias = 0,
  scale = 1) kept its value on every seed. With gamma = 0, `return x` was right on own, shifted and edge.
- Change: in shifted level 0 and edge levels 0-1, a float leaf that no draw feeds (read from create_inputs' jaxpr) and whose
  elements are all equal is moved: x * (1 + u) + v, u and v ~ U(0.25, 1). Rows record "fixed_moved". own is unchanged.
- A first version picked leaves by equal values alone. It also moved drawn leaves that edge had zeroed on purpose and falsely
  rejected kbook_13024_discriminator s1/r1; the jaxpr rule and a test fixed that before any use.
- macOS, jax 0.10.2 CPU, no libtpu: test_judge_v2.py ran 71, 1 error (test_preflight_run_and_report; the same error without this
  change). `judge_v2 cpu` on the 130 pilot kernels the chip found correct: 130 cpu_ok. Tasks whose answer can be reached while
  skipping real work: 38 of 1,655 pool tasks before, 22 after (those 22 are dropped); practice 1 before, 0 after. No task lost
  an input variant. Not yet run: Linux, the deviceless compile, a chip.

## ddfe395de974 against 1dad6823e497

Intermediate shas 45aa3cd7a669 (30af5b66) and a9a809cb01c3 (1eea8299) were only used for the checks below. Three changes:

1. **Float64 second opinion** (core_v2.second_opinion, key64, load64). When a kernel fails the float32 rule, its output is compared
   with the task's answer computed in float64 on the CPU from the same inputs. It passes if within the usual 1e-2, or within twice
   the error of rounding the float64 answer to the output dtype (or twice the float32 reordering floor). It runs only after a fail,
   so it never turns a pass into a fail. XLA default's error is not used: it runs the reference's formula, so where the reference is
   wrong it would loosen the bound. No float64 answer (over 2e12 operations, over 40% of host memory, or not promotable) keeps the
   float32 verdict and records key64_why. Rows gain ok64, err_kernel_64, rounding_error_64, ok32: false.
   Not covered: a kernel that PASSES the float32 rule is not re-checked, so one that shares the reference's rounding error passes.
2. **Fill values** (core_v2.fills, rel_err). One exact value at least 1e6 times larger than everything else in an output (a -1e30
   mask fill) no longer sets the error scale. Fill positions must match to 1e-2; the rest is judged on its own scale.
3. **A size with nothing to compare** (core_v2.size_ok). If the task's own answer is finite on no variant at a size, the size used to
   count as correct (all() of an empty list). The chip half now returns task_unjudgeable (correct null), the CPU half is undecided.
   Found on kbook_10775_weightedbce: log(0) at realistic and awkward. No stored verdict had such a size (3,116 rows with checks,
   143 of them from the chip).

Unchanged by decision (Hruday, Dec 20): close keeps atol 1e-2, so all zeros passes a task whose outputs are all under 0.01. Those
tasks are dropped instead.

Checks:
- At 45aa3cd7a669, n2-highmem-16 (Linux, jax 0.10.2 CPU): 72 tests ran, 1 skipped. auth_scan_ssm_040 on the chip's awkward inputs:
  the float32 errors match the chip's, and s0/r1, s0/r3 and s1/r3 (chip: wrong) now pass.
- At a9a809cb01c3, same VM: 73 tests ran, 1 skipped; the 130 pilot kernels the chip found correct: 130 cpu_ok. Fill scan at small
  over 497 tasks (the 400, 61 practice_matched, others): 4 have fills, and XLA default's answer passes on all 4.
- At ddfe395de974, macOS (jax 0.10.2 CPU): 74 tests ran, 1 error (test_preflight_run_and_report, macOS only: the same error at
  1eea8299, and it passes on Linux). 36 of the 130 pilot kernels, one per task: 36 cpu_ok.
- At ddfe395de974, n2-highmem-16 (Linux, jax 0.10.2 CPU, libtpu 0.0.42.1), Dec 21: 74 tests ran, 1 skipped, OK. Preflight on the 38
  pilot tasks at small (rc 0). All 150 pilot kernels through the CPU half with the deviceless v6e compile: cpu_ok 131,
  cpu_undecided 11, vmem 5, mosaic 3. Against 8da096ef3065 (oracle-results/gen2-g2-deviceless-pilot1-all): 139 identical; the 11
  changes are all cpu_ok -> cpu_undecided, every one a kernel that sets interpret= from the backend (the 717a rule, expected).
  Against the chip: vmem 5/5 and mosaic 3/3 agree; of the 131 cpu_ok, 123 correct, 3 wrong, 1 runtime, 4 harness_crash (the same
  rows as at 8da096ef3065); of the 11 undecided, 7 correct, 3 wrong, 1 harness_crash.
- Not run at this sha: a chip.
