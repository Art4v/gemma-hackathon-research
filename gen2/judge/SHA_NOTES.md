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
