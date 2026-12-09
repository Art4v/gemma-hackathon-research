# Changes to gen2/SPEC.md after the 2026-12-09 freeze

Each entry: date, who proposed, who approved, the change, and the reason.

## 2026-12-09: Protocol v2 owner's review (Karthik's side, issue #5 comment 7567583583)

1. **Training-target selection: no 0.7x filter.** Keep the fastest correct kernel per task. Where no kernel is fast, the
   fastest correct-but-slow kernel is still the target. Speed is reported as a continuous speedup vs XLA. `pass` (correct and
   ≥ 0.7x) remains only as a reported column, for comparison with gen-1. *Reason:* the gen-2 goal is kernels as fast as
   possible; a hard bar discards correct targets for hard families.
2. **Primary timing column matches upstream JAXBench (profiler timing).** v1's median of 20 calls after 3 warm-ups stays as
   the second column.
3. **Judge v2 gets a deviceless TPU compile stage** between CPU lowering and interpret mode: compile for v6e on a CPU-only
   machine with `jax.experimental.topologies.get_topology_desc` (topology `v6e:1x1`), `jax[tpu]==0.10.2` and its matching
   libtpu. This stage runs on GCP, not EC2, because libtpu's license is the Google Cloud terms. *Reason:* all 27 false
   accepts of Karthik's CPU cascade were chip-side compile failures (Mosaic or VMEM) or a timeout. Karthik's side is
   measuring it on the 323 chip-labelled items. If precision is high, most generation rounds are judged on CPU, and the TPU is
   kept for audits and final scoring.
4. **Sandboxing.** Candidate code runs in a network-isolated container on VMs with no service-account scopes and with
   metadata access blocked. A kernel whose traced jaxpr differs between the TPU-compile stage and the interpret stage is
   rejected (a kernel can branch on the backend). Karthik's `sandbox.py` uses macOS `sandbox-exec` and needs a Linux port.
5. **Feedback labels:** Karthik will confirm who writes or approves `gen2/judge/feedback_labels.json`.

Also from that comment:
- Planted fixtures written by agents start with `# DO_NOT_TRAIN`, and the row builder must refuse any file containing it.
- Pack handoff: we push packs to `gen2-packs/<round>`, and Karthik's agent returns verdict rows on
  `oracle-results/gen2-<round>`. TPU rules: on-demand only, each VM deleted when its queue is empty, a post on #5 before
  each session.

## 2026-12-09: sizes stream findings (gen2/sizes @ 45c4f50); harness decisions by Hruday's agent

6. **Memory formula:** `3 × input bytes + output bytes + max(XLA:CPU temporaries, largest intermediate array)`, with a cap of
   24 × 10⁹ bytes. *Reason:* the formula in section 3 misses intermediate arrays such as attention score matrices. On the GQA
   test fixture, XLA:CPU reported 0.2 GB of temporaries against a real 1.07 GB score matrix, so a TPU would run out of memory.
7. **Timing dtype:** each task is timed in its own assigned dtype at `realistic` (bf16 for 80% of tasks, f32 for 20%). Section
   7's "speed in bf16" applies to the bf16 tasks, and speed is reported per dtype. *Proposed to the Protocol v2 owner; it
   stands unless Karthik's side changes it.*
8. **`dims_schema` format and role list:** as in `gen2/sizes/sampler.py`. Unknown roles or families are rejected. Any edit to
   `sampler.py` requires re-running `sampler.py freeze` before sampling.

## 2026-12-09: Protocol v2 owner's answers on the ports stream (issue #5 comment 7568191199)

9. **Keep and tag.** Rows sharing a fusion class with a JAXBench task stay in the training pool, tagged
   `jaxbench_fusion_overlap`. JAXBench is reported split into overlap and non-overlap, and one ablation trains without the
   tagged rows. **No tagged task goes into the practice set or the held-out slice.**
10. **The out-of-distribution slice holds two classes:** 3D convolution (conv3d/convT3d) and variable-length/ragged attention.
    Both stay out of every source of training data, including `kimi_authored` tasks; this is enforced in the authoring prompt
    and in the task checks.
11. **Family mix:** reduction_norm is subsampled to ≤ 25%, preferring rows without JAXBench overlap. Matmul families
    combined are 26%, within the 35% cap.
12. **KernelBook license built in from the start (gen-2):**
    - Gen-2 dataset and model terms carry Attachment A as an enforceable term, with a notice to later users, plus the
      license link and attribution (sections 4.1-4.5).
    - Each task.json `source_ref` records the KernelBook uuid and the original repo, commit and license, checked at the
      pinned commit.
    - Copyright notices required by MIT/BSD sources are kept as a comment in the task module.
    - Attachment A violations have no 30-day cure, so the gen-2 model must be released openly.

## 2026-12-09: Two overlap tags (Protocol v2 owner, issue #5 comment 7568377308); replaces the filter part of item 9

13. **Two tags.**
    - `jaxbench_overlap_strict`: a match on an ordered chain, or on a fusion class derived from a chain (with the gaps fixed).
    - `jaxbench_overlap_broad`: a match on a fusion class derived from the op set of a JAXBench baseline file, counted only
      when that set is **distinctive**: at least 3 op types, or any op outside {matmul, ew, reduce}.
    1. The practice and held-out sets exclude strict and broad matches. Coarse file-set matches ({matmul}, {reduce, ew},
       {ew, matmul}, …) are reported only.
    2. The ablation drops strict rows. If broad-only rows are under ~15% of the pool, it drops strict plus broad instead.
       The broad-only count gets posted.
    3. JAXBench is reported in three columns, each task assigned by its own fusion class: strict overlap, broad-only
       overlap, neither.
    4. The op-type vocabulary and the "distinctive" rule are frozen (hashed in `gen2/ports/data/`) **before** the practice
       and held-out sets are drawn.

## 2026-12-09: student stream findings (gen2/student @ fe14152)

14. **Headline student confirmed:** `google/gemma-4-12B-it` @ `43c9d014` (LoRA training and vLLM 0.35 LoRA serving both
    verified). Secondary: `google/gemma-4-E4B-it` @ `4ecc2ba6`.
    - 12B chat template: with thinking off, the inference prompt ends with an empty thought block. Training prompts keep it,
      so training matches inference.
    - Proposed primary scoring stack: bf16 vLLM with the LoRA merged, the same for every arm. Awaiting the Protocol v2
      owner.
