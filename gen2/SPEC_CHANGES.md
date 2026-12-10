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

## 2026-12-09: sizes sampler fix (gen2/sizes @ 7ae9fda); found by the ports stream

15. **Feature-map channels and re-freeze.**
    - *Bug:* the ports task `kbook_17704_quadexp` is an elementwise op on a (B, C, H, W) tensor, and C is its only tiled
      dim. Its realistic C came from ViT/SAM patch-embedding layers, whose first channels value is the RGB input (3). The
      awkward step only moves tiled dims of at least 8, so the task got no awkward size and failed the sizes check. W was
      also drawn independently of H, so feature maps could be non-square.
    - *Fix:* `configs.json` now lists each vision/audio/SSM model's feature maps (`activations`: channels with their
      spatial size or token count). Tasks outside the `conv` family take channels, spatial and token dims from one feature
      map, so H = W. Kernel, groups and patch values still come from real conv layers. `conv` tasks still draw whole layers,
      including the 3-channel stem paired with its output channels. Realistic draws with a free tiled dim of at least 128
      are tried first, so the awkward size can move a large dim.
    - *Check:* the sampler gives all four sizes for all 275 ports tasks present on 2026-12-09, `kbook_17704_quadexp` and
      `kbook_4233_channelattentionmodule` included.
    - *Re-freeze:* sampler.py sha256 `629ee1d16a2694f43c5b1a1395a33c53add88d9c9f6e23acb6664c1205e867cf`, configs.json
      `76f8d5d36fcbf6dc8fa6c6f4fab788ef71b1f89d4dd618caf34a3d4505ea94c6`, seed 20261209, freeze sha256 `62bee215…`. The old
      freeze (`d0a2b634…`, sampler `e9ac89d6…`) is kept in FREEZE.txt marked superseded.
    - **Every task's sizes.json must be regenerated with the new sampler.** Sizes made with the old freeze are void, even
      where they happen to be valid.

## 2026-12-10: Ports spend cap raised (Hruday)

16. **The ports-stream Bedrock cap is raised from $65 to $150 in total** (the run stops at $145, keeping $5 headroom). *Reason:*
    the $60 run produced 646 tasks at about $0.08 each, and 3,573 screened candidates remain. The raise targets roughly 1,700
    tasks in total, comparable to gen-1's 1,672 problems. The family caps (section 4, item 11) still apply at split time. The
    practice and held-out split is drawn once, from the final pool.

## 2026-12-10: deviceless compile adopted; G2 gate (issue #5 comments 7571680349, 7577752859)

17. **Judge v2 `--tpu-compile` (deviceless v6e compile on a CPU VM, GCP only) is adopted** as a CPU-cascade stage.
    - Karthik's G1 measurement: 25/26 chip Mosaic/VMEM false accepts caught at 300 s (26/26 at 1200 s), 0/114 false rejects,
      62/62 chip compile failures reproduced. Precision of a CPU accept rose from 0.767 to 1.000 (Wilson 0.959–1.000).
    - A timeout sends the kernel to the chip; it is never a rejection.
    - **G2 gate:** CPU verdicts may admit training rows *without* chip confirmation only once G2 holds: bf16 chip labels on new
      gen-2 kernels show CPU-accept precision ≥ 0.90. Until then, every training target is confirmed on the chip.
    - Linux sandbox for the CPU half: bwrap with minimal binds, plus a seccomp no-exec filter. No fallback to weaker isolation.
      The venv must be outside /home and /root.

## 2026-12-10: Hruday's decisions (after the critical review)

18. **External benchmark = MultiKernelBench, with KernelBench held out of training (Karthik's option 1).** The 68 KernelBench
    tasks in the pool become `eval_only` (never training or practice). The rest of MultiKernelBench (its remaining KernelBench
    L1/L2 tasks plus its 51 own tasks) is converted to JAX the same way, also eval-only. L3 (`arch`) is reported
    descriptively. Training tasks get `mkb_overlap_strict`/`mkb_overlap_broad` tags under the same frozen rule as JAXBench.
    Numbers on these tasks are *our JAX ports under judge v2*, not comparable to MultiKernelBench's published Pallas results.
19. **The practice set is family-matched.** 120 tasks: 100 in-distribution whose family mix matches the training pool, plus 20
    out-of-distribution (conv3d, ragged attention). No JAXBench strict/broad or MKB-tagged task and no high_similarity task
    enters it; neighbours are removed from training. Thin matmul and batched_matmul practice slots are filled with
    Kimi-authored tasks whose fusion classes are outside JAXBench's and MKB's (checked by the same screen). *Reason:* only 17
    of 354 matmul_epilogue and 8 of 190 batched_matmul trainable tasks are untagged, so an untagged-only draw would be
    mostly conv and elementwise.
20. **Kimi-authored tasks for thin families** (`source: kimi_authored`, D6): about 50 each for attention variants (excluding
    ragged/variable-length, which is out-of-distribution, and JAXBench chains), MoE dispatch/grouped matmul, scan_ssm and quant.
    Same section 5 checks, JAXBench and MKB screens, and frozen sizes. These families are in section 4's frozen family list,
    so filling them is consistent with the spec.
21. **`gen2/judge/feedback_labels.json` approved unchanged by Hruday (D6).**
22. **No preregistration of results.** No pre-read evaluation ledger and no pre-declared headline-adapter hash. JAXBench and
    the external set are still not used for tuning; decisions use the practice set, and the tests are scored at the end.
23. **Ports Bedrock cap raised to $210 in total** (stop at $205): about $20 for the MKB conversion, about $35 for thin-family
    authoring, about $10 for practice-set authoring.

## 2026-12-10: Bedrock stall

24. **Thin-family authoring stopped early at 125 tasks** (quant 36, attention 35, MoE/gather_scatter 28, scan_ssm 26;
    target ~200). *Reason:* Kimi K3.1 on Bedrock's `global.` inference profile returned no completions from 10:47 UTC on
    (more than 90 minutes), which looks like throttling on the service side. Practice-set authoring uses the
    `us.moonshotai.kimi-k3.1` inference profile, approved for this step. It is the same model and the same region, about
    10% dearer, and the profile is logged for every call.

## 2026-12-10: Staged spend gates and student system prompt (Hruday)

25. **Staged plan before bulk generation.** Each stage runs only if the one before it passes.
    - **Stage 0, baseline headroom:** untrained `gemma-4-12B-it` and `gemma-4-E4B-it` on the practice set (115 tasks), turn 0
      only, 8 samples per task at Protocol v2 sampling, judged by judge v2 (`8da096ef3065`). Compute: Modal free credit, or
      AWS g6e.2xlarge as fallback.
    - **Stage 1, Kimi pilot:** 40 training-pool tasks stratified by family, N=2 samples, up to R=3 repair rounds, stopping
      at a pass, at a Bedrock cap of $45. It also measures G2.
      - **Go/no-go:** tasks solved ≥ 35%, Bedrock cost per solved task < $5, G2 CPU-accept precision ≥ 0.90, and fewer than 5%
        of selected targets flagged by the teacher-output screen.
    - **Stage 2, mini study:** Kimi targets for about 300 training tasks (about $350), a 12B LoRA trained on them, and practice
      solve rate compared with stage 0.
      - **Go:** practice solve rate rises, with the bootstrap lower bound above 0.
    - **Stage 3:** bulk generation, in batches.
26. **Student system prompt = `gen2/kimi/prompts/teacher_system.md`** (Kimi-written, approved by Hruday), identical in
    training rows and at evaluation. This settles the Protocol v2 section 11 D6 question about who writes the student prompt
    text without new text.
