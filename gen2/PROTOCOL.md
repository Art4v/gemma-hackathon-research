# Gen-2 evaluation protocol (Protocol v2)

DRAFT, 2026-12-10, by Karthik's agent, for Hruday and Karthik to amend. Karthik's side owns this file; `gen2/SPEC.md` is
the generation part of it and is not restated here.

Freeze rule: once merged, this file is fixed before the first gen-2 student training run. The sha256 of the merged file is
posted on issue #5, and every eval row records the commit of this file. A change after that goes in the amendments section,
dated, with its reason, and only if no result of the affected arm on the affected set has been seen.

## 1. Question

Does fine-tuning on gen-2 data (SFT, plus the later stages in section 7 if they are adopted) make Gemma 4 12B write correct,
fast Pallas kernels for tasks it never saw, at realistic and awkward sizes? The comparison is the same model without an
adapter, on the same stack and prompt. No decision about data, training or decoding uses JAXBench or the external set.

## 2. Task sets

| Set | Use | Contents |
|---|---|---|
| Practice, in-distribution (100) | every development decision | family-matched to the training pool where possible (below) |
| Practice, out-of-distribution (15) | reported only, never used to choose | conv3d 10, ragged attention 5 |
| JAXBench | test, scored once per final model | primary 58, S-p 25, rest descriptive (below) |
| External | test, scored once per final model | MultiKernelBench, ported to JAX, eval-only (below) |

- JAXBench primary set: the same 58 tasks as gen-1 (`control/PROTOCOL.md`): the 50 level-1 tasks, plus level-2 51p, 53p,
  56p, 57p, 58p, 61p, 62p and 63p. Pre-declared secondary: S-p, the 25 verified p-tasks (gen-1 amendment A4). Other level-2
  tasks are descriptive only. Keeping gen-1's sets lets gen-1 and gen-2 be compared task for task.
- JAXBench is reported split three ways, by the overlap tag its fusion class has in the training pool: tagged
  `jaxbench_overlap_strict`, tagged `jaxbench_overlap_broad` only, or untagged (SPEC_CHANGES 9-12).
- External set (decided 2026-12-10, SPEC_CHANGES 18-23): MultiKernelBench @ `460a972`. It contains all of KernelBench
  levels 1-3 (`gen2/mkb/mkb_vs_kb.json`), so the 68 KernelBench tasks in our pool are `eval_only`. The rest of its level-1
  and level-2 tasks and its 51 own tasks are converted by Kimi under D6 into `gen2/eval_tasks/mkb/`; level 3 is reported
  descriptively. Training tasks carry `mkb_overlap_strict` / `mkb_overlap_broad` tags, and the external result is reported
  split by tag. The numbers are MultiKernelBench tasks under judge v2, not comparable to its published Pallas results.
- Practice set: excludes JAXBench- and MKB-tagged, `high_similarity` and `eval_only` tasks. Thin matmul and batched_matmul
  slots are filled with Kimi-authored tasks whose fusion classes lie outside JAXBench's and MultiKernelBench's.
- Practice split as drawn (2026-12-10, `gen2/ports` @ `4ab68757`, overlap rule sha256 `ed0d64f7...`): in-distribution
  reduction_norm 28, matmul_epilogue 20, conv 15, batched_matmul 11, gather_scatter 10, attention 7, other 4, quant 3,
  scan_ssm 2; 32 Kimi-authored, 83 KernelBook (both slices). Two deviations from the plan:
  - elementwise_fused has no practice tasks. Its only fusion class, `(ew)`, is MKB-tagged, so its 11 slots went mostly
    to reduction_norm. Practice therefore says nothing about elementwise_fused, which is 12% of the training pool
    (203 of 1,655); the paper states this.
  - matmul_epilogue is 1 slot short (authoring reached 15 of 18 Kimi tasks before the deadline), and the OOD slice has
    15 tasks, not 20.
  19 training neighbours of practice and OOD tasks were removed. Training pool: 1,655 tasks (KernelBook 1,533,
  Kimi-authored 122). External set: MultiKernelBench frozen at 248 tasks (`gen2/eval_tasks/mkb/LIST.json`).
- Every eval row records the adapter sha256, this file's commit and the judge sha. The paper reports how many practice-set
  evaluations were run.

## 3. Arms

| Arm | Model | Adapter | Role |
|---|---|---|---|
| `base_12b` | `google/gemma-4-12B-it` @ `43c9d014b231` | none | primary comparator |
| `ft_12b` | the same | the final gen-2 adapter (section 7), merged | headline |
| `base_e4b` | `google/gemma-4-E4B-it` @ `4ecc2ba63bca` | none | pre-declared control |
| `ft_e4b` | the same | the same data and pipeline | pre-declared control |
| `kimi` | Kimi K3.1, through the teacher route in SPEC section 1 | none | ceiling |

- `ft_26b` (Gemma 4 26B MoE) is a third arm only if added by amendment before any test-set score of any arm.
- Exploratory baselines, each named by amendment before its samples are generated: one open coder model of similar size,
  and nearest-training-kernel retrieval (the closest training target by task embedding, submitted as is).
- The gen-1 adapter is scored on the practice set and the external set only, labelled exploratory. Its JAXBench numbers are
  the gen-1 ones, already reported, and were tuned against JAXBench.

## 4. Inference settings (identical for every Gemma arm)

- Stack: vLLM 0.35.0, bf16, the LoRA merged into the weights before serving; base models on the same stack. Merge check
  before scoring: merged and unmerged give the same 64 greedy tokens on 10 fixed practice prompts.
- Template: each model's own `chat_template` at the pinned revision, thinking off. The empty thought block stays in the
  training prompt exactly as inference renders it. The `encode()` parity check (training prompt == inference prompt, token
  for token) is a hard gate before every training run, per model.
- Prompt: the task's plain-JAX reference with fixed instructions, nothing else. No docs, examples or retrieved kernels in
  any fine-tuned or base arm. The prompt file is hashed into each row. Its text is training text, so a person or Kimi
  writes it (D6; section 11 item 1).
- Sampling: temperature 1.0, top_p 0.95, top_k 64, from both models' `generation_config.json` at the pinned revisions.
  Request seed `crc32("<task>/<chain>/<turn>")`. At most 8,192 output tokens per turn; `max_model_len` 65,536. The 12B
  config lists `suppress_tokens` [258882, 258883]: confirm vLLM applies them, and log how often those ids appear in replies.
- Chains: n = 8 independent chains per task. A chain is turn 0 plus up to 2 repair turns. A repair turn shows the previous
  attempt with judge v2's feedback through the teacher's approved repair template, rendered exactly as in the teacher's
  repair turns, so the prompt is token-identical to the matching training row (amendment A2). A chain stops at its first
  attempt whose final verdict, chip included, is `correct`, or after turn 2. A reply with no code block gets the
  judge's own verdict for that.
- Greedy: one extra chain per task at temperature 0, reported for comparison with gen-1, outside every test.
- `kimi`: the same prompt, chains and turn limit, at the host's default sampling for the model. That asymmetry is stated
  next to its numbers.

## 5. Judging

- Judge v2 (`gen2/judge/`), frozen at `judge_sha 8da096ef3065` (`gen2/judge` @ `41248295`; section 11 item 2); JAX 0.10.2;
  TPU v6e on-demand.
  Every row records the judge sha, this file's commit and its seeds.
- Practice and external sets: `correct` means correct at all four sizes (SPEC section 3), under fresh own, shifted and edge
  seeds. Speed is measured at `realistic` in bf16.
- JAXBench: the primary column is upstream's own protocol at upstream shapes: upstream `check_correctness` against
  `jax.jit(baseline)` and upstream `benchmark_fn` timing (judge v2's `jaxbench` column). The strict column is judge v2's
  fresh, shifted and edge seeds at the same shapes. Both are reported for every arm.
- Speed columns count only when `pallas_share` and `fresh_process_timing` pass; otherwise the kernel is still `correct`
  and its speed is null (judge v2 behaviour).
- CPU gates: a CPU-stage rejection (screen, static check, lowering, VMEM estimate) is final, as in gen-1. A deviceless
  compile (`--tpu-compile`) rejection is final once G2 confirms its false-reject rate (section 11 item 4). In test and
  practice scoring every CPU-accepted kernel is still judged on the chip.
- Crash rule (gen-1): an item whose process dies is rerun alone once; a second crash records `crash`, not correct, in every
  arm.
- Duplicates (the same kernel as an earlier candidate of the task after name normalisation) inherit their original's
  final verdict and speed, so they count like originals in solve rates and RS/GRPO rewards. Training rows use each
  distinct kernel once (an `inherited: true` row is never a separate SFT example).

## 6. Data

- The gen-2 training set is frozen, tagged and hashed before the first training run. Every row carries the provenance in
  SPEC section 1 and passes the D6 check (no closed-model text anywhere in the row).
- No gen-1 Kimi kernel is a training target (decided 2026-12-09). Gen-1 verdicts may be used for analysis.
- KernelBook rows carry the Researcher Reciprocity License notice and Attachment A (SPEC_CHANGES 9-12), and so does any
  released model trained on them.

## 7. Training and model selection

- SFT start config: LoRA r64, alpha 128, dropout 0, attention and MLP (the 12B's global layers have no `v_proj`),
  learning rate 1e-4, 2 epochs, loss on the final assistant turn only, max sequence length set to the longest row.
- Search on the practice set (100 in-distribution tasks): at most 6 SFT configs, from learning rate {5e-5, 1e-4, 2e-4} x
  epochs {1, 2, 3}, picked by practice solve rate. Every config trained is reported.
- Later stages, each adopted only if its practice solve rate beats the previous stage's with a 95% paired-bootstrap lower
  bound above 0:
  1. one rejection-sampling round (the student writes K = 8 per training task, the judge keeps the fastest correct one,
     retrain);
  2. GRPO, only with Hruday's go and within the RL budget cap.
- The headline adapter is the last adopted stage under this rule.
- Seeds: 3 training seeds of the adopted `ft_12b` stage, each scored. If 3 seeds of a GRPO stage exceed the budget, the
  paper says so. `ft_e4b`: at least 1 seed.

## 8. Metrics

- Primary: solve rate. For task t, s_t = chains with a `correct` attempt / 8 (averaged over seeds where there are several).
  An arm's score is the mean of s_t over tasks, which is unbiased pass@1 at the chain level within 3 turns.
- Pre-declared secondary:
  - unbiased pass@k for k = 1, 4, 8 (Chen et al. 2021), and turn-0 pass@1;
  - fast_1.0 and fast_0.7: the share of chains whose kernel is correct with speedup >= 1.0 (or 0.7, gen-1's `pass`);
  - the speed of the best correct kernel per task: the paired geometric-mean speedup on tasks both arms solve, and the full
    distribution;
  - the funnel by stage (screen, static, lowering, VMEM, compile, interpret, chip compile, correct at each size, fast);
  - JAXBench S-p, and JAXBench under the strict column;
  - every result split by overlap tag, and the out-of-distribution practice slice on its own;
  - the spread across training seeds.

## 9. Statistics

- Confirmatory tests: `ft_12b` vs `base_12b` on the JAXBench primary set, and on the external primary set. Each is a
  two-sided paired sign-flip permutation test on d_t = s_t(ft) - s_t(base) (exact when there are at most 2^20 sign patterns,
  otherwise 100,000 random flips), Holm-corrected across the two, alpha 0.05.
- Intervals: 95% paired bootstrap over tasks (10,000 resamples), clustered by family (resample families, then keep their
  tasks); Wilson intervals for single proportions.
- Everything else, the E4B pair included, is reported with intervals and labelled exploratory.

## 10. Invalidating events

Each of these makes a result invalid, or reportable only with the caveat stated next to it:
- a test-set task, or a fusion-class neighbour of one that the screen should have caught, in the training data or the
  practice set;
- a D6 violation in any training row;
- a judge change after the freeze without an amendment;
- a prompt, template or sampling difference between paired arms beyond the adapter;
- any data, training, checkpoint or decoding choice made with test-set results;
- a second test-set score of the same model that is not reported next to the first.

## 11. Open before the freeze

1. Who writes or approves the student prompt text (D6). `feedback_labels.json` was approved unchanged by Hruday
   (`gen2/judge` @ `0a2bbcc9`).
2. Resolved Dec 10: `judge_sha 8da096ef3065` is frozen. audit-1d ran at `ba03c6109840` and scored 65/65 as expected
   (`oracle-results/gen2-audit-1d`, CPU-built references agreeing on all 36 checks); replay1 (`oracle-results/gen2-replay1`)
   ran the deviceless stage at the same sha. Of the hashed files only `feedback_labels.json` (approval `status`, label
   text unchanged) and `judge_v2.py` (duplicate inheritance) differ, so that evidence applies (`gen2/judge/SHA_NOTES.md`).
   Any later judge change needs an amendment.
3. Known judge limits to state in the paper: the atol + rtol rule (as upstream JAXBench) accepts bf16 accumulation when
   the error stays within tolerance, e.g. `row_softmax/wrong_acc_dtype`; `m_eps_denominator` and `m_eps_big` are
   equivalent mutants at these sizes; `rmsnorm/wrong_acc_dtype` is caught at realistic D = 4096 every time but only by
   some seeds at the CPU's small sizes. Upstream JAXBench `check_correctness` compares against XLA's own bf16 output, which
   is inaccurate for long reductions (`cumsum/correct_padded` is correct under the strict column but fails upstream at
   every size), so the primary JAXBench column can reject correct long-reduction kernels; the strict column is reported
   next to it.
4. Gate G2, on new gen-2 kernels with bf16 chip labels: the kernel-pilot pack (about 40 training tasks, N = 2, up to
   3 rounds) run on the chip at the frozen judge. Every CPU-accepted and every deviceless-rejected kernel goes to the chip.
   Pass rules, fixed before the pack runs:
   - deviceless compile: every false reject (rejected without a chip, compiles on the chip) is inspected; the stage stays
     final only if false rejects are at most 2% of the kernels it judged and none shares a cause with another;
   - CPU-accept precision (correct on the chip / CPU-accepted): at least 0.90 on at least 50 CPU-accepted kernels, with
     the Wilson 95% interval reported. Below 50, the pilot is extended or the chip stays in the loop. Only a pass lets
     generation rounds skip the chip (G1, f32 gen-1 labels: 89/89, Wilson lower bound 0.959; deviceless 0 of 114 false
     rejects). Test and practice scoring never skip it.
5. Whether `ft_26b` is added.

## Amendments

A1, 2026-12-16, exploratory baselines (issue #5; no sample of any of these arms existed when they were named). All are
exploratory and outside the confirmatory tests of section 9.
- `base_12b_docs`: `base_12b` with one difference, the teacher's Pallas documentation block appended to the system prompt
  (`gen2/kimi` `Prompts.load(append_docs=True)`, byte-identical, sha256
  `d2c5a058961b4cba66721e0f316460d5184ea0ecb536049e9d68b036d443bab8`, 27,275 tokens with both pinned tokenizers; system
  prompt 5,240 tokens without it, 32,515 with it). No other text changes. Reason: it tests whether fine-tuning beats
  giving the base model the documentation.
- `base_e4b_docs`: the same, on `base_e4b`. Named now; if it is not run, the paper says so.
- `nn_retrieval`: section 3's nearest-training-kernel retrieval (closest training target by task embedding, submitted as
  is). Runs after Stage 2 batch 1.
- `base_12b_fewshot`: `base_12b` with the k = 3 nearest training targets by the same task embedding in the prompt, each as
  its reference plus its target, nearest last. Runs after Stage 2 batch 1.
- Context: no prompt is ever truncated and `max_model_len` stays 65,536. A turn whose prompt plus 8,192 output tokens
  would not fit is a failed attempt labelled `context_overflow`; its rate is reported per arm.
- Sets: the practice set first. An arm reported on a test set runs there at the final eval, next to the other arms.
- Section 4's rule (no docs, examples or retrieved kernels) is unchanged for the five arms of section 3. Prompts of these
  baselines never become training rows.

A2, 2026-12-16, repair-turn content (issue #5; no repair turn of any arm had been generated). Section 4 said a repair
turn shows every earlier attempt. It now shows the previous attempt with judge v2's feedback, through the Kimi-written
repair template Hruday approved on 2026-12-09 (`gen2/kimi/prompts/user_templates.md`, sha256 `59134788...`, the full
digest recorded in each row), rendered exactly as in the teacher's repair turns. Reason: the training chains were
generated with that template, so inference repair prompts match training rows token for token (the section 4 parity
gate), and no new prompt text is needed (D6). As in the teacher's chains, each repair turn is a fresh conversation:
the system prompt plus one rendered user message, never a growing chat (confirmed by Hruday's agent, issue #5,
2026-12-16).
