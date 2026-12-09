# Gen-2 generation spec (frozen before any gen-2 data is generated)

This is the part of Protocol v2 that data generation depends on. Karthik's side owns Protocol v2 as a whole (scoring, statistics,
arms); this file fixes only what the generation streams must agree on. Changes after the freeze go in `gen2/SPEC_CHANGES.md`
with date and reason, never by editing this file silently.

## 1. Roles and provenance (rule D6)

- **Training text** means every string that reaches a training row: task modules (references), teacher prompts and system
  rules, the error-to-fix cheat sheet, judge feedback strings that appear in repair turns, and kernel targets.
- Training text is written **only by Kimi K3.1 (open weights) or by a person**. Closed models, Claude included, never write
  training text. Claude agents write the harness: the judge, samplers, scripts, checks and analysis.
- Teacher access: Amazon Bedrock, model `moonshotai.kimi-k3.1`, inference profile pinned per call
  (`global.moonshotai.kimi-k3.1` or `us.moonshotai.kimi-k3.1`), region `us-east-1`. Hruday approved Bedrock on 2026-12-09.
  Save the Bedrock terms page and the Kimi K3 license text in `gen2/terms/` (URL, retrieval date) before the first call.
- **Every model call is logged verbatim before any filtering**: request id, model id, inference profile, region, UTC time,
  full request (system + messages), full response, token usage and priced cost. Raw logs are append-only JSONL under
  `gen2/raw/<stream>/`. Every training row records the ids of the calls that produced its prompt and its target.

## 2. Task module format

One Python module per task. It is a reference written in plain JAX, with every dimension adjustable:

```python
import jax, jax.numpy as jnp

DIMS = {"B": 8, "S": 512, "D": 256}          # named dimensions; the defaults are the task's *small* size
DTYPE = "bfloat16"                            # input dtype at every size: "bfloat16" or "float32"

def create_inputs(dims=None, dtype=None):     # deterministic given jax.random keys (the judge folds the seed in)
    d = {**DIMS, **(dims or {})}
    dt = jnp.dtype(dtype or DTYPE)
    k = jax.random.split(jax.random.key(0), 2)
    return (jax.random.normal(k[0], (d["B"], d["S"], d["D"]), dt),
            jax.random.normal(k[1], (d["D"], d["D"]), dt))

def workload(x, w):                           # the computation to implement; shape-generic
    return jax.nn.gelu(x @ w)
```

Sidecar `task.json`: `task_id`, `family` (see section 4), `source` (`kernelbench` | `kernelbook` | `kimi_authored` |
`person_authored`), `source_ref` (upstream id, path, commit, license), `dims_schema` (each dim's role, such as `tokens`,
`hidden`, `heads`, `head_dim`, `channels`, `spatial`, `state`, `batch`, plus constraints such as `D % H == 0`), the ids of the
calls that wrote it, and the check results from section 5.

**A kernel candidate** defines `workload` with the same signature and must be correct at every size the judge gives it.
Padding in the wrapper and slicing the result is allowed; silently dropping a remainder is not.

## 3. Sizes

Each task gets one `sizes.json` with four dim dicts, chosen by the sampler (`gen2/sizes/`), not by a model:

| Name | Where it is judged | What it is |
|---|---|---|
| `small` | CPU (interpret mode) | the module's own DIMS, every dim a multiple of 8/128 where the role allows |
| `small_awkward` | CPU (interpret mode) | small, with at least one tiled dim not a multiple of 128 (or of 8 for second-minor dims) |
| `realistic` | TPU v6e | sampled from the frozen config distribution below; **speed is measured here only, in bf16** |
| `awkward` | TPU v6e | realistic, with at least one large dim moved off a multiple of 128/512/1024 (a remainder tile) |

- **Shape distribution source (frozen):** `gen2/sizes/configs.json`, a list of published model configs with their URLs:
  - transformer shapes from Llama 3.x, Qwen 3.x, Gemma 3/4, Mistral/Mixtral and DeepSeek V3/V4;
  - convolution shapes from ResNet-50, ConvNeXt and ViT/SAM patch embeddings;
  - sequence and state sizes from Whisper, Mamba-2 and RWKV.

  The file is hashed together with the sampler seed before sampling, and the hash goes in `gen2/sizes/FREEZE.txt`.
- Dtype: 80% of tasks bf16, 20% f32, assigned by the sampler.
- Memory cap at `realistic` and `awkward`: 3 × input bytes + the reference's own peak memory ≤ 24 GB (v6e has 32 GiB HBM).
  It is estimated on CPU with `jax.eval_shape` before anything goes to a TPU.
- Exact JAXBench input shapes are excluded. The sampler also reports how many sampled shapes fall within 10% of a JAXBench
  shape on every dimension, as a number in `FREEZE.txt`, not as a filter.

## 4. Families and mix (set here, not taken from JAXBench)

`matmul_epilogue`, `batched_matmul`, `reduction_norm` (softmax, layer/RMS norm, logsumexp), `elementwise_fused`,
`attention` (MHA, GQA, MQA, sliding window, decode), `conv` (1D/2D, depthwise), `scan_ssm` (cumsum, linear recurrences,
Mamba-style), `gather_scatter` (embedding, top-k, MoE dispatch), `quant` (int8/fp8 matmul, dequant), `other`.

Target mix in the training pool: no family above 25% of tasks; matmul families together ≤ 35%.

## 5. Task checks (each one recorded in task.json)

1. Loads in a fresh `python -I` process, with no imports beyond jax, jax.numpy, numpy, math and functools.
2. `jax.eval_shape` at all four sizes: input and output shapes follow DIMS (this catches hard-coded dimensions).
3. Ports only: the JAX module matches the PyTorch original within 1e-4 relative error at `small` in float32.
4. Deterministic given the seed, and inputs differ across seeds. Outputs are finite at `small`.
5. Memory estimate within the cap at `realistic` and `awkward`.

## 6. Splits and contamination

- **Practice set (dev):** 120 tasks.
  - 100 are sampled from the same distribution as training.
  - 20 are deliberately out of distribution, in families or shape classes the training pool does not cover. They are
    reported separately.
- The split is by family hash. No practice task, and no family or fusion-class neighbour of one, is used to generate training
  data.
- The screen against JAXBench (all 50 level-1 tasks plus the level-2 tasks in `benchmarks/jaxbench/`) and against the external
  benchmark runs at the fusion-class level. A KernelBench level-2 task in the same fusion class as a JAXBench task is out,
  even when its op chain differs. Teacher outputs (kernels) are also screened against JAXBench references and the Tokamax
  kernels.
- JAXBench is never run during development. Each final model is scored on it once (Protocol v2).

## 7. Judge v2 (`gen2/judge/`)

- Judge v1 (`oracle/tpu_oracle.py`, sha `c9a07d9298a1`) stays unchanged, for comparison with gen-1.
- v2 runs `small` and `small_awkward` on CPU (a cascade: static kernel check, then CPU lowering, then interpret mode), and
  `realistic` and `awkward` on the TPU.
- Every call draws fresh seeds, recorded in the verdict row. There are three seeds per size: one from the task's own
  distribution, one with a scaled or shifted distribution, and one with edge values (large magnitudes, near-ties for
  max/argmax, zeros where they are legal).
- Correct at every size → `correct`. Speed is measured at `realistic` in bf16 (median of 20 after 3 warm-ups, as in v1).
  `pass` = correct and ≥ 0.7x XLA.
- Before use, v2 is audited on planted bugs and mutants (dropped remainder, wrong accumulation dtype, input-range shortcuts,
  NaN-prefilled outputs, work outside `pallas_call`). Detection and false-reject rates are published.
- Feedback strings for repair turns use raw compiler and runtime messages plus fixed labels. The fixed label text is written
  or approved by a person (D6).

## 8. Spend caps for the start-up phase (2026-12-09 → 2026-12-16)

| Stream | Cap | Notes |
|---|---:|---|
| Bedrock (Kimi): task conversion and teacher prompt drafting | $80 | ledger-enforced in `bedrock_kimi.py` |
| Bedrock (Kimi): kernel pilot on ≤ 50 practice-free tasks | $40 | full generation needs a written estimate and Hruday's go |
| Modal: 12B LoRA and vLLM check | $10 | stop at the workspace's $28.50 guard |
| GCP TPU: calibration | $15 | v6e-1 on-demand, VM idle-guard counted from creation, deleted after |
