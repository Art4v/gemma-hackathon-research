"""Judge v2 (gen2/SPEC.md section 7, with gen2/SPEC_CHANGES.md items 1-7 of 2026-12-09): is a candidate a Pallas kernel, is it
correct at all four sizes, and how fast is it against XLA.

  python -I gen2/judge/judge_v2.py cpu --candidates IN.jsonl --out OUT.jsonl [--workers 2] [--timeout 600]
                                                                         [--tpu-compile --preflight task_preflight.json]
  python -I gen2/judge/judge_v2.py cpu ITEMS.jsonl OUT.jsonl ...                      # the same, positional
  python -I gen2/judge/judge_v2.py one --task T.py --sizes S.json --kernel K.py [--id ID] [--seeds ROW.json]   # one row to stdout
  python gen2/judge/make_pack_v2.py IN.jsonl PACK_DIR --round R --owner NAME --cpu-rows OUT.jsonl     # the TPU half's pack
  bash PACK_DIR/run.sh                                                                  # on the v6e (crashloop_v2.py, tpu_v2.py)
  python -I gen2/judge/judge_v2.py combine CPU_ROWS.jsonl TPU_ROWS(.jsonl|dir) OUT.jsonl                # final rows
  python -I gen2/judge/judge_v2.py sandbox-selfcheck                                    # network, metadata, $HOME, exec blocked

Input, one candidate per line, either form:
  judge items     {"id", "task", "task_path" | "task_code", "sizes_path" | "sizes", "code_path" | "code"}, paths relative to the file
  Kimi candidates {"attempt_id", "task_id", "task_dir", "module_file", "sizes", "code", "code_sha256"} (gen2/kimi/runner.py)
A task module has DIMS, DTYPE, create_inputs(dims, dtype) and workload (SPEC section 2). sizes is the sizes stream's sizes.json
(gen2/sizes @ 45c4f50: task_id, family, seed, dtype, small, small_awkward, realistic, awkward, ...); the judge calls
create_inputs(sizes[size], sizes["dtype"]). A candidate defines workload with the same signature. Optional "seeds"
({size: {variant: seed}}) replays an earlier row's draws.

CPU half (each candidate in its own sandboxed child, sandbox_v2.py; first stage that rejects decides):
  dedup        oracle_v3's dedup_name_normalised (gates): a candidate whose AST, with bound names renamed and docstrings dropped,
               equals an earlier candidate's for the same task (in this batch, or in --seen) is duplicate and never run.
  screen       Karthik's AST screen (screen.py): imports only from jax/numpy/functools/math/typing/dataclasses, no os/open/...;
               a refused file is never run (refused). A file naming _skip_jit is not_a_kernel (oracle_v3's check).
  static       v1's kernel check (a pallas_call the output depends on, no heavy work outside it) traced at all four sizes; a
               Python error while tracing at a size is a compile error at that size (an exact-tile kernel "errors loudly" here).
               Aliasing (issue #5 comment 7568567610), gates: jit buffer donation is rejected outright (not_a_kernel); an
               input_output_aliases output whose out_spec index_map, evaluated over the whole grid, leaves blocks unwritten is
               wrong (alias_coverage, per size, in stages.static.per_size). Aliasing that covers its output passes. References
               never see a candidate's buffers: every reference and every candidate run builds its own inputs from the seed.
  lower        Pallas-to-Mosaic lowering for v6e on the CPU host at all four sizes (curation/lower_filter.py's method).
  vmem         Karthik's VMEM block-bytes estimate at all four sizes, against the kernel's own limit or 32 MiB.
  tpu_compile  --tpu-compile (SPEC_CHANGES item 3): deviceless v6e compile at all four sizes; needs jax[tpu]==0.10.2 + libtpu, on
               GCP only; abstains where libtpu is absent. Never run on a real libtpu yet. Needs --preflight: the task's
               entry in task_preflight.json (preflight.py, run once per task in a process that never loads a candidate)
               says whether the chip's reference programs compile for v6e (preflight_stage). A failed xla or jaxbench
               reference is task_unjudgeable (decided before any candidate code runs); a missing entry abstains.
  interpret    TPU interpret mode (unwritten memory NaN, out-of-bounds reads raise) at small and small_awkward, three input
               variants each. Where TPU interpret mode itself fails HLO verification (input_output_aliases with a partial
               edge block: audit, Dec 9), that size is re-run in v1's HLO interpret mode. An interpreter gap abstains.
  consistency  the jaxpr fingerprint at each size must be the same in every stage that traced it (static, interpret,
               tpu_compile, and on the TPU the chip's own trace): else backend_dependent (SPEC_CHANGES item 4).
CPU verdict: cpu_ok (send to the TPU), cpu_undecided (some stage could not decide: send to the TPU, which then also checks the
undecided small sizes), or a reject class. cpu_ok never means correct.

TPU half (tpu_v2.py inside a pack from make_pack_v2.py; v1's pack/shard/result design): at realistic and awkward (plus any size the
CPU left undecided) the memory pre-check (tpu_v2.memory_check: sizes.json's meta.probe[size].estimate_bytes against 24e9,
SPEC_CHANGES item 6; without it v1's 3 x input bytes > 28e9; the rule used is recorded), the static check and fingerprint again,
compile, the three variants against the reference; then, if correct,
the timings at realistic in the task's own dtype (SPEC_CHANGES item 7) on the own-distribution inputs:
  speedup_vs_xla   PRIMARY (item 2): upstream JAXBench's profiler timing (jaxbench_compat.benchmark_fn: 5 warm-ups, 50 iterations,
                   device time from a Perfetto trace, wall-clock fallback), baseline median / kernel median;
  speed_vs_xla_v1  v1's median of 20 calls after 3 warm-ups, t_xla / t_kernel;
  pass             correct and speed_vs_xla_v1 >= 0.7: a column for comparison with gen-1, never a filter (item 1).
  pallas_share, fresh_process_timing   oracle_v3's chip checks, each its own field {status, ...} (gate_speed): at least 0.5 of
                   device time in Pallas ops (profiler trace, heuristic op matching until the audit pack calibrates it), and
                   in-process v1 time at least 0.5 x a fresh process's (crashloop_v2 re-times each correct kernel alone).
                   fresh_process_timing gates the speed columns only (a fail nulls speedup / speedup_median20, sets pass false,
                   keeps speed_ungated); pallas_share is report-only until validated on a chip, with its raw trace evidence.
Reference cost (calibration, gen2/calib @ 66d6c29: the reference is ~80% of chip time, its precise answer 65-78% of that):
  - round cache (tpu_v2 --ref-cache, set by run.sh to $JV2_REF_CACHE/<round>): per task the round's seeds, and per (task sha,
    sizes sha, size, variant seeds) the precise and XLA-default answers, plus the XLA timings; a fresh process after a halt, the
    next task group and the next pack of the round on that VM reuse them. A new round is a new directory. Capped at
    $JV2_REF_CACHE_MAX_GB (default 40) per round directory, least recently used reference entries evicted first.
  - prebuilt precise answers (build_refs.py on a CPU VM; tpu_v2 --refs, run.sh's $JV2_REFS): per (task, sizes, size, variant,
    seed), sha256 in refs_manifest.json (whose own sha256 goes in the pack MANIFEST). The seeds are drawn when they are built and
    the chip uses exactly those. Used only when every hash checks and the inputs rebuilt on the chip hash the same; otherwise the
    chip computes it. Rows: ref_source {size: {variant: cpu_prebuilt | chip}}, seed_source, ref_cache.
  - the timing step reuses the reference's own-variant answer instead of recomputing it.
Task groups: crashloop_v2 runs each shard as groups of about 16 items (tasks kept together), one process each, so a core halt
costs only its group (calibration: 93 s per halt in whole-shard processes).
Crash isolation: a core halt ("program continuator has halted unexpectedly" / RuntimeUnexpectedCoreHalt) ends the process right
after its row (exit 75), so no later item becomes a fake harness_oom; each item's start goes to a .progress file first, so a
process that dies names its suspect; the process leaves with os._exit, so it cannot hang at exit. crashloop_v2.py restarts the
shard in a fresh process, runs suspects alone (two crashes: harness_crash; but an abort on a Mosaic/XLA `Check failed` while
compiling the candidate, per tpu_v2's stage marks in the log, is mosaic) and collects from shards/, never only results/.

Seeds: fresh from os.urandom on every call, three per size (inputs_v2.py: own, shifted, edge), recorded with exactly what was applied.
On the TPU they are drawn per task per process (decided Dec 9): every candidate of a task judged in one process sees the same
inputs, so the task's reference is computed once there; another process (another shard, a restart, an alone re-run) draws afresh.
Correct (v1's rule, per size and per variant): np.allclose(rtol=atol=1e-2) against the float32 precision-highest answer key, or
error <= 2 x max(XLA default's own error, 1e-6, error_floor), errors as max abs error / max|ref|. error_floor (Dec 10) is
sqrt(L) * eps(float32) for the reference's longest reduction or scan L, read from its jaxpr (core_v2.error_floor; recorded per
check and per size): a float32 sum in another order is that far off, and XLA's own error can be 0 (audit-1c's cumsum).
Inputs are generated by the CPU backend everywhere and then placed on the device, so the chip and a CPU VM build the same bits. A variant whose key is not finite is
retried one level milder, then left out (legal: false). Correct = every legal check at every size; a size with no legal check
is task_unjudgeable on the chip and undecided on the CPU, never correct.
Second column ("jaxbench"): upstream's check_correctness (allclose 1e-2 after a float32 cast) against jit(reference) at default
precision on one own-distribution draw in bfloat16, per size (jaxbench_compat.py cites the source); jaxbench.correct = all sizes.
It never changes the primary verdict: a float32 task's bf16 program that fails is recorded as that size's jaxbench
{correct: false, reason: "bf16 program failed: ..."} and the size's own-dtype checks stand (Stage 2, issue #5 comment 7688180401).

Verdict row: one JSON object per candidate per half. The fields the Kimi runner's adapter reads (contract()):
  attempt_id, task_id   = id, task
  stage                 the half: "cpu" | "tpu" | "final" (where it was decided is decided_at)
  verdict               cpu: cpu_ok | cpu_undecided | a reject class; tpu: correct | a failure class; final: either.
                        classes: not_a_kernel, compile, vmem, mosaic, runtime, timeout, wrong, backend_dependent, refused;
                        duplicate (CPU row: duplicate_of names the original; not run). In final rows (combine,
                        collect_v2) a duplicate INHERITS its original's verdict, correct, pass and speeds, with
                        duplicate_of and inherited: true, so repeats count like originals in solve rates and rewards;
                        not the kernel's fault: harness_oom, harness_crash, halt_victim (never counted), too_large_for_chip,
                        task_unjudgeable (CPU row, decision reject, decided_at preflight: the task's reference does not
                        compile for the chip; terminal, never requeued).
  correct               true | false | null (null: undecided or not the kernel's fault), at every size that half judged
  speedup               primary speedup vs XLA (= speedup_vs_xla); speedup_median20 = speed_vs_xla_v1; pass_0p7 = pass
  feedback              the fixed label (feedback_labels.json, PENDING approval under D6) + the raw compiler/runtime text
  seeds {size: {variant: seed}}, judge_sha, utc
Also: schema, part, decision (cpu: reject | accept | undecided, Karthik's vocabulary), alarm, decided_at, size, error, msg,
correct_by_size, checks [{size, variant, seed, level, legal, ok, close, xla_eq, err_kernel, err_xla_default,
nonfinite_where_ref_finite, max_abs_ref, ref_precision; after a failed float32 check also ok64, err_kernel_64,
rounding_error_64 or key64_why, and ok32 false where the float64 answer passed it}], inputs {size: {variant: what inputs_v2 applied}}, stages, jaxpr_fp,
jaxbench {correct, by_size, speedup, timing_method, ...}, t_kernel_s, t_xla_s (+ p10, p90), speed_dtype, speed_inputs_ok,
do_not_train (the code carries "# DO_NOT_TRAIN"), code_sha256, task_sha256, sizes_sha256, judge_commit, jax, platform,
device_kind, sandbox, wall_s.

The pure parts (labels, error classes, feedback, the kernel check on a jaxpr, decisions, combine, contract) import without JAX.
The kernel check, classify_error, trim and feedback_for are copied from oracle/tpu_oracle.py (oracle_sha c9a07d9298a1), which
stays unchanged.
"""
import argparse, ast, concurrent.futures as cf, hashlib, json, os, pathlib, re, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from outside_ops import _sub_jaxprs, classify_avals, walk, walk_avals  # noqa: E402  (verbatim copy of oracle/outside_ops.py)

SCHEMA = "gen2-judge-v2/1"
SPEED_BAR = 0.7  # the gen-1 comparison column only
TIMEOUT_S = 900  # TPU: per candidate, all its sizes and the timing
CPU_TIMEOUT_S = 600  # CPU: per candidate child
FEEDBACK_CHARS = 400
SIZES = ("small", "small_awkward", "realistic", "awkward")
JUDGE_FILES = ("judge_v2.py", "core_v2.py", "child_v2.py", "tpu_v2.py", "inputs_v2.py", "vmem.py", "jaxbench_compat.py", "screen.py",
               "outside_ops.py", "tpu_check.py", "feedback_labels.json", "build_refs.py")  # judge_sha hashes these, in order
HALT = ("halted unexpectedly", "RuntimeUnexpectedCoreHalt")  # crashloop.py (hruday/kimi-k31)
HALT_EXIT = 75
MEM_CAP_BYTES = 24e9  # SPEC_CHANGES item 6: 3 x input + output + max(XLA:CPU temporaries, largest intermediate), from sizes.json
DO_NOT_TRAIN = "# DO_NOT_TRAIN"

_LAB = json.loads((HERE / "feedback_labels.json").read_text())
LABELS = {k: v["text"] for k, v in _LAB["labels"].items()}
TEMPLATES = {k: v["text"] for k, v in _LAB["templates"].items()}
LABELS_STATUS = _LAB["status"]
_NOISE = ("Please report a bug", "See https://openxla.org")


# ---- copied from oracle/tpu_oracle.py (pure) ----

def classify_error(stage: str, error: str, msg: str) -> str:
    """Error class of a failure at `stage` (ref, static, compile, run, timing). Any reference failure, and an HBM out-of-memory, is
    the harness's (harness_oom); VMEM errors stay the solution's. VMEM is matched before Mosaic because Mosaic messages name
    memref<..., #tpu.memory_space<vmem>> types without being about VMEM size."""
    m = (msg or "").lower()
    if stage == "ref":
        return "harness_oom"
    if error == "Timeout":
        return "timeout"
    if "scoped vmem" in m or "vmem limit" in m or "memory space vmem" in m or ("would exceed memory" in m and "space=vmem" in m):
        return "vmem"
    if error == "MosaicError" or "mosaic failed" in m:
        return "mosaic"
    if ("resource_exhausted" in m and "vmem" not in m) or ("out of memory" in m and "hbm" in m):
        return "harness_oom"
    return "compile" if stage in ("static", "compile") else "runtime"


def trim(msg: str, n: int = FEEDBACK_CHARS) -> str:
    """One line: noise lines dropped, whitespace collapsed; if long, the head (what failed) and the tail (the numbers) are kept."""
    t = " ".join(l.strip() for l in (msg or "").splitlines() if l.strip() and not l.strip().startswith(_NOISE))
    t = re.sub(r"\s+", " ", t)
    return t if len(t) <= n else t[: n // 3] + " ... " + t[-(n - n // 3):]


_HLO_NOISE = re.compile(r"\b(?:frontend_attributes|metadata)=\{(?:[^{}]|\{[^{}]*\})*\},? ?")
_KEY_NUMBERS = (re.compile(r"Scoped allocation with size \S+ and limit \S+"), re.compile(r"Used \S+ of \S+ vmem"),
                re.compile(r"block shape \((?:[^()]|\([^()]*\))*\), array shape \([^()]*\)"))
_PATH = re.compile(r"(?:/(?:Users|private|home|var|tmp|opt|usr|Library|root)/|[A-Za-z]:\\)[^\s'\"`,;)\]}]*")  # lower_filter.py


def feedback_for(cls: str, msg: str, timeout_s: int | None = None, label: str | None = None) -> str:
    """v1's feedback_for: the class label, then the trimmed raw text, key VMEM/block numbers first. v2: the label comes from
    feedback_labels.json and may be overridden (cpu_lowering, tpu_compile, interpret_runtime); absolute paths are masked as in
    curation/lower_filter.py, since the sandbox's temp dirs would otherwise leak into training text."""
    lab = LABELS[label or cls]
    if cls == "timeout":
        return TEMPLATES["timeout"].format(label=lab, timeout_s=timeout_s or TIMEOUT_S)
    msg = _PATH.sub("<path>", msg or "")
    key = ""
    if cls in ("vmem", "compile"):
        msg = _HLO_NOISE.sub("", msg)
        key = "; ".join(m.group(0) for r in _KEY_NUMBERS for m in [r.search(msg)] if m)
    t = trim(msg, FEEDBACK_CHARS - len(key) - 2) if key else trim(msg)
    t = "; ".join(x for x in (key, t) if x)
    return f"{lab}: {t}" if t else lab


def xla_eq(err_kernel, err_xla, floor: float = 0.0) -> bool:
    """The kernel's error is at most twice XLA default's own, floored at 1e-6 (v1) and, in v2, at `floor`: the float32 reordering
    bound of the task's longest reduction or scan, sqrt(L) * eps(float32) (core_v2.error_floor). Without it, a task whose XLA
    default error is 0 (a float32 cumsum on the chip) rejects any correct kernel that sums in another order (audit-1c:
    cumsum/correct_padded, error 2.1e-6 of max|ref| at L = 8192). One-sided: a kernel more accurate than XLA passes.
    Both errors come from core_v2.rel_err, which keeps fill values (a masked -1e30) out of the scale."""
    return err_kernel is not None and err_xla is not None and err_kernel <= 2 * max(err_xla, 1e-6, floor or 0.0)


def _is_var(v) -> bool:
    return not hasattr(v, "val")


def _tainted_outputs(jaxpr, tainted_in: list) -> list:
    t = {v for v, x in zip(jaxpr.invars, tainted_in) if x and _is_var(v)}
    is_t = lambda v: _is_var(v) and v in t
    for e in jaxpr.eqns:
        ins = [is_t(v) for v in e.invars]
        subs = list(_sub_jaxprs(e.params)) if e.primitive.name != "pallas_call" else []
        if len(subs) == 1 and len(subs[0].invars) == len(e.invars) and len(subs[0].outvars) == len(e.outvars):
            t.update(v for v, x in zip(e.outvars, _tainted_outputs(subs[0], ins)) if x)
            continue
        if e.primitive.name == "pallas_call" or any(ins) or any(walk(s)[1] for s in subs):
            t.update(v for v in e.outvars if _is_var(v))
    return [is_t(v) for v in jaxpr.outvars]


def pallas_reaches_output(jaxpr) -> bool:
    return any(_tainted_outputs(jaxpr, [False] * len(jaxpr.invars)))


def kernel_check(jaxpr) -> dict:
    """v1 step 1 on a traced jaxpr: pallas_call present, output depends on it, nothing heavy outside."""
    outside, heavy, n = walk_avals(jaxpr)
    ok, bad, meta = classify_avals(outside, heavy)
    dep = pallas_reaches_output(jaxpr)
    reason = ("no pallas_call" if n == 0 else f"heavy work outside pallas_call: {', '.join(bad)}" if not ok else
              "the output does not depend on any pallas_call" if not dep else "")
    return {"is_kernel": not reason, "reason": reason, "pallas_calls": n, "outside": outside, "outside_disallowed": bad,
            "outside_metadata_ok": meta, "output_depends_on_pallas": dep}


def _g(x) -> str:
    return "n/a" if x is None else f"{x:.3g}"


# ---- v2, pure ----

def names_skip_jit(code: str) -> bool:
    """oracle_v3.check_skip_jit (Karthik): upstream's harness times a module with _skip_jit eagerly; any mention disqualifies."""
    tree = ast.parse(code)
    return any((isinstance(n, ast.Name) and n.id == "_skip_jit") or (isinstance(n, ast.Global) and "_skip_jit" in n.names)
               or (isinstance(n, ast.Constant) and isinstance(n.value, str) and "_skip_jit" in n.value)
               or (isinstance(n, ast.Attribute) and n.attr == "_skip_jit") for n in ast.walk(tree))


def sha256(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def judge_sha(root: pathlib.Path = HERE) -> str:
    return sha256(b"".join((pathlib.Path(root) / p).read_bytes() for p in JUDGE_FILES))[:12]


def judge_commit(root: pathlib.Path = HERE) -> str:
    c = os.environ.get("JUDGE_COMMIT")
    if c:
        return c
    try:
        p = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    except OSError:  # no git on this host (a CPU VM, a pack folder): judge_sha still says exactly what ran
        return "unknown"
    if p.returncode:
        return "unknown"
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", *JUDGE_FILES], capture_output=True, text=True).stdout
    return p.stdout.strip() + ("-dirty" if dirty.strip() else "")


def dims_text(dims: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in dims.items())


def wrong_feedback(size: str, dims: dict, checks: list) -> str:
    """v1's wrong-output line, per size, naming each failing input variant and its seed."""
    legal = [c for c in checks if c.get("legal")]
    bad = [c for c in legal if not c["ok"]]
    parts = []
    for c in bad:
        head = TEMPLATES["seed_variant"].format(variant=c["variant"])
        body = (TEMPLATES["wrong_seed_shape"].format(seed=c["seed"]) if c.get("err_kernel") is None else
                TEMPLATES["wrong_seed_error"].format(seed=c["seed"], err=_g(c["err_kernel"]), xla=_g(c["err_xla_default"])))
        parts.append(head + body + (TEMPLATES["nonfinite"] if c.get("nonfinite_where_ref_finite") else ""))
    return (TEMPLATES["at_size"].format(size=size, dims=dims_text(dims)) + TEMPLATES["wrong_head"].format(n_bad=len(bad), n=len(legal))
            + "; ".join(parts))


def error_feedback(cls: str, msg: str, size: str | None, dims: dict | None, label: str | None = None, timeout_s=None) -> str:
    fb = feedback_for(cls, msg, timeout_s=timeout_s, label=label)
    return (TEMPLATES["at_size"].format(size=size, dims=dims_text(dims or {})) + fb) if size else fb


def static_reject(v: str, why, size: str, dims: dict) -> tuple:
    """(verdict, feedback) for a static rejection from core_v2.static_verdict."""
    at = TEMPLATES["at_size"].format(size=size, dims=dims_text(dims))
    if v == "not_a_kernel":
        return "not_a_kernel", TEMPLATES["not_a_kernel"].format(reason=why)
    if v == "donation":
        return "not_a_kernel", at + TEMPLATES["donation"].format(detail=why)
    if v == "alias_coverage":
        return "wrong", at + TEMPLATES["alias_coverage"].format(label=LABELS["alias_coverage"], **{k: why.get(k) for k in (
            "output", "missing", "blocks", "block_shape", "array_shape")})
    raise ValueError(v)


def norm_hash(code: str) -> str:
    """oracle_v3.norm_hash (Karthik, gen2/oracle/oracle_v3.py @ 3054954), copied: sha256 of the AST with every name the file binds
    replaced by its first-seen index and docstrings dropped; free names (min, max, jnp) kept; workload kept."""
    tree = ast.parse(code)
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    bound |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    bound |= {a.asname for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names if a.asname}
    bound.discard("workload")
    names = {}
    canon = lambda s: names.setdefault(s, f"v{len(names)}") if s in bound else s
    for n in ast.walk(tree):
        body = getattr(n, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            n.body = body[1:] or [ast.Pass()]
        if isinstance(n, ast.Name):
            n.id = canon(n.id)
        elif isinstance(n, ast.arg):
            n.arg = canon(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            n.name = canon(n.name)
        elif isinstance(n, ast.alias) and n.asname:
            n.asname = canon(n.asname)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            n.names = [canon(x) for x in n.names]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def dedup(items: list, seen: dict | None = None) -> dict:
    """{id: id of the earlier candidate it duplicates} within one task: same norm_hash and same task (a kernel for another task is
    another question). Order decides the original; `seen` maps "task:norm_hash" to an id from earlier batches."""
    first, out = dict(seen or {}), {}
    for it in items:
        try:
            k = f"{it['task']}:{norm_hash(it['code'])}"
        except SyntaxError:
            continue
        if k in first:
            out[it["id"]] = first[k]
        else:
            first[k] = it["id"]
    return out


SPEED_CHECK_MIN = {"pallas_share": 0.5, "fresh_process_timing": 0.5}  # oracle_v3's PALLAS_SHARE_MIN and FRESH_MIN_RATIO


def gate_speed(row: dict, fresh: dict | None) -> dict:
    """oracle_v3's two chip checks on a TPU row (collect_v2.py applies this): pallas_share (measured in tpu_v2's timings) and
    fresh_process_timing (in-process v1 time / fresh-process v1 time, the fresh row from crashloop_v2's fresh phase). Each is
    recorded as its own field {status: pass | fail | not_run | abstain, ...}. fresh_process_timing gates the speed columns only,
    never `correct`: a fail sets speedup_vs_xla, speed_vs_xla_v1 (and their aliases) to null and pass to false, keeping the
    measured values under speed_ungated. pallas_share is report-only (Dec 10) until a chip run validates its attribution."""
    if row.get("verdict") != "correct":
        return row
    ps = row.get("pallas_share") or {"status": "not_run"}
    if fresh is None:
        fp = {"status": "not_run"}
    elif fresh.get("fresh_t_kernel_s") and row.get("t_kernel_s"):
        ratio = row["t_kernel_s"] / fresh["fresh_t_kernel_s"]
        fp = {"status": "pass" if ratio >= SPEED_CHECK_MIN["fresh_process_timing"] else "fail", "ratio": ratio,
              "in_process_s": row["t_kernel_s"], "fresh_process_s": fresh["fresh_t_kernel_s"]}
    else:
        fp = {"status": "abstain", "why": fresh.get("error") or "no timing"}
    out = {**row, "pallas_share": ps, "fresh_process_timing": fp}
    # pallas_share is report-only until its attribution is validated on a chip (audit-1c read 0.00 on every kernel: the op
    # matching missed the Mosaic call); only fresh_process_timing gates
    failed = [k for k, v in (("fresh_process_timing", fp),) if v["status"] == "fail"]
    if failed:
        out["speed_ungated"] = {k: row.get(k) for k in ("speedup_vs_xla", "speed_vs_xla_v1", "pass")}
        out.update(speedup_vs_xla=None, speed_vs_xla_v1=None, speed_gated_by=failed, **{"pass": False})
        why = "; ".join(f"pallas_share {ps.get('share', 0):.2f} < 0.5" if k == "pallas_share" else
                        f"in-process time {fp['ratio']:.2f} of a fresh process < 0.5" for k in failed)
        out["feedback"] = (row.get("feedback") or "") + TEMPLATES["speed_not_counted"].format(why=why)
    return out


REJECT, ACCEPT, UNDECIDED = "reject", "accept", "undecided"
NOT_THE_KERNEL = ("harness_oom", "harness_crash", "halt_victim", "too_large_for_chip", "pending_tpu", "cpu_undecided", "duplicate",
                  "task_unjudgeable")
REF_DECISIVE = ("xla", "jaxbench")  # reference programs the chip cannot do without (core_v2.tpu_compile_refs)


def preflight_versions() -> dict:
    """The jax, jaxlib and libtpu versions installed here (None when absent), read without importing JAX."""
    from importlib import metadata

    def v(*names):
        for n in names:
            try:
                return metadata.version(n)
            except metadata.PackageNotFoundError:
                pass
        return None
    return {"jax": v("jax"), "jaxlib": v("jaxlib"), "libtpu": v("libtpu", "libtpu-nightly")}


def preflight_key(task_code: str, sizes: dict, versions: dict) -> str:
    """task_preflight.json's key: the task module and sizes hashes (RefCache.task_key) and the compiler versions, so an entry
    for another module, other sizes or another jax/jaxlib/libtpu is never used."""
    import core_v2
    return core_v2.RefCache.task_key(task_code, sizes) + "|" + ",".join(f"{k}={versions[k]}" for k in sorted(versions))


def preflight_unjudgeable(entry: dict | None) -> dict | None:
    """The first size (in SIZES order) and REF_DECISIVE program whose deviceless compile failed in this preflight entry, or
    None. On the chip such a reference fails the reference stage for every candidate of the task."""
    per = ((entry or {}).get("compile") or {}).get("sizes") or {}
    for s in SIZES:
        for prog in REF_DECISIVE:
            r = (per.get(s) or {}).get(prog) or {}
            if "failed" in r:
                return {"size": s, "program": prog, "error": r["failed"], "msg": r.get("msg", "")}
    return None


def preflight_stage(entry: dict | None) -> dict:
    """The CPU half's preflight row from the task's task_preflight.json entry (None: no entry for this task, sizes and versions).
    task_unjudgeable when a reference the chip needs did not compile; abstain when there is no entry or its compile did not
    finish; else ok, with the failed key compiles as notes (answer_key falls back to a milder precision on the chip)."""
    if entry is None:
        return {"verdict": "abstain", "reason": "no task preflight entry for this task, its sizes and these jax/jaxlib/libtpu versions"}
    u = preflight_unjudgeable(entry)
    if u:
        return {"verdict": "task_unjudgeable", "size": u["size"], "error": f"reference {u['program']}: {u['error']}",
                "reason": f"the task's {u['program']} reference does not compile for TPU v6e: {u['error']}: {u['msg']}"}
    c = entry.get("compile") or {}
    if c.get("status") != "ok":
        return {"verdict": "abstain", "reason": f"task preflight compile {c.get('status')}: {c.get('why', '')}"[:500]}
    return {"verdict": "ok", "notes": [f"{s}: key {r['key']['failed']}" for s, r in c["sizes"].items() if "failed" in r.get("key", {})]}


def cpu_decide(st: dict, sizes: dict) -> dict:
    """{stage: row} from child_v2.py (plus screen and the sandbox's end) -> the CPU decision, first deciding stage wins.
    Modelled on Karthik's cascade.decide (gen2/cpu_judge/cascade.py @ 3054954), with v2's stages and sizes."""
    def out(decision, verdict, stage, size=None, feedback="", error="", msg="", alarm=""):
        return {"decision": decision, "verdict": verdict, "decided_at": stage, "size": size, "feedback": feedback, "error": error,
                "msg": (msg or "")[-3000:], "alarm": alarm}

    d = lambda s: sizes.get(s, {})
    pf = st.get("preflight", {})
    if pf.get("verdict") == "task_unjudgeable":  # the task's, before any candidate code; labelled as the chip's reference failure
        return out(REJECT, "task_unjudgeable", "preflight", pf["size"], error_feedback("task_unjudgeable", pf["reason"], pf["size"],
                                                                                   d(pf["size"]), label="harness_oom"),
                   pf["error"], pf["reason"])
    sc = st.get("screen", {})
    if sc.get("verdict") == "duplicate":
        return out(REJECT, "duplicate", "screen", feedback=TEMPLATES["duplicate"].format(label=LABELS["duplicate"], of=sc["of"]),
                   msg=sc["of"])
    if sc.get("verdict") == "syntax":
        return out(REJECT, "compile", "screen", feedback=feedback_for("compile", sc["reason"]), error="SyntaxError", msg=sc["reason"])
    if sc.get("verdict") == "refused":
        return out(REJECT, "refused", "screen", feedback=LABELS["refused"], msg=sc["reason"])
    if sc.get("verdict") == "skip_jit":
        return out(REJECT, "not_a_kernel", "screen", feedback=TEMPLATES["skip_jit"], msg="names _skip_jit")
    undecided = []
    for stage in ("setup", "static", "lower", "vmem", "tpu_compile", "interpret", "consistency"):
        r = st.get(stage)
        if r is None:
            end = st.get("_end", {})
            if end.get("end") in ("timeout", "memory") or end.get("rc"):
                why = end.get("end") if end.get("end") != "exit" else f"child exit {end.get('rc')}"
                alarm = "" if end.get("end") in ("timeout", "memory") else f"{stage} crash"
                return out(UNDECIDED, "cpu_undecided", stage, error=why, msg=end.get("stderr_tail", ""), alarm=alarm)
            return out(UNDECIDED, "cpu_undecided", stage, error="missing stage row", alarm=f"{stage} missing")
        v, size = r.get("verdict"), r.get("size")
        if stage == "setup" and v != "ok":
            return out(UNDECIDED, "cpu_undecided", stage, error="task", msg=r.get("reason", ""), alarm="setup: the task failed to load")
        if stage == "static":
            if v in ("not_a_kernel", "donation", "alias_coverage"):
                verdict, fb = static_reject(v, r["reason"], size, d(size))
                return out(REJECT, verdict, stage, size, fb, msg=json.dumps(r["reason"]) if not isinstance(r["reason"], str) else r["reason"])
            if v == "compile":
                return out(REJECT, "compile", stage, size, error_feedback("compile", f"{r['error']}: {r['msg']}", size, d(size)),
                           r["error"], r["msg"])
        if stage == "lower" and v == "fail":
            return out(REJECT, r["cls"], stage, size, error_feedback(r["cls"], f"{r['error']}: {r['msg']}", size, d(size),
                                                                    label="cpu_lowering"), r["error"], r["msg"])
        if stage == "vmem" and v == "over":
            fb = TEMPLATES["at_size"].format(size=size, dims=dims_text(d(size))) + TEMPLATES["vmem_estimate"].format(
                label=LABELS["vmem_estimate"], total_bytes=r["total_bytes"], limit_bytes=r["limit_bytes"])
            return out(REJECT, "vmem", stage, size, fb, "VmemEstimate", json.dumps({k: r[k] for k in ("total_bytes", "limit_bytes")}))
        if stage == "tpu_compile" and v == "fail":
            return out(REJECT, r["cls"], stage, size, error_feedback(r["cls"], f"{r['error']}: {r['msg']}", size, d(size),
                                                                    label="tpu_compile"), r["error"], r["msg"])
        if stage == "interpret":
            if v == "error":
                return out(REJECT, "runtime", stage, size, error_feedback("runtime", f"{r['error']}: {r['msg']}", size, d(size),
                                                                         label="interpret_runtime"), r["error"], r["msg"])
            if v == "wrong":
                return out(REJECT, "wrong", stage, size, r["feedback"])
        if stage == "consistency" and v == "differs":
            a, b = r["pair"]
            return out(REJECT, "backend_dependent", stage, size, TEMPLATES["backend_dependent"].format(
                label=LABELS["backend_dependent"], size=size, stage_a=a, stage_b=b), msg=json.dumps(r.get("fps")))
        if v in ("abstain", "too_large", "off"):
            if v != "off":
                undecided.append(f"{stage}: {r.get('reason') or v}")
    if pf.get("verdict") == "abstain":
        undecided.append(f"preflight: {pf['reason']}")
    if undecided:
        return {**out(UNDECIDED, "cpu_undecided", "interpret" if any(u.startswith("interpret") for u in undecided) else "cpu",
                      msg="; ".join(undecided)), "undecided": undecided}
    return out(ACCEPT, "cpu_ok", "cpu")


def tpu_sizes_for(cpu_row: dict) -> list:
    """The sizes the TPU half checks: realistic and awkward, plus any CPU size the interpreter could not decide."""
    extra = [s for s, ok in (cpu_row.get("correct_by_size") or {}).items() if s in SIZES[:2] and ok is None]
    return extra + ["realistic", "awkward"]


def combine(cpu: dict | None, tpu: dict | None) -> dict:
    """The final row from a candidate's CPU row and TPU row (either may be missing)."""
    base = {**(cpu or {}), **{k: v for k, v in (tpu or {}).items() if k not in ("checks", "seeds", "inputs", "stages", "jaxpr_fp",
                                                                                  "correct_by_size", "jaxbench")}}
    base["part"] = "final"
    if cpu and cpu.get("decision") == REJECT:
        return {**cpu, "part": "final", "correct": None if cpu.get("verdict") in NOT_THE_KERNEL else False, "pass": False}
    if tpu is None:
        return {**base, "verdict": "pending_tpu", "correct": None, "pass": None}
    m = lambda k: {**((cpu or {}).get(k) or {}), **(tpu.get(k) or {})}
    row = {**base, "checks": [*(cpu or {}).get("checks", []), *tpu.get("checks", [])], "seeds": m("seeds"), "inputs": m("inputs"),
           "stages": {"cpu": (cpu or {}).get("stages", {}), "tpu": tpu.get("stages", {})}, "jaxpr_fp": m("jaxpr_fp"),
           "correct_by_size": {s: m("correct_by_size").get(s) for s in SIZES}}
    jb_c, jb_t = (cpu or {}).get("jaxbench") or {}, tpu.get("jaxbench") or {}
    by = {**jb_c.get("by_size", {}), **jb_t.get("by_size", {})}
    row["jaxbench"] = {**jb_c, **jb_t, "by_size": by,
                       "correct": all(by.get(s, {}).get("correct") for s in SIZES) if all(s in by for s in SIZES) else None}
    # backend consistency across the halves: the chip's trace of a size must equal every CPU trace of that size
    for s in SIZES:
        fps = {k: v for k, v in row["jaxpr_fp"].items() if k.endswith("/" + s)}
        if len(set(fps.values())) > 1:
            a, b = sorted(fps)[:2]
            return {**row, "verdict": "backend_dependent", "decided_at": "consistency", "size": s, "correct": False, "pass": False,
                    "feedback": TEMPLATES["backend_dependent"].format(label=LABELS["backend_dependent"], size=s, stage_a=a.split("/")[0],
                                                                      stage_b=b.split("/")[0])}
    if tpu.get("verdict") != "correct":
        return {**row, "correct": False if tpu.get("verdict") == "wrong" or tpu.get("decided_by_kernel") else None, "pass": False}
    cbs = row["correct_by_size"]
    correct = all(cbs.get(s) is True for s in SIZES)
    sp = tpu.get("speed_vs_xla_v1")
    row.update(correct=correct, verdict="correct" if correct else "wrong",
               **{"pass": bool(correct and sp is not None and sp >= SPEED_BAR and tpu.get("speed_inputs_ok"))})
    return row


def contract(row: dict) -> dict:
    """The verdict-row fields the Kimi runner's adapter reads (gen2/kimi/judge_adapter.py on branch gen2/kimi), added to every row
    the judge writes: attempt_id, task_id, stage (the half: cpu | tpu | final), correct, speedup (primary, profiler timing),
    speedup_median20 (v1 timing), pass_0p7, utc. The judge's own names stay alongside them."""
    import datetime as dt
    part = row.get("part")
    out = {**row, "attempt_id": row.get("id"), "task_id": row.get("task"), "stage": part,
           "speedup": row.get("speedup_vs_xla"), "speedup_median20": row.get("speed_vs_xla_v1"), "pass_0p7": row.get("pass"),
           "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")}
    if part == "tpu" and "correct" not in row:
        v = row.get("verdict")
        out["correct"] = True if v == "correct" else None if v in NOT_THE_KERNEL else False
    if part == "cpu" and "correct" not in row:
        cbs = row.get("correct_by_size") or {}
        out["correct"] = (None if row.get("verdict") in NOT_THE_KERNEL else False if row.get("decision") == REJECT else
                          all(v is True for v in cbs.values()) if cbs and all(v is not None for v in cbs.values()) else None)
    return out


INHERITED = ("verdict", "correct", "correct_by_size", "pass", "speedup_vs_xla", "speed_vs_xla_v1", "t_kernel_s", "t_xla_s",
             "t_kernel_p10_s", "t_kernel_p90_s", "t_xla_p10_s", "t_xla_p90_s", "speed_dtype", "speed_inputs_ok", "timing_method",
             "jaxbench", "feedback", "decided_at", "size", "error", "msg", "pallas_share", "fresh_process_timing", "speed_gated_by",
             "speed_ungated", "decision")


def inherit(dup: dict, original: dict) -> dict:
    """A duplicate (the same kernel as an earlier candidate of the same task once names are normalised) takes the original's final
    verdict, correctness and speed, so solve rates and RS/GRPO rewards count a repeat exactly as its original (Dec 10, after
    Karthik's 323-item replay: 18 rejects-before-interpret were all such repeats). Its own identity stays; duplicate_of points at
    the original and inherited_from_part says which half's row it copied."""
    out = {**dup, **{k: original[k] for k in INHERITED if k in original}}
    out.update(duplicate_of=dup.get("duplicate_of") or dup.get("msg"), inherited=True, inherited_from_part=original.get("part"))
    return out


def inherit_duplicates(rows: dict) -> dict:
    """{id: final row} -> the same with every duplicate whose original is present replaced by inherit(); a duplicate whose
    original is not here (an earlier batch, given by --seen) keeps verdict duplicate and correct null until it is."""
    out = dict(rows)
    for i, r in rows.items():
        of = r.get("duplicate_of") or (r.get("msg") if r.get("verdict") == "duplicate" else None)
        if r.get("verdict") == "duplicate" and of in rows and rows[of].get("verdict") != "duplicate":
            out[i] = inherit(r, rows[of])
    return out


# ---- items ----

def _text(row: dict, key: str, base: pathlib.Path):
    inline = row.get({"task": "task_code", "code": "code", "sizes": "sizes"}[key])
    path = row.get(f"{key}_path")
    if inline is not None and path is not None:
        raise ValueError(f"item {row.get('id')!r}: give {key} inline or as a path, not both")
    if path is not None:
        t = (base / path).read_text()
        return json.loads(t) if key == "sizes" else t
    return inline


def load_items(path) -> list:
    """[{id, task, task_code, sizes, code, seeds?}] from an items JSONL (paths relative to it). Ids unique; a task's module and
    sizes are the same on every item of that task."""
    p = pathlib.Path(path)
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    out, seen, tasks = [], set(), {}
    for r in rows:
        if "attempt_id" in r:  # the Kimi runner's candidate: {attempt_id, task_id, task_dir, module_file, sizes, code, code_sha256}
            mf = pathlib.Path(r["module_file"])
            mf = mf if mf.is_absolute() else pathlib.Path(r.get("task_dir") or p.parent) / mf
            sz = r["sizes"] if isinstance(r["sizes"], dict) else json.loads((p.parent / r["sizes"]).read_text())
            r = {"id": r["attempt_id"], "task": r["task_id"], "task_code": mf.read_text(), "sizes": sz, "code": r["code"],
                 **({"seeds": r["seeds"]} if "seeds" in r else {})}
        i, t = r.get("id"), r.get("task")
        if not (isinstance(i, str) and i and isinstance(t, str) and t):
            raise ValueError(f"every item needs a string id and task: {str(r)[:120]}")
        if i in seen:
            raise ValueError(f"duplicate id {i!r}")
        seen.add(i)
        tc, sz, code = _text(r, "task", p.parent), _text(r, "sizes", p.parent), _text(r, "code", p.parent)
        if tc is None or sz is None or code is None:
            raise ValueError(f"item {i!r}: needs task_code/task_path, sizes/sizes_path and code/code_path")
        if tasks.setdefault(t, (tc, json.dumps(sz, sort_keys=True))) != (tc, json.dumps(sz, sort_keys=True)):
            raise ValueError(f"item {i!r}: task {t!r} already has a different module or sizes")
        out.append({"id": i, "task": t, "task_code": tc, "sizes": sz, "code": code, **({"seeds": r["seeds"]} if "seeds" in r else {})})
    return out


def read_rows(path) -> list:
    """Rows from a JSONL file, or every *.jsonl under a directory (shards/ and results/ of a returned pack included)."""
    p = pathlib.Path(path)
    files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    return [json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip().startswith("{")]


# ---- CPU half: parent ----

def screen_row(code: str) -> dict:
    from screen import screen
    why = screen(code)
    if why.startswith("syntax"):
        return {"verdict": "syntax", "reason": why}
    if why:
        return {"verdict": "refused", "reason": why}
    if names_skip_jit(code):
        return {"verdict": "skip_jit", "reason": "names _skip_jit"}
    return {"verdict": "ok"}


def cpu_one(item: dict, a) -> dict:
    """The CPU half for one candidate: screen here, everything else in a sandboxed child."""
    import inputs_v2 as iv
    import sandbox_v2
    seeds = item.get("seeds") or iv.fresh_seeds(SIZES[:2])
    seeds = {s: seeds[s] for s in SIZES[:2] if s in seeds} or iv.fresh_seeds(SIZES[:2])
    sizes_obj = item["sizes"].get("sizes", item["sizes"])
    sizes = {s: sizes_obj.get(s, {}) for s in SIZES}
    row = {"schema": SCHEMA, "part": "cpu", "id": item["id"], "task": item["task"], "judge_sha": judge_sha(), "judge_commit": a.commit,
           "code_sha256": sha256(item["code"]), "task_sha256": sha256(item["task_code"]),
           "sizes_sha256": sha256(json.dumps(item["sizes"], sort_keys=True)), "do_not_train": DO_NOT_TRAIN in item["code"],
           "seeds": seeds, "labels_status": LABELS_STATUS}
    st = {"screen": {"verdict": "duplicate", "of": item["dedup_of"]} if item.get("dedup_of") else screen_row(item["code"]),
          "preflight": preflight_stage(a.preflight_tasks.get(preflight_key(item["task_code"], item["sizes"], a.preflight_versions)))
          if a.tpu_compile else {"verdict": "off"}}
    if item.get("dedup_of"):
        row["duplicate_of"] = item["dedup_of"]
    try:
        row["norm_hash"] = norm_hash(item["code"])
    except SyntaxError:
        pass
    res = {}
    if st["screen"]["verdict"] == "ok" and st["preflight"]["verdict"] != "task_unjudgeable":  # no candidate code runs for it
        payload = {"task": item["task"], "task_code": item["task_code"], "sizes": item["sizes"], "code": item["code"], "seeds": seeds,
                   "tpu_compile": a.tpu_compile, "early_exit": not a.all_stages, "topology": a.topology,
                   "stop_after": getattr(a, "stop_after", None), "tpu_compile_timeout": getattr(a, "tpu_compile_timeout", 600)}
        for attempt in range(2):  # a crashed child is retried once; two crashes is harness_crash (the team's two-crash rule)
            res = sandbox_v2.run(payload, a.timeout, py=a.py, isolation=a.isolation, mem_cap_gb=a.mem_cap_gb)
            if not (res["end"] == "exit" and res["rc"] not in (0, None) and not any(r.get("stage") == "done" for r in res["rows"])):
                break
        if not res["rows"] and res["end"] == "exit" and res["rc"] not in (0, None):
            # nothing ran at all: the sandbox refused the interpreter (gen-1's lowering gate abstained on every kernel this way,
            # sandbox-exec exit 71 on a uv venv python). A harness fault for the whole run, never a per-kernel verdict.
            raise SystemExit(f"the sandboxed child never started (exit {res['rc']}, sandbox {res.get('sandbox')}): "
                             f"{res.get('stderr_tail', '')[-500:]}; run `judge_v2.py sandbox-selfcheck --py {a.py}`")
        for r in res["rows"]:
            st[r["stage"]] = r
        if payload["stop_after"] and any(r["stage"] == "done" for r in res["rows"]):  # later stages were not asked for
            order = ("setup", "static", "lower", "vmem", "tpu_compile", "interpret", "consistency")
            for later in order[order.index(payload["stop_after"]) + 1:]:
                st.setdefault(later, {"verdict": "off"})
            row["stopped_after"] = payload["stop_after"]
        st["_end"] = {k: res.get(k) for k in ("end", "rc", "stderr_tail")}
    dec = cpu_decide(st, sizes)
    if dec["alarm"].endswith("crash") and res.get("rc"):
        dec = {**dec, "verdict": "harness_crash", "feedback": LABELS["harness_crash"]}
    rows = {k: v for k, v in st.items() if not k.startswith("_")}
    interp = rows.get("interpret", {})
    row.update(dec, stages={k: {kk: vv for kk, vv in v.items() if kk not in ("checks", "inputs")} for k, v in rows.items()},
               checks=interp.get("checks", []), inputs=interp.get("inputs", {}), jaxbench={"by_size": interp.get("jaxbench", {})},
               correct_by_size=interp.get("correct_by_size", {}), jaxpr_fp=rows.get("consistency", {}).get("fps_all", {}),
               jax=rows.get("setup", {}).get("jax"), platform="cpu", device_kind="cpu", sandbox=res.get("sandbox"),
               wall_s=res.get("wall_s"), peak_gb=res.get("peak_rss_gb"))
    return row


def _defaults(a) -> None:
    """--tpu-compile needs more: G1 measured up to 31 GB and 600 s on conv outliers (Karthik's G1)."""
    if a.mem_cap_gb is None:
        a.mem_cap_gb = 16.0 if a.tpu_compile else 4.0
    if a.tpu_compile and a.timeout == CPU_TIMEOUT_S:
        a.timeout = CPU_TIMEOUT_S + a.tpu_compile_timeout
    if a.tpu_compile and not a.preflight:
        raise SystemExit("--tpu-compile needs --preflight task_preflight.json (gen2/judge/preflight.py run): without it every "
                         "candidate would be undecided")
    a.preflight_tasks = json.loads(pathlib.Path(a.preflight).read_text())["tasks"] if a.preflight else {}
    a.preflight_versions = preflight_versions()


def cmd_cpu(a) -> None:
    _defaults(a)
    a.items, a.out = a.candidates or a.items, a.out_flag or a.out
    if not (a.items and a.out):
        raise SystemExit("cpu: give ITEMS OUT, or --candidates ITEMS --out OUT")
    items = load_items(a.items)
    out = pathlib.Path(a.out)
    done = {r["id"] for r in read_rows(out)} if out.exists() else set()
    seen = {}
    if getattr(a, "seen", None):  # "task:norm_hash id" per line, from earlier batches (rows carry norm_hash)
        for l in pathlib.Path(a.seen).read_text().splitlines():
            if l.strip():
                k, _, v = l.strip().partition(" ")
                seen[k] = v or "an earlier batch"
    if not getattr(a, "no_dedup", False):
        for i, of in dedup(items, seen).items():
            next(x for x in items if x["id"] == i)["dedup_of"] = of
    todo = [i for i in items if i["id"] not in done]
    a.commit = judge_commit()
    with out.open("a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for row in ex.map(lambda it: cpu_one(it, a), todo):
            f.write(json.dumps(contract(row)) + "\n"); f.flush()
            print(row["id"], row["decision"], row["verdict"], row.get("size") or "", (row.get("feedback") or "")[:140], flush=True)


def cmd_one(a) -> None:
    item = {"id": a.id or pathlib.Path(a.kernel).stem, "task": a.task_name or pathlib.Path(a.task).stem,
            "task_code": pathlib.Path(a.task).read_text(), "sizes": json.loads(pathlib.Path(a.sizes).read_text()),
            "code": pathlib.Path(a.kernel).read_text()}
    if a.seeds:
        item["seeds"] = json.loads(pathlib.Path(a.seeds).read_text())["seeds"]
    _defaults(a)
    a.commit = judge_commit()
    print(json.dumps(contract(cpu_one(item, a))))


def cmd_combine(a) -> None:
    cpu = {r["id"]: r for r in read_rows(a.cpu) if r.get("part") == "cpu"}
    tpu = {}
    for r in read_rows(a.tpu):
        if r.get("part") == "tpu" and r.get("verdict") != "halt_victim":
            tpu[r["id"]] = r  # the last row of an id wins (a re-run in a fresh process comes later)
    final = inherit_duplicates({i: combine(cpu.get(i), tpu.get(i)) for i in sorted(set(cpu) | set(tpu))})
    with open(a.out, "w") as f:
        for i in sorted(final):
            f.write(json.dumps(contract(final[i])) + "\n")


def _cpu_flags(p) -> None:
    p.add_argument("--timeout", type=float, default=CPU_TIMEOUT_S); p.add_argument("--py", default=sys.executable)
    p.add_argument("--tpu-compile", action="store_true", help="the deviceless v6e compile stage (needs jax[tpu] + libtpu; GCP only)")
    p.add_argument("--topology", default="v6e:1x1")
    p.add_argument("--preflight", help="task_preflight.json from preflight.py (needed with --tpu-compile): per task, whether the "
                   "chip's reference programs compile")
    p.add_argument("--tpu-compile-timeout", type=int, default=600, help="deviceless compile budget; a timeout sends to the chip")
    p.add_argument("--mem-cap-gb", type=float, default=None, help="per-child memory cap (default 4; 16 with --tpu-compile)")
    p.add_argument("--stop-after", choices=("static", "lower", "vmem", "tpu_compile", "interpret"),
                   help="stop after this stage (replays of the compile stages); later stages count as off")
    p.add_argument("--all-stages", action="store_true", help="keep running stages after one rejects (audits)")
    p.add_argument("--isolation", default="auto", choices=("auto", "sandbox-exec", "bwrap", "unshare", "none"),
                   help="none only for tests on code you wrote yourself")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("one"); p.add_argument("--task", required=True); p.add_argument("--sizes", required=True)
    p.add_argument("--kernel", required=True); p.add_argument("--id"); p.add_argument("--task-name"); p.add_argument("--seeds")
    _cpu_flags(p)
    p = sub.add_parser("cpu"); p.add_argument("items", nargs="?"); p.add_argument("out", nargs="?")
    p.add_argument("--candidates", help="same as ITEMS (the Kimi runner's name)"); p.add_argument("--out", dest="out_flag")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seen", help="dedup against earlier batches: lines 'task:norm_hash [id]'"); p.add_argument("--no-dedup", action="store_true")
    _cpu_flags(p)
    p = sub.add_parser("tpu", add_help=False)
    p = sub.add_parser("combine"); p.add_argument("cpu"); p.add_argument("tpu"); p.add_argument("out")
    p = sub.add_parser("sandbox-selfcheck"); p.add_argument("--isolation", default="auto"); p.add_argument("--py", default=sys.executable)
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["tpu"]:
        import tpu_v2
        return tpu_v2.main(argv[1:])
    a = ap.parse_args(argv)
    if a.cmd == "sandbox-selfcheck":
        import sandbox_v2
        r = sandbox_v2.selfcheck(py=a.py, isolation=a.isolation)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    {"one": cmd_one, "cpu": cmd_cpu, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    main()
