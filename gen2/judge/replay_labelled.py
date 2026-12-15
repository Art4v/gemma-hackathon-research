"""Replay Karthik's chip-labelled items through judge v2's CPU cascade (with the deviceless compile stage), and score each stage's
decisions against the chip's verdicts. For a GCP CPU VM with jax[tpu]==0.10.2 and libtpu (SPEC_CHANGES item 3); never on EC2.

  # on the VM: a checkout of karthik/gen2-cpu-judge and the team clone his labelled.py reads (see his gen2/cpu_judge/README.md)
  export GEN2_SCRATCH=<folder with src/repo and main_snapshot>
  python3 gen2/judge/replay_labelled.py --karthik <checkout>/gen2/cpu_judge --out replay1 [--tpu-compile --preflight PF.json]
                                       [--stop-after tpu_compile]
                                       [--mode chip|bf16] [--limit N] [--workers 2]
  python3 gen2/judge/replay_labelled.py --karthik ... --out replay1 --table-only

Items: Karthik's own sample (labelled.sample(labelled.all_items()) + kimi.sample()), kept to the keys in his
results/fidelity_v0.jsonl (the 323 chip-labelled items), so the comparison with his cascade is item for item. Nothing of his is
copied here; his modules are imported from the checkout given.

Each JAXBench-format reference becomes a one-shape gen-2 task module (adapter_module): the four sizes are all {} (one shape, the
reference's own), and create_inputs(dims, "asis") calls the reference's create_inputs() as written (mode chip, as the team oracle
ran it), or with dtype=bfloat16 (mode bf16, upstream's rule). References using jax.jit(workload, static_argnums=...) are skipped
(judge v2's tasks have no static arguments). Default --stop-after tpu_compile: the stages that decide compile failures run at the
full shape without allocating; interpret mode at full shape is mostly too large for a CPU anyway (use --stop-after interpret to
include it; it abstains when the compiled-memory pre-flight is over 3 GiB).

Output (OUT/): items.jsonl, rows.jsonl (judge v2 CPU rows, id = Karthik's key), table.json:
  per chip class, the counts of judge v2 decisions and the stage that decided; and the summary Karthik's report uses:
  chip_failed_compile (chip verdict compile at a chip stage, mosaic, vmem, timeout) caught = rejected; chip_ran (pass,
  correct_slow, wrong) falsely rejected = rejected by a stage that is not interpret (wrong is a correct rejection by interpret).
"""
import argparse, collections, json, os, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402

RAN = ("pass", "correct_slow", "wrong")
FAILED = ("mosaic", "vmem", "timeout")
_STATIC = re.compile(r"jax\.jit\(\s*workload\s*,\s*static_argnums")

ADAPTER = '''

# ---- judge v2 replay adapter (replay_labelled.py): this JAXBench-format reference as a one-shape gen-2 task module ----
import jax.numpy as _jv2_jnp
_jv2_create_inputs = create_inputs
DIMS = {}
DTYPE = "asis"


def create_inputs(dims=None, dtype=None):
    if dtype in (None, "asis") or "dtype" not in _jv2_create_inputs.__code__.co_varnames:
        return _jv2_create_inputs()
    return _jv2_create_inputs(dtype=_jv2_jnp.dtype(dtype))
'''


def adapter_module(ref_code: str) -> str:
    return ref_code + ADAPTER


def one_shape_sizes(mode: str) -> dict:
    return {"dtype": "asis" if mode == "chip" else "bfloat16", **{s: {} for s in J.SIZES}, "meta": {"replay": True}}


def karthik_items(karthik: pathlib.Path) -> list:
    sys.path[:0] = [str(karthik)]
    import labelled, kimi  # noqa: E401  (Karthik's modules; they read the team clone at $GEN2_SCRATCH)
    keys = {json.loads(l)["key"] for l in (karthik / "results/fidelity_v0.jsonl").read_text().splitlines() if l.strip()}
    items = labelled.sample(labelled.all_items()) + kimi.sample()
    return [x for x in items if x["key"] in keys]


def to_judge_items(items: list, mode: str) -> tuple:
    out, skipped = [], []
    for x in items:
        if _STATIC.search(x["ref"]):
            skipped.append({"key": x["key"], "why": "reference uses static_argnums"})
            continue
        out.append({"id": x["key"], "task": f"{x['task']}@{J.sha256(x['ref'])[:8]}", "task_code": adapter_module(x["ref"]),
                    "sizes": one_shape_sizes(mode), "code": x["code"], "chip": x["chip"], "chip_stage": x.get("chip_stage")})
    return out, skipped


def chip_class(chip: str, chip_stage: str | None) -> str:
    if chip in RAN:
        return "chip_ran"
    if chip in FAILED or (chip == "compile" and chip_stage not in (None, "static")):
        return "chip_failed_compile"
    return f"chip_{chip}"


def table(rows: list, labels: dict) -> dict:
    by = collections.defaultdict(collections.Counter)
    caught = collections.Counter()
    for r in rows:
        chip, stage = labels[r["id"]]
        cls = chip_class(chip, stage)
        by[f"{cls}:{chip}"][f"{r['decision']}@{r.get('decided_at')}"] += 1
        caught[(cls, r["decision"], r.get("decided_at"))] += 1
    ran = sum(v for (c, _, _), v in caught.items() if c == "chip_ran")
    ran_false = sum(v for (c, d, st), v in caught.items() if c == "chip_ran" and d == "reject" and st != "interpret")
    failed = sum(v for (c, _, _), v in caught.items() if c == "chip_failed_compile")
    failed_caught = sum(v for (c, d, _), v in caught.items() if c == "chip_failed_compile" and d == "reject")
    by_stage = collections.Counter(st for (c, d, st), v in caught.items() for _ in range(v) if c == "chip_failed_compile" and d == "reject")
    return {"rows": len(rows), "chip_ran": ran, "chip_ran_rejected_before_interpret": ran_false, "chip_failed_compile": failed,
            "chip_failed_compile_caught": failed_caught, "caught_by_stage": dict(by_stage),
            "by_chip_label": {k: dict(v) for k, v in sorted(by.items())}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--karthik", required=True, help="gen2/cpu_judge in a checkout of karthik/gen2-cpu-judge")
    ap.add_argument("--out", required=True); ap.add_argument("--mode", choices=("chip", "bf16"), default="chip")
    ap.add_argument("--tpu-compile", action="store_true"); ap.add_argument("--stop-after", default="tpu_compile")
    ap.add_argument("--preflight", help="task_preflight.json (preflight.py), needed with --tpu-compile")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=600); ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items_path, rows_path = out / "items.jsonl", out / "rows.jsonl"
    if not a.table_only:
        items, skipped = to_judge_items(karthik_items(pathlib.Path(a.karthik)), a.mode)
        items = items[: a.limit or None]
        items_path.write_text("".join(json.dumps(i) + "\n" for i in items))
        (out / "skipped.json").write_text(json.dumps(skipped, indent=1) + "\n")
        argv2 = ["cpu", str(items_path), str(rows_path), "--workers", str(a.workers), "--timeout", str(a.timeout)]
        argv2 += (["--tpu-compile"] if a.tpu_compile else []) + (["--preflight", a.preflight] if a.preflight else [])
        argv2 += ["--stop-after", a.stop_after] if a.stop_after != "none" else []
        J.main(argv2)
    labels = {i["id"]: (i["chip"], i["chip_stage"]) for i in J.read_rows(items_path)}
    rows = [r for r in J.read_rows(rows_path) if r.get("part") == "cpu" and r["id"] in labels]
    t = table(rows, labels)
    (out / "table.json").write_text(json.dumps(t, indent=1) + "\n")
    print(json.dumps({k: v for k, v in t.items() if k != "by_chip_label"}, indent=1))


if __name__ == "__main__":
    main()
