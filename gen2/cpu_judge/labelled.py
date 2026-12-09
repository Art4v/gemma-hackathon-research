"""The labelled set: generation-one attempts on JAXBench level 1 (plus the team's control refs 51p-65p) with their TPU v6e verdict,
code and reference, and the fixed-seed sample this study runs. Reads the team's clone; writes nothing.

  python3 -I labelled.py   # prints the sample's composition
"""
import collections, hashlib, json, os, pathlib, random, subprocess, sys

SCRATCH = pathlib.Path(os.environ.get("GEN2_SCRATCH") or sys.exit("set GEN2_SCRATCH to the directory holding src/repo/ and main_snapshot/"))
REPO = SCRATCH / "src/repo"  # the team's clone, main at 1c10e7a
RUNS = REPO / "paper/data/runs"
LEVEL1 = SCRATCH / "main_snapshot/benchmarks/jaxbench/level1"
SEED = 20261113
FULL = ("pass", "correct_slow", "wrong", "vmem", "mosaic", "runtime", "timeout")  # every one of these is sampled
N_COMPILE, N_NAK = 60, 20


def _jsonl(p: pathlib.Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _ref_code(task: str, ref_source: str) -> str:
    if ref_source.startswith("jaxbench/level1/"):
        return (LEVEL1 / task / "baseline.py").read_text()
    return subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:control/refs/{task}.py"], capture_output=True, text=True, check=True).stdout


def task_xla_err() -> dict:
    """Per task, the chip's own XLA-default error on seed 0 (err_xla_default), from any judged row: a property of the task, used by
    the team's 2x-XLA rule."""
    out = {}
    for f in RUNS.glob("*/verdicts.jsonl"):
        for r in _jsonl(f):
            for s in r.get("per_seed") or []:
                if s.get("seed") == 0 and s.get("err_xla_default") is not None:
                    out.setdefault((r["task"], r.get("input_dtype")), s["err_xla_default"])
    return out


def all_items() -> list:
    xerr, items = task_xla_err(), []
    for run in sorted(p.name for p in RUNS.iterdir() if p.is_dir()):
        code = {r["id"]: r for f in ("bare.jsonl", "docs.jsonl") if (RUNS / run / f).exists() for r in _jsonl(RUNS / run / f)}
        for v in _jsonl(RUNS / run / "verdicts.jsonl"):
            g = code[v["id"]]
            ref = _ref_code(v["task"], g["ref_source"])
            seeds_bad = [s["seed"] for s in v.get("per_seed") or [] if not s.get("ok")]
            items.append({"key": f"{run}:{v['id']}", "run": run, "id": v["id"], "task": v["task"], "ref_source": g["ref_source"],
                          "level1": g["ref_source"].startswith("jaxbench/level1/"), "chip": v["verdict"],
                          "chip_stage": v.get("failed_stage"), "chip_on_cpu": bool(v.get("judged_on")), "input_dtype": v.get("input_dtype"),
                          "chip_msg": (v.get("msg") or v.get("feedback") or "")[-400:], "chip_bad_seeds": seeds_bad,
                          "err_xla_chip": xerr.get((v["task"], v.get("input_dtype"))), "code": g.get("code") or "", "ref": ref,
                          "ref_ok": hashlib.sha256(ref.encode()).hexdigest() == g.get("ref_sha256")})
    return items


def sample(items: list) -> list:
    """Every FULL item; 60 compile items (every chip-side compile failure first, then static-stage ones at random); 20 not_a_kernel."""
    rng = random.Random(SEED)
    full = [x for x in items if x["chip"] in FULL]
    comp = [x for x in items if x["chip"] == "compile"]
    chip_comp = [x for x in comp if x["chip_stage"] != "static"]
    static_comp = [x for x in comp if x["chip_stage"] == "static"]
    comp_pick = chip_comp + rng.sample(static_comp, max(0, N_COMPILE - len(chip_comp)))
    nak = rng.sample([x for x in items if x["chip"] == "not_a_kernel"], N_NAK)
    return full + comp_pick + nak


if __name__ == "__main__":
    its = all_items()
    s = sample(its)
    print(len(its), "labelled;", collections.Counter(x["chip"] for x in its))
    print(len(s), "sampled;", collections.Counter((x["chip"], x["chip_stage"]) for x in s))
    print("ref hash mismatches in sample:", sum(not x["ref_ok"] for x in s), "level1:", sum(x["level1"] for x in s))
