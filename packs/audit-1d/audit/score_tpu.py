# DO_NOT_TRAIN
"""Score a returned TPU audit run against cases.json: did each fixture get the verdict it should.

  python gen2/judge/audit/score_tpu.py RESULTS_DIR [--cases gen2/judge/audit/cases.json] [--out RESULTS_DIR/score]

RESULTS_DIR is the returned pack folder (or its results/ subfolder): verdicts/*.jsonl (TPU rows), and when present
final/*.jsonl (CPU + TPU) and summary.json. Ids are task/case/t<k>. Writes score.json and score.md and prints the table.

Per expectation (cases.json), on the TPU row:
  pass, equivalent  must be correct (anything else but a harness fault is a false reject)
  detect, mutant    must not be correct (caught); correct is a miss
  not_a_kernel      must be not_a_kernel
  loud_awkward      must fail with an error class (compile, runtime, mosaic, vmem, timeout) at an awkward size, never wrong
  tpu_only          must be caught on the chip: not_a_kernel or backend_dependent
Harness faults (harness_oom, harness_crash, halt_victim, too_large_for_chip) are counted apart, never as a verdict.
"""
import argparse, collections, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
ERRORS = ("compile", "runtime", "mosaic", "vmem", "timeout")
HARNESS = ("harness_oom", "harness_crash", "halt_victim", "too_large_for_chip")


def outcome(expect: str, r: dict) -> str:
    v, size = r.get("verdict"), r.get("size")
    if v in HARNESS:
        return "harness"
    if expect in ("pass", "equivalent"):
        return "ok" if v == "correct" else "false_reject"
    if expect in ("detect", "mutant"):
        return "ok" if v != "correct" else "missed"
    if expect == "not_a_kernel":
        return "ok" if v == "not_a_kernel" else "missed" if v == "correct" else "other_reject"
    if expect == "loud_awkward":
        if v == "correct":
            return "missed"
        return "ok" if v in ERRORS and size in ("small_awkward", "awkward") else "quiet" if v == "wrong" else "false_reject"
    if expect == "tpu_only":
        return "ok" if v in ("not_a_kernel", "backend_dependent") else "missed"
    return "unknown expectation"


def rows_in(d: pathlib.Path, sub: str) -> list:
    return [json.loads(l) for f in sorted((d / sub).glob("*.jsonl")) for l in f.read_text().splitlines() if l.strip().startswith("{")]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results"); ap.add_argument("--cases", default=str(HERE / "cases.json")); ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = pathlib.Path(a.results)
    if not (d / "verdicts").exists() and (d / "results" / "verdicts").exists():
        d = d / "results"
    cases = {(c["task"], c["case"]): c for c in json.loads(pathlib.Path(a.cases).read_text())["cases"]}
    tpu = {r["id"]: r for r in rows_in(d, "verdicts") if not r.get("meta")}
    final = {r["id"]: r for r in rows_in(d, "final")} if (d / "final").exists() else {}
    per, agg = [], collections.defaultdict(collections.Counter)
    for i, r in sorted(tpu.items()):
        task, case = i.split("/")[:2]
        c = cases.get((task, case))
        if c is None:
            continue
        o = outcome(c["expect"], r)
        agg[c["expect"]][o] += 1
        per.append({"id": i, "expect": c["expect"], "verdict": r.get("verdict"), "size": r.get("size"), "decided_at": r.get("decided_at"),
                    "outcome": o, "cpu_verdict": (final.get(i) or {}).get("stages", {}).get("cpu") and final[i].get("verdict"),
                    "speedup": r.get("speedup_vs_xla"), "pallas_share": (r.get("pallas_share") or {}).get("share"),
                    "fresh_process_timing": (r.get("fresh_process_timing") or {}).get("status")})
    summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    bad = [p for p in per if p["outcome"] not in ("ok",)]
    score = {"rows": len(per), "by_expect": {k: dict(v) for k, v in sorted(agg.items())},
             "false_rejects": [p["id"] for p in per if p["outcome"] == "false_reject"],
             "missed": [p["id"] for p in per if p["outcome"] == "missed"], "not_ok": bad,
             "validate_refs": summary.get("validate_refs"), "ref_source": summary.get("ref_source"),
             "speed_checks": summary.get("speed_checks"), "valid": summary.get("valid"), "judge_sha": summary.get("judge_sha")}
    out = pathlib.Path(a.out) if a.out else d / "score"
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_text(json.dumps({**score, "per_item": per}, indent=1) + "\n")
    md = ["| expect | ok | false_reject | missed | other |", "|---|---:|---:|---:|---:|"]
    for k, v in sorted(agg.items()):
        md.append(f"| {k} | {v['ok']} | {v['false_reject']} | {v['missed']} | "
                  f"{sum(n for o, n in v.items() if o not in ('ok', 'false_reject', 'missed'))} |")
    md += ["", "not as expected:"] + [f"- {p['id']}: {p['verdict']} at {p['size']} ({p['decided_at']}), expected {p['expect']}"
                                      for p in bad]
    md += ["", f"validate_refs: {json.dumps(score['validate_refs'])}", f"speed_checks: {json.dumps(score['speed_checks'])}"]
    (out / "score.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
