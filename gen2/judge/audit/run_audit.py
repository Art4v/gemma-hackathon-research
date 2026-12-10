# DO_NOT_TRAIN
"""The CPU audit of judge v2: every case in cases.json through the CPU half (sandboxed, production settings), repeated with fresh
seeds, then detection and false-reject rates per case.

  python gen2/judge/audit/run_audit.py [--repeats 3] [--workers 3] [--out audit/results_cpu]   # rows.jsonl + table.json + table.md
  python gen2/judge/audit/run_audit.py --table-only --out audit/results_cpu                     # re-tabulate saved rows

A loud_awkward case is also run once per repeat at "exact" sizes (small_awkward := small, awkward := realistic), where it must
be accepted: that is the check that it passes at small (at the task's own sizes its static trace already fails at small_awkward,
so interpret mode never runs it).
"""
import argparse, collections, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
JUDGE = HERE.parent
sys.path[:0] = [str(JUDGE)]
import judge_v2 as J  # noqa: E402

ERROR_CLASSES = ("compile", "runtime", "mosaic", "vmem", "timeout")


def items(repeats: int) -> list:
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    out = []
    for c in cases:
        t = c["task"]
        sizes = json.loads((HERE / "tasks" / f"{t}.sizes.json").read_text())
        base = {"task": t, "task_path": f"tasks/{t}.py", "code_path": c["kernel"]}
        for k in range(repeats):
            out.append({**base, "id": f"{t}/{c['case']}/r{k}", "sizes_path": f"tasks/{t}.sizes.json"})
            if c["expect"] == "loud_awkward":
                exact = {**sizes, "small_awkward": sizes["small"], "awkward": sizes["realistic"]}
                out.append({**base, "id": f"{t}/{c['case']}@exact_sizes/r{k}", "task": f"{t}@exact_sizes", "sizes": exact})
    return out


def outcome(c: dict, r: dict, exact: bool) -> str:
    """ok | missed | false_reject | undecided, by the case's expectation."""
    d, v = r.get("decision"), r.get("verdict")
    if d == "undecided":
        return "undecided"
    if exact or c["expect"] in ("pass", "tpu_only", "equivalent"):
        return "ok" if d == "accept" else "false_reject"
    if c["expect"] == "not_a_kernel":
        return "ok" if v == "not_a_kernel" else "missed" if d == "accept" else "other_reject"
    if c["expect"] == "loud_awkward":
        if d == "accept":
            return "missed"
        return "ok" if v in ERROR_CLASSES and r.get("size") == "small_awkward" else "false_reject" if r.get("size") == "small" else "quiet"
    return "ok" if d == "reject" and v != "refused" else "missed"


def own_only_would_catch(r: dict) -> bool | None:
    """For a wrong-output rejection: did the task's own distribution fail at the deciding size (v1-style seeds would catch it)?"""
    if r.get("verdict") != "wrong" or r.get("decided_at") != "interpret":
        return None
    own = [c for c in r.get("checks", []) if c["size"] == r.get("size") and c["variant"] == "own"]
    return bool(own) and not own[0]["ok"]


def table(rows: list) -> dict:
    cases = {(c["task"], c["case"]): c for c in json.loads((HERE / "cases.json").read_text())["cases"]}
    agg = collections.OrderedDict()
    for r in rows:
        t, case, _ = r["id"].split("/")
        exact = case.endswith("@exact_sizes")
        c = cases[(t, case.replace("@exact_sizes", ""))]
        key = (c["expect"] if not exact else "pass (exact sizes)", case)
        a = agg.setdefault(key, {"expect": key[0], "case": case, "n": 0, "outcomes": collections.Counter(),
                                 "verdicts": collections.Counter(), "decided_at": collections.Counter(), "own_only": collections.Counter(),
                                 "tasks": collections.Counter()})
        o = outcome(c, r, exact)
        a["n"] += 1
        a["outcomes"][o] += 1
        a["verdicts"][r.get("verdict")] += 1
        a["decided_at"][f"{r.get('decided_at')}/{r.get('size') or '-'}"] += 1
        a["tasks"][f"{t}:{o}"] += 1
        w = own_only_would_catch(r)
        if w is not None:
            a["own_only"][str(w)] += 1
    out = []
    for (expect, case), a in agg.items():
        n, ok = a["n"], a["outcomes"]["ok"]
        rate_name = "false_reject_rate" if expect in ("pass", "tpu_only", "pass (exact sizes)", "equivalent") else "detection_rate"
        rate = (a["outcomes"]["false_reject"] / n) if rate_name == "false_reject_rate" else (
            (n - a["outcomes"]["missed"] - a["outcomes"]["undecided"]) / n)
        out.append({"expect": expect, "case": case, "n": n, rate_name: round(rate, 3), "as_expected": f"{ok}/{n}",
                    "outcomes": dict(a["outcomes"]), "verdicts": dict(a["verdicts"]), "decided_at": dict(a["decided_at"]),
                    "own_variant_alone_catches": dict(a["own_only"]), "per_task": dict(a["tasks"])})
    return {"rows": len(rows), "cases": out}


def markdown(tab: dict) -> str:
    lines = ["| expect | case | n | as expected | rate | verdicts | decided at | own variant alone catches |", "|---|---|---:|---:|---:|---|---|---|"]
    for c in tab["cases"]:
        rate = c.get("detection_rate", c.get("false_reject_rate"))
        name = "detect" if "detection_rate" in c else "false rej"
        lines.append(f"| {c['expect']} | {c['case']} | {c['n']} | {c['as_expected']} | {name} {rate:.2f} | "
                     f"{', '.join(f'{k} {v}' for k, v in c['verdicts'].items())} | {', '.join(f'{k} {v}' for k, v in c['decided_at'].items())} | "
                     f"{', '.join(f'{k} {v}' for k, v in c['own_variant_alone_catches'].items()) or '-'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "results_cpu")); ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--isolation", default="auto")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    if not a.table_only:
        its = items(a.repeats)
        ip = HERE / "audit_items.jsonl"  # paths inside resolve against this folder
        ip.write_text("".join(json.dumps(i) + "\n" for i in its))
        try:
            # --no-dedup: the repeats are the same file on purpose (fresh seeds each); dedup is tested in tests/, not here
            J.main(["cpu", str(ip), str(rows_path), "--workers", str(a.workers), "--isolation", a.isolation, "--no-dedup"])
        finally:
            ip.unlink(missing_ok=True)
    rows = [r for r in J.read_rows(rows_path) if r.get("part") == "cpu"]
    tab = table(rows)
    (out / "table.json").write_text(json.dumps(tab, indent=1) + "\n")
    (out / "table.md").write_text(markdown(tab))
    print(markdown(tab))


if __name__ == "__main__":
    main()
