"""G1 tables: join deviceless compile results to the chip verdicts and the CPU cascade's decisions in the pack. Pure Python.

  python3 -I analyze_g1.py PACK.json RESULTS.jsonl

New cascade: a CPU accept stands only if the deviceless compile succeeds; a deviceless failure rejects. A timeout or crash of
the compile leaves the item undecided (it would go to the chip).
"""
import collections, json, pathlib, sys

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent.parent / "cpu_judge")]
from analyze import CORRECT, pct, wilson  # noqa: E402

GO_CAUGHT, NARROW_CAUGHT, GO_FR, KILL_FR = 21, 13, 2, 3


def first_line(r: dict, n: int = 240) -> str:
    if r["verdict"] in ("timeout", "crash"):  # stderr opens with libtpu's host-discovery warnings, not the cause
        tail = [l for l in (r.get("stderr_tail") or "").splitlines() if l.strip()]
        return f"rc {r.get('rc')} after {r.get('wall_s')} s, peak RSS {r.get('peak_rss_mb')} MB; last stderr: {(tail or [''])[-1][:n]}"
    m = (r.get("msg") or r.get("reason") or r.get("stderr_tail") or "").strip()
    for key in ("Scoped allocation", "Ran out of memory", "error:", "Error"):
        i = m.find(key)
        if i >= 0:
            return m[i:i + n].replace("\n", " | ")
    return m[:n].replace("\n", " | ")


def main(pack_p: str, res_p: str) -> None:
    pack = {x["key"]: x for x in json.loads(pathlib.Path(pack_p).read_text())}
    res = {}
    for l in pathlib.Path(res_p).read_text().splitlines():
        r = json.loads(l)
        res[r["key"]] = r
    missing = sorted(set(pack) - set(res))
    its = [{**pack[k], "dl": res[k]} for k in pack if k in res]
    dv = lambda x: x["dl"]["verdict"]  # ok | fail | timeout | crash | not_run
    dcls = lambda x: f"fail:{x['dl'].get('cls')}" if dv(x) == "fail" else dv(x)

    print(f"# G1 deviceless compile, {len(its)} items joined, {len(missing)} without a result\n")
    print("## chip verdict x deviceless result\n")
    rows = collections.defaultdict(collections.Counter)
    for x in its:
        rows[x["chip"]][dcls(x)] += 1
    cols = sorted({c for r in rows.values() for c in r})
    print("| chip \\ deviceless | " + " | ".join(cols) + " | total |\n" + "|---" * (len(cols) + 2) + "|")
    for v in sorted(rows):
        print(f"| {v} | " + " | ".join(str(rows[v][c] or "") for c in cols) + f" | {sum(rows[v].values())} |")

    fa = [x for x in its if x["cpu_dec"] == "accept" and x["chip"] not in CORRECT]
    print(f"\n## 1. CPU false accepts ({len(fa)})\n")
    by = collections.defaultdict(collections.Counter)
    for x in fa:
        by[x["chip"]][dcls(x)] += 1
    for v, c in sorted(by.items()):
        print(f"- chip {v}: {sum(c.values())}; deviceless {dict(c)}")
    caught = [x for x in fa if x["chip"] in ("mosaic", "vmem") and dv(x) == "fail"]
    n_mv = sum(x["chip"] in ("mosaic", "vmem") for x in fa)
    print(f"- caught (Mosaic or VMEM chip failures that fail deviceless): {len(caught)} of {n_mv}")
    for x in fa:
        print(f"  - {x['key']} chip {x['chip']} -> {dcls(x)} ({x['dl'].get('wall_s')} s): {first_line(x['dl']) if dv(x) != 'ok' else ''}")
        if dv(x) != "ok" or x["chip"] != "timeout":
            print(f"      chip msg: {x['chip_msg'][-240:].replace(chr(10), ' | ')}")

    cor = [x for x in its if x["chip"] in CORRECT]
    fr = [x for x in cor if dv(x) == "fail"]
    print(f"\n## 2. false rejects: {len(fr)} of {len(cor)} chip-correct kernels fail deviceless; "
          f"other outcomes {dict(collections.Counter(dv(x) for x in cor))}\n")
    for x in fr:
        print(f"- {x['key']} ({x['chip']}, cpu {x['cpu_dec']}) at {x['dl'].get('stage')}: {x['dl'].get('error')}: {first_line(x['dl'], 600)}")

    cc = [x for x in its if x["chip"] == "compile" and x["chip_stage"] != "static" and not x["screen"]]
    print(f"\n## 3. executed chip compile failures: {len(cc)}; deviceless {dict(collections.Counter(dcls(x) for x in cc))}\n")
    for x in cc:
        if dv(x) != "fail":
            print(f"- AGREEMENT MISS {x['key']}: {dv(x)}; chip msg {x['chip_msg'][-200:]}")

    acc = [x for x in its if x["cpu_dec"] == "accept"]
    new = [x for x in acc if dv(x) == "ok"]
    und = [x for x in acc if dv(x) not in ("ok", "fail")]
    k0, k1 = sum(x["chip"] in CORRECT for x in acc), sum(x["chip"] in CORRECT for x in new)
    print(f"\n## 4. precision of a CPU accept\n\n- cascade: {k0} of {len(acc)} = {k0 / len(acc):.3f} {wilson(k0, len(acc))}")
    print(f"- cascade + deviceless compile: {k1} of {len(new)} = {k1 / len(new):.3f} {wilson(k1, len(new))}; "
          f"{len(und)} accepts left undecided by a compile timeout or crash")
    for x in new:
        if x["chip"] not in CORRECT:
            print(f"  - still a false accept: {x['key']} chip {x['chip']}")

    ran = [x for x in its if dv(x) != "not_run"]
    print(f"\n## 5. cost per item ({len(ran)} run)\n")
    for name, f in (("wall s (process)", lambda r: r.get("wall_s")), ("compile s", lambda r: r.get("compile_s")),
                    ("lower s", lambda r: r.get("lower_s")), ("peak RSS MB", lambda r: r.get("peak_rss_mb"))):
        xs = [f(x["dl"]) for x in ran]
        print(f"- {name}: n {sum(v is not None for v in xs)}, median {pct(xs, .5)}, p90 {pct(xs, .9)}, max {pct(xs, 1)}")
    for x in its:
        if dv(x) in ("not_run", "timeout", "crash"):
            print(f"- not decided: {x['key']} (chip {x['chip']}): {dv(x)}: {first_line(x['dl'], 160)}")
        elif dv(x) == "fail" and x["dl"].get("stage") in ("topology", "ref"):
            print(f"- harness failure: {x['key']} (chip {x['chip']}) at {x['dl']['stage']}: {first_line(x['dl'], 160)}")
    for k in missing:
        print(f"- no result: {k}")

    mv = len(caught)
    kill = mv <= NARROW_CAUGHT - 1 or len(fr) > KILL_FR
    verdict = ("Kill" if kill else "Go" if mv >= GO_CAUGHT and len(fr) <= GO_FR else "Narrow" if mv >= NARROW_CAUGHT else "Kill")
    print(f"\n## 6. G1 verdict: {verdict} (caught {mv} of {n_mv}; false rejects {len(fr)} of {len(cor)})"
          + ("; Kill on false rejects is conditional on no compiler flag fixing them" if len(fr) > KILL_FR else ""))


if __name__ == "__main__":
    main(*sys.argv[1:3])
