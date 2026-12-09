"""Tables for the fidelity report from results/fidelity_v0.jsonl.   python3 -I analyze.py [PATH]

Cascade (mode chip): reject if the screen finds a syntax error, stage 1 says compile or not_a_kernel, stage 2 fails, the VMEM
estimate is above 128 MiB (the plan's rule) or interpret says wrong or error; accept ("CPU says correct") if stages 1-2 pass and
interpret says correct; anything else (abstain, too slow, too large, memory cap, screen skip) is undecided and would go to the chip.
"""
import collections, json, math, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
CORRECT = {"pass", "correct_slow"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if not n:
        return (None, None)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def load(path: pathlib.Path) -> dict:
    """{(key, mode): {stage: row}}."""
    out = collections.defaultdict(dict)
    for r in map(json.loads, path.read_text().splitlines()):
        out[(r["key"], r["mode"])][r["stage"]] = r
    return out


def cascade(st: dict) -> tuple:
    """(decision, deciding stage, reason) for one item."""
    sc = st.get("screen", {})
    if sc.get("verdict") == "skipped":
        return ("reject", "screen", sc["reason"]) if sc["reason"].startswith("syntax") else ("undecided", "screen", sc["reason"])
    if st.get("setup", {}).get("verdict") != "ok":
        return ("undecided", "setup", st.get("setup", {}).get("verdict"))
    s1 = st["static"]
    if s1["verdict"] in ("compile", "not_a_kernel"):
        return ("reject", "static", s1["verdict"])
    if s1["verdict"] != "static_ok":
        return ("undecided", "static", s1["verdict"])
    s2 = st.get("lower", {})
    if s2.get("verdict") == "fail":
        return ("reject", "lower", s2.get("cls"))
    vm = st.get("vmem", {})
    if vm.get("over_physical"):
        return ("reject", "vmem", "above 128 MiB")
    s3 = st.get("interpret", {})
    if s3.get("verdict") in ("wrong", "error"):
        return ("reject", "interpret", s3["verdict"])
    if s3.get("verdict") == "correct" and s2.get("verdict") == "lowered":
        return ("accept", "interpret", "correct")
    return ("undecided", "interpret" if s2.get("verdict") == "lowered" else "lower", s3.get("verdict") or s2.get("verdict"))


def table(items: list, col) -> str:
    rows = collections.defaultdict(collections.Counter)
    for it in items:
        rows[it["chip"]][col(it)] += 1
    cols = sorted({c for r in rows.values() for c in r})
    lines = ["| chip \\ cpu | " + " | ".join(cols) + " | total |", "|---" * (len(cols) + 2) + "|"]
    for v in sorted(rows):
        lines.append(f"| {v} | " + " | ".join(str(rows[v][c] or "") for c in cols) + f" | {sum(rows[v].values())} |")
    return "\n".join(lines)


def pct(xs: list, q: float):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2) if xs else None


def summary(its: list, meta: dict, src: str, dk: str) -> None:
    """Precision of 'CPU says correct', false rejects and accepts, and chip judgements per chip-correct kernel for decision dk."""
    acc = [x for x in its if x[dk] == "accept"]
    k = sum(x["chip"] in CORRECT for x in acc)
    print(f"CPU says correct: {len(acc)}; chip correct among them {k}; precision {k / len(acc) if acc else None} wilson95 {wilson(k, len(acc))}")
    cor = [x for x in its if x["chip"] in CORRECT]
    print(f"chip correct: {len(cor)}; CPU accept {sum(x[dk] == 'accept' for x in cor)}, reject {sum(x[dk] == 'reject' for x in cor)}, "
          f"undecided {sum(x[dk] == 'undecided' for x in cor)}")
    for x in cor:
        if x[dk] == "reject":
            s = x["st"].get(x["where"], {})
            print(f"  FALSE REJECT {x['key']} ({x['chip']}) at {x['where']}: {x['why']}: {(s.get('msg') or s.get('reason') or '')[:300]}")
    for x in acc:
        if x["chip"] not in CORRECT:
            s3 = x["st"]["interpret"]
            print(f"  CPU-CORRECT, CHIP {x['chip']} {x['key']}: err_kernel {s3.get('err_kernel')} chip bad seeds {x['m'].get('chip_bad_seeds')} "
                  f"chip msg {x['m'].get('chip_msg', '')[:200]}")
    # population weights: each sampled item stands for its (chip verdict, static-or-not) stratum in the full labelled set
    pop = collections.Counter((m["chip"], m.get("chip_stage") == "static") for m in meta.values() if (m["key"].startswith("kimi:")) == (src == "kimi"))
    smp = collections.Counter((x["chip"], x["chip_stage"] == "static") for x in its)
    w = lambda x: pop[(x["chip"], x["chip_stage"] == "static")] / smp[(x["chip"], x["chip_stage"] == "static")]
    acc_w, acc_ok_w = sum(w(x) for x in acc), sum(w(x) for x in acc if x["chip"] in CORRECT)
    und_w = sum(w(x) for x in its if x[dk] == "undecided")
    tot_w, cor_w = sum(w(x) for x in its), sum(w(x) for x in its if x["chip"] in CORRECT)
    print(f"population-weighted ({int(tot_w)} attempts): chip-correct share {cor_w / tot_w:.3f}; CPU accept share {acc_w / tot_w:.3f}, precision "
          f"{acc_ok_w / acc_w if acc_w else float('nan'):.3f}; undecided share {und_w / tot_w:.3f}")
    print(f"  chip judgements per chip-correct kernel: no cascade {tot_w / cor_w:.2f}; cascade, chip judges accepted + undecided "
          f"{(acc_w + und_w) / cor_w:.2f}; chip judges accepted only {acc_w / acc_ok_w if acc_ok_w else float('nan'):.2f} "
          f"(recall {acc_ok_w / cor_w:.3f})")

def report(path: pathlib.Path) -> None:
    data = load(path)
    sys.path[:0] = [str(HERE)]
    import labelled
    meta = {x["key"]: x for x in labelled.all_items()}
    try:
        import kimi
        meta.update({x["key"]: x for x in kimi.all_items()})
    except Exception as e:  # noqa: BLE001  the Kimi archive is optional for the JAXBench tables
        print("kimi metadata unavailable:", e)
    items = []
    for (key, mode), st in data.items():
        m = meta.get(key, {})
        dec, where, why = cascade(st)
        g = lambda s, k="verdict": st.get(s, {}).get(k)
        items.append({"key": key, "mode": mode, "chip": m.get("chip"), "chip_stage": m.get("chip_stage"), "src": "kimi" if key.startswith("kimi:") else "jaxbench",
                      "screen": g("screen"), "static": g("static"), "lower": g("lower") if g("lower") != "fail" else f"fail:{g('lower', 'cls')}",
                      "vmem": g("vmem"), "interpret": g("interpret"), "dec": dec, "where": where, "why": why, "st": st, "m": m})
    small = [x for x in items if x["mode"] == "small"]
    small_dec = {x["key"]: x["dec"] for x in small if x["screen"] != "rescale_blocked"}
    if small:
        print(f"\n## rescaled runs (mode small): {len(small)} items, tasks above the 1 GB CPU cap shrunk through CONFIG\n")
        print(table(small, lambda x: f"{x['dec']}@{x['where']}" if x["screen"] != "rescale_blocked" else "blocked"))
    for src in ("jaxbench", "kimi"):
        its = [x for x in items if x["src"] == src and x["mode"] == "chip"]
        if not its:
            continue
        print(f"\n## {src}: {len(its)} items, mode chip\n")
        for name, col in (("screen", lambda x: x["screen"]), ("stage 1 static", lambda x: x["static"] or "-"), ("stage 2 lower", lambda x: x["lower"] or "-"),
                          ("stage 4 vmem (32 MiB scoped or own limit)", lambda x: x["vmem"] or "-"), ("stage 3 interpret", lambda x: x["interpret"] or "-"),
                          ("cascade", lambda x: x["dec"]), ("cascade, deciding stage", lambda x: f"{x['dec']}@{x['where']}")):
            print(f"### {name}\n\n{table(its, col)}\n")
        for x in its:
            sm = small_dec.get(x["key"])
            x["dec_small"] = sm if x["dec"] == "undecided" and sm and sm != "undecided" else x["dec"]
            x["dec_scoped"] = "reject" if x["dec"] == "accept" and x["vmem"] == "over" else x["dec"]
        print(f"### cascade with rescaled runs filling undecided items\n\n{table(its, lambda x: x['dec_small'])}\n")
        for dk, label in (("dec", "cascade"), ("dec_small", "cascade + rescaled runs"), ("dec_scoped", "cascade + reject above the 32 MiB scoped limit")):
            print(f"#### {label}\n")
            summary(its, meta, src, dk)
        print("\n### seconds per stage (median, p90) and ends\n")
        for s in ("setup", "static", "lower", "vmem", "interpret"):
            xs = [x["st"].get(s, {}).get("s") for x in its]
            ends = collections.Counter(x["st"].get(s, {}).get("verdict") for x in its if x["st"].get(s, {}).get("verdict") in ("too_slow", "memory_cap", "too_large", "crash"))
            print(f"- {s}: n {sum(v is not None for v in xs)}, median {pct(xs, .5)}, p90 {pct(xs, .9)}, max {pct(xs, 1)}; {dict(ends)}")
        walls = [x["st"].get("interpret", {}).get("wall_s") for x in its]
        print(f"- whole process: median {pct(walls, .5)} s, p90 {pct(walls, .9)} s")
    import re
    print("\n## VMEM estimate against the chip's own numbers (chip vmem rows quoting 'Scoped allocation with size X and limit Y')\n")
    for x in items:
        m = re.search(r"Scoped allocation with size ([\d.]+)M and limit ([\d.]+)M", x["m"].get("chip_msg", ""))
        vm = x["st"].get("vmem", {})
        if x["mode"] == "chip" and m and vm.get("total_bytes"):
            print(f"- {x['key']}: chip {m.group(1)} MiB (limit {m.group(2)}), estimate {vm['total_bytes'] / 2 ** 20:.2f} MiB "
                  f"(ratio {vm['total_bytes'] / 2 ** 20 / float(m.group(1)):.2f}), estimate says {vm['verdict']}")
    bf = {x["key"]: x for x in items if x["mode"] == "bf16"}
    ch = {x["key"]: x for x in items if x["mode"] == "chip"}
    both = [k for k in bf if k in ch]
    if both:
        print(f"\n## bf16 (upstream inputs) against the chip-dtype run, {len(both)} k-task items\n")
        print(table([{**ch[k], "chip": f"{ch[k]['chip']} | cpu-f32 {ch[k]['dec']}"} for k in both], lambda x: "bf16 " + bf[x["key"]]["dec"]))
        flips = [k for k in both if ch[k]["dec"] != bf[k]["dec"]]
        for k in flips:
            print(f"  FLIP {k}: f32 {ch[k]['dec']}@{ch[k]['where']} -> bf16 {bf[k]['dec']}@{bf[k]['where']} ({bf[k]['why']}); "
                  f"err {bf[k]['st'].get('interpret', {}).get('err_kernel')}")
        up = [x for x in bf.values() if x["interpret"] in ("correct", "wrong")]
        print(f"  bf16 interpret rows: {len(up)}; upstream rule (allclose vs CPU XLA on bf16) agrees with the team rule on "
              f"{sum((x['st']['interpret']['upstream_ok']) == (x['interpret'] == 'correct') for x in up)}")


if __name__ == "__main__":
    report(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/fidelity_v0.jsonl")
