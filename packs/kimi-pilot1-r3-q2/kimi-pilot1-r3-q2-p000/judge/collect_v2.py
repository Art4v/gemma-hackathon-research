"""Collect a judge v2 TPU pack's rows, resolve re-runs, check them against MANIFEST.json, and summarise.

  python judge/collect_v2.py PACK_DIR            -> PACK_DIR/verdicts/<round>.jsonl, final/<round>.jsonl, summary.json; exit 1 unless valid

Rows are read from shards/*.jsonl (never only results/: a process that judged everything and was then killed leaves its rows only
there, crashloop.py's Nov 11 lesson). Per id: halt_victim rows never count; a row from an alone re-run (shards/alone.jsonl, written
by crashloop_v2.py) overrides the shard rows; otherwise the last row wins. Valid: every manifest item has exactly one resolved row,
every row carries the manifest's judge_sha. Duplicates whose CPU rows are in cpu_rows.jsonl inherit their original's
verdict and speed (judge_v2.inherit) in verdicts/ and final/. oracle_v3's speed checks are applied here (judge_v2.gate_speed: pallas_share from
the row, fresh_process_timing against shards/fresh.jsonl). verdicts/ gets the TPU rows (what the Kimi runner's adapter reads); final/ gets the
combined CPU + TPU rows when the pack carries cpu_rows.jsonl. Pure: no JAX.
"""
import collections, json, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402


def _rows(p: pathlib.Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")] if p.exists() else []


def resolve(shard_rows: list, alone_rows: list) -> dict:
    out = {}
    for r in shard_rows:
        if not r.get("meta") and "id" in r and r.get("verdict") != "halt_victim":
            out[r["id"]] = r
    for r in alone_rows:
        if not r.get("meta") and "id" in r and r.get("verdict") != "halt_victim":
            out[r["id"]] = {**r, "alone": True}
    return out


def _reason(why: str) -> str:
    if not why:
        return "used"
    if why.startswith("skipped at build"):
        return "skipped at build (over --max-output-gb)"
    if "inputs differ" in why:
        return "inputs differ from the prebuilt ones"
    if "FileNotFoundError" in why or "missing" in why:
        return "no prebuilt file (size not built)"
    if "sha256 differs" in why:
        return "hash mismatch"
    if why == "no prebuilt answer":
        return "no prebuilt references given"
    return "other: " + why[:80]


def validation(rows: list) -> dict | None:
    """--validate-refs / --refs: every check carries the verdict against the chip's precise answer (ok) and, where a prebuilt
    (CPU) answer was usable, against it too (ok_alt). Reports the largest difference between the two answers, the checks that
    disagree, the items whose verdict would change, and for every (size, variant) reference why a prebuilt answer was or was
    not used (skipped entries included). None when no prebuilt references were in play."""
    alt = [c for r in rows for c in r.get("checks") or [] if "ok_alt" in c]
    why = collections.Counter()
    for r in rows:
        for size, per in (r.get("inputs") or {}).items():
            for v, x in per.items():
                if isinstance(x, dict) and "ref_source" in x:
                    why[f"{size}: {_reason(x.get('ref_source_why', ''))}"] += 1
    if not alt and not any("used" not in k and "no prebuilt references given" not in k for k in why):
        return None
    diffs = [c["alt_vs_key_rel_diff"] for c in alt if c.get("alt_vs_key_rel_diff") is not None]
    flip = sorted({r["id"] for r in rows for c in r.get("checks") or [] if "ok_alt" in c and c["ok_alt"] != c["ok"]})
    return {"checks": len(alt), "checks_disagree": sum(c["ok_alt"] != c["ok"] for c in alt),
            "max_rel_diff_cpu_vs_chip_answer": max(diffs) if diffs else None, "items_verdict_would_change": flip,
            "all_verdicts_match": (not flip) if alt else None, "prebuilt_use_by_size": dict(sorted(why.items()))}


def check(pack: pathlib.Path) -> tuple:
    pack = pathlib.Path(pack)
    m = json.loads((pack / "MANIFEST.json").read_text())
    shard_rows = [r for f in sorted((pack / "shards").glob("*of*.jsonl")) for r in _rows(f)]
    alone = _rows(pack / "shards" / "alone.jsonl")
    res = resolve(shard_rows, alone)
    fresh = {r["id"]: r for r in _rows(pack / "shards" / "fresh.jsonl") if not r.get("meta") and "id" in r}
    res = {i: J.gate_speed(r, fresh.get(i)) for i, r in res.items()}
    want = [i["id"] for i in m["items"]]
    victims = collections.Counter(r["id"] for r in shard_rows if r.get("verdict") == "halt_victim")
    s = {"round": m["round"], "pack_id": m["pack_id"], "judge_sha": m["judge_sha"], "n_items": len(want), "n_rows": len(res),
         "missing": [i for i in want if i not in res], "unexpected": sorted(i for i in res if i not in set(want)),
         "judge_sha_mismatch": sorted(i for i, r in res.items() if r.get("judge_sha") != m["judge_sha"]),
         "halt_victim_rows_dropped": sum(victims.values()),
         "alone_reruns": sum(1 for r in alone if not r.get("meta"))}
    s["valid"] = bool(res) and not any(s[k] for k in ("missing", "unexpected", "judge_sha_mismatch"))
    rows = [res[i] for i in want if i in res]
    corr = [r for r in rows if r.get("verdict") == "correct"]
    sp = [r["speedup_vs_xla"] for r in corr if r.get("speedup_vs_xla") is not None]
    sp1 = [r["speed_vs_xla_v1"] for r in corr if r.get("speed_vs_xla_v1") is not None]
    by_dtype = collections.defaultdict(list)
    for r in corr:
        if r.get("speedup_vs_xla") is not None:
            by_dtype[r.get("speed_dtype")].append(r["speedup_vs_xla"])
    jb = collections.Counter((r.get("verdict") == "correct", (r.get("jaxbench") or {}).get("by_size") and
                              all(v.get("correct") for v in r["jaxbench"]["by_size"].values())) for r in rows)
    s.update(verdicts=dict(sorted(collections.Counter(r.get("verdict") for r in rows).items())), n_correct=len(corr),
             n_pass_0p7=sum(bool(r.get("pass")) for r in rows), median_speedup_correct=statistics.median(sp) if sp else None,
             median_speedup_v1_correct=statistics.median(sp1) if sp1 else None,
             median_speedup_by_dtype={k: statistics.median(v) for k, v in by_dtype.items()},
             timing_methods=dict(collections.Counter(r.get("timing_method") for r in corr)),
             speed_checks={k: dict(collections.Counter((r.get(k) or {}).get("status") for r in corr)) for k in
                           ("pallas_share", "fresh_process_timing")},
             n_speed_gated=sum(bool(r.get("speed_gated_by")) for r in corr),
             ref_source=dict(collections.Counter(src for r in rows for per in (r.get("ref_source") or {}).values()
                                                 for src in per.values())),
             validate_refs=validation(rows),
             strict_vs_jaxbench={f"strict={a} jaxbench={b}": n for (a, b), n in sorted(jb.items(), key=str)})
    return s, rows


def main(argv=None) -> None:
    pack = pathlib.Path((argv or sys.argv[1:])[0])
    s, rows = check(pack)
    m = json.loads((pack / "MANIFEST.json").read_text())
    (pack / "verdicts").mkdir(exist_ok=True)
    name = m["pack_id"]
    cpu_path = pack / "cpu_rows.jsonl"
    cpu = {r["id"]: r for r in _rows(cpu_path)} if cpu_path.exists() else {}
    # duplicates of packed candidates (make_pack_v2 puts their CPU rows in cpu_rows.jsonl) inherit the original's verdict and
    # speed: in verdicts/ (the TPU rows the Kimi runner reads) and in final/
    by_id = {r["id"]: r for r in rows}
    dups = [r for r in cpu.values() if r.get("verdict") == "duplicate" and r.get("duplicate_of") in by_id]
    tpu_rows = rows + [J.inherit({**d, "part": "tpu"}, by_id[d["duplicate_of"]]) for d in dups]
    (pack / "verdicts" / f"{name}.jsonl").write_text("".join(json.dumps(J.contract(r)) + "\n" for r in tpu_rows))
    if cpu:
        final = {r["id"]: J.combine(cpu.get(r["id"]), r) for r in rows}
        final.update({d["id"]: {**d, "part": "final"} for d in dups})
        final = J.inherit_duplicates(final)
        (pack / "final").mkdir(exist_ok=True)
        (pack / "final" / f"{name}.jsonl").write_text("".join(json.dumps(J.contract(final[i])) + "\n" for i in sorted(final)))
    (pack / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    sys.exit(0 if s["valid"] else 1)


if __name__ == "__main__":
    main()
