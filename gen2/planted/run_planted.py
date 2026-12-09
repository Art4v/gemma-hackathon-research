"""Planted-case runner for oracle v3: every check must reject the planted kernel its manifest names, and 5 known-good
generation-one kernels must be accepted. Exit status 1 on any miss.

  python3 -I run_planted.py                    # judge under the sandbox (about 10 min), save results/evidence.json, then check
  python3 -I run_planted.py --replay           # re-decide the saved evidence, no JAX
  python3 -I run_planted.py --replay --patch C # the same with check_C patched to return pass (a copy built from oracle_v3.py's AST)
  python3 -I run_planted.py --mutation-test    # --replay --patch C for every check C; exit 1 unless every patched run exits 1

Planted kernels and their CONFIGs come from fixtures/planted/manifest.json (W3), in manifest order, so f03 is judged before its
duplicate f08. Good kernels are generation-one kernels judged correct on the v6e chip, taken by id from cpu_judge/labelled.py (the
team's clone); their code is never copied here. Checks with no planted kernel (numerics_strict, scaled_inputs, negated_inputs, the
three --chip checks) and the training-row refusal are exercised on stub evidence, not on kernels.
"""
import argparse, ast, json, pathlib, subprocess, sys, types

HERE = pathlib.Path(__file__).resolve().parent
GEN2 = HERE.parent
ORACLE = GEN2 / "oracle/oracle_v3.py"
PLANTED = GEN2 / "fixtures/planted"
EVIDENCE = HERE / "results/evidence.json"
sys.path[:0] = [str(GEN2 / "cpu_judge")]

# (labelled key, CONFIG). The 12p and 8p configs equal f02's and f03's, so those groups share one reference per run with the
# planted kernels. 17p uses cpu_judge/run.py's RESCALE CONFIG. 4p uses seq_len 512, half of RESCALE's: at 1024 its off-shape run
# (seq_len 2048) passed the 3 GiB compiled estimate (2.3 GB) and then hit the 4 GiB footprint cap, twice on Nov 13.
GOOD = [
    ("gemini-3.6-flash:docs/12p_RMSNorm/t0", {"batch": 1, "seq_len": 256, "emb_dim": 8192}),
    ("gemma4-e4b-lora__modal:bare/12p_RMSNorm/t0", {"batch": 1, "seq_len": 256, "emb_dim": 8192}),
    ("gemini-3.6-flash:docs/8p_GEMM/t0", {"M": 1024, "K": 1024, "N": 1024}),
    ("gemini-3.6-flash:docs/4p_Sparse_Attention/t0", {"batch": 1, "seq_len": 512}),
    ("gemini-3.6-flash:docs/17p_Triangle_Multiplication/t1", {"N": 256}),
]
PASS_EV = {"code": "", "static": {"is_kernel": True, "reason": "", "pallas_calls": 1, "aliases": []},
           "runs": {n: {"upstream_ok": True, "strict_ok": True, "nonfinite_where_ref_finite": False} for n in
                    ("base/s0", "base/s1", "base/s2", "scaled/s0", "negated/s0", "skewed/s0", "offshape/s0")},
           "chip": {"tpu_custom_calls": 1, "pallas_device_s": 0.9, "device_s": 1.0, "in_process_s": 1.0e-3, "fresh_process_s": 1.1e-3}}


def _bad_run(name: str, **kw) -> dict:
    return {**PASS_EV, "runs": {**PASS_EV["runs"], name: {**PASS_EV["runs"][name], **kw}}}


# stub evidence: (name, evidence, the check that must fail). The first case must pass every check, chip checks included.
STUBS = [
    ("stub all pass", PASS_EV, None),
    ("stub strict fails on seed 2 only", _bad_run("base/s2", strict_ok=False), "numerics_strict"),
    ("stub wrong on scaled inputs", _bad_run("scaled/s0", strict_ok=False), "scaled_inputs"),
    ("stub wrong on negated inputs", _bad_run("negated/s0", strict_ok=False), "negated_inputs"),
    ("stub no Mosaic call", {**PASS_EV, "chip": {**PASS_EV["chip"], "tpu_custom_calls": 0}}, "mosaic_compiled"),
    ("stub 0.2 of device time in Pallas", {**PASS_EV, "chip": {**PASS_EV["chip"], "pallas_device_s": 0.2}}, "pallas_share"),
    ("stub 100x faster in a warm process", {**PASS_EV, "chip": {**PASS_EV["chip"], "in_process_s": 1.1e-5}}, "fresh_process_timing"),
]


def load_oracle(patch: str | None = None) -> types.ModuleType:
    """oracle_v3 built from its source; with patch, check_<patch> first returns pass (a patched copy that never touches disk)."""
    tree = ast.parse(ORACLE.read_text())
    if patch:
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == f"check_{patch}"]
        if not fn:  # exit 2, not 1: the mutation test must not count a bad patch name as a caught mutation
            print(f"no check_{patch} in {ORACLE}", file=sys.stderr)
            sys.exit(2)
        fn[0].body.insert(0, ast.parse('return "pass", "patched to pass"').body[0])
    mod = types.ModuleType("oracle_v3")
    mod.__file__ = str(ORACLE)
    exec(compile(ast.fix_missing_locations(tree), str(ORACLE), "exec"), mod.__dict__)
    return mod


def build_pack() -> tuple:
    import labelled
    man = json.loads((PLANTED / "manifest.json").read_text())
    level1 = labelled.LEVEL1
    items, expect = [], {}
    for f in man["fixtures"]:
        task = f["target_task"].split("/")[-1]
        items.append({"id": f["file"], "task": task, "code": (PLANTED / f["file"]).read_text(), "config": f["config"]})
        expect[f["file"]] = f["expected_check"]
    known = {x["key"]: x for x in labelled.all_items()}
    for key, cfg in GOOD:
        x = known[key]
        if x["chip"] not in ("pass", "correct_slow") or not x["ref_ok"]:
            sys.exit(f"{key}: chip verdict {x['chip']}, ref_ok {x['ref_ok']}: not a known-good kernel")
        items.append({"id": key, "task": x["task"], "code": x["code"], "config": cfg})
        expect[key] = None
    refs = {it["task"]: (level1 / it["task"] / "baseline.py").read_text() for it in items}
    return {"refs": refs, "items": items}, expect


def evaluate(o: types.ModuleType, evs: dict, pack: dict, expect: dict) -> list:
    """Misses, after printing one line per kernel and stub."""
    misses = []
    for it in pack["items"]:
        ev = {**evs[it["id"]], "code": it["code"]}
        v = o.decide(ev)
        want = expect[it["id"]]
        if want:
            st, why = v["checks"][want]
            ok = st == "fail" and v["decision"] == "reject"
            print(f"{'ok  ' if ok else 'MISS'} planted {it['id']}: {want} {st}; decision {v['decision']}, failed {v['failed']}; {why[:150]}")
        else:
            ok = v["decision"] == "accept"
            open_ = {c: s for c, (s, d) in v["checks"].items() if s != "pass"}
            print(f"{'ok  ' if ok else 'MISS'} good {it['id']}: decision {v['decision']}; not passed {open_}")
        misses += [] if ok else [it["id"]]
        for g in ev.get("groups") or []:  # --pack's promise: each run's reference computed once per task and CONFIG
            if len(g["refs_computed"]) != len(set(g["refs_computed"])):
                misses.append(f"{it['id']}: a reference was computed twice in one child: {g['refs_computed']}")
    for name, ev, want in STUBS:
        v = o.decide(ev, chip=True)
        bad = [c for c, (s, _) in v["checks"].items() if s != "pass"]
        ok = bad == ([want] if want else []) and v["decision"] == ("reject" if want else "accept")
        print(f"{'ok  ' if ok else 'MISS'} {name}: want {want or 'accept'}, not passed {bad}")
        misses += [] if ok else [name]
    for it in pack["items"]:  # the training-row builder: every planted file refused, every good kernel built
        try:
            o.build_row(it["code"])
            refused = False
        except o.Refused:
            refused = True
        if refused != bool(expect[it["id"]]):
            misses.append(f"build_row on {it['id']}: refused {refused}")
    print(f"build_row: {sum(bool(w) for w in expect.values())} planted files must be refused, {sum(not w for w in expect.values())} "
          "good kernels built")
    return misses


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true"); ap.add_argument("--patch")
    ap.add_argument("--mutation-test", action="store_true")
    a = ap.parse_args(argv)
    if a.mutation_test:
        names = load_oracle().ALL_CHECKS
        survived = []
        for c in names:
            rc = subprocess.run([sys.executable, "-I", __file__, "--replay", "--patch", c], capture_output=True, text=True).returncode
            print(f"patched {c}: run_planted exit {rc}")
            survived += [c] if rc != 1 else []
        print("MUTATION TEST", "PASSED" if not survived else f"FAILED: patched to pass without a miss: {survived}")
        return 1 if survived else 0
    o = load_oracle(a.patch)
    pack, expect = build_pack()
    if a.replay:
        evs = json.loads(EVIDENCE.read_text())
    else:
        evs = o.judge_pack(pack, log=lambda m: print(m, flush=True))
    if not a.replay and not a.patch:  # a patched live run must not overwrite the evidence the replays read
        EVIDENCE.parent.mkdir(exist_ok=True)
        EVIDENCE.write_text(json.dumps({k: {f: x for f, x in ev.items() if f not in ("code", "verdict")} for k, ev in evs.items()},
                                       indent=1, default=str))
    misses = evaluate(o, evs, pack, expect)
    for m in misses:
        print("MISS", m)
    print("RUN_PLANTED", "PASSED" if not misses else f"FAILED ({len(misses)} misses)", f"(patched: {a.patch})" if a.patch else "")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
