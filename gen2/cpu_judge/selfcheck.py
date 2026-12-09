"""Self-check: the CPU judge must reject planted bad cases and still accept one known-good kernel. Exit status 1 on any miss.

  python3 -I selfcheck.py

Fixtures are generation-one kernels already judged on the chip, taken by id from the labelled set (no kernel is written here):
each must end with the cascade decision listed, at the stage listed. One reference is broken on purpose (its text replaced by a
raise) to prove a harness failure abstains instead of passing. The screen's own planted lines run first.
"""
import pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import analyze, labelled, sandbox  # noqa: E402
from screen import screen  # noqa: E402

# (key, expected decision, expected deciding stage); each decision measured in results/fidelity_v0.jsonl on Nov 13 (report I, section 7)
FIXTURES = [
    ("gemma4_e4b-it-qat__modal:bare/12p_RMSNorm/t0", "reject", "screen"),  # chip compile: a syntax error, never executed
    ("gemma4_e4b-it-qat__modal:docs/42k_Gemm_Max_Subtract_GELU/t1", "reject", "static"),  # chip compile, out_specs/out_shape mismatch
    ("gemini-3.6-flash:docs/2p_GQA_Attention/t0", "undecided", "interpret"),  # the 34 GB reference that panicked the Mac: must not run
    ("gemini-3.6-flash:docs/22k_Conv2d_InstanceNorm_Divide/t0", "reject", "lower"),  # chip compile, caught by TPU lowering on CPU
    ("gemma4-e4b-lora__modal:bare/21k_Gemm_Divide_Sum_Scaling/t0", "reject", "interpret"),  # chip wrong, wrong in interpret mode
    ("gemini-3.6-flash:docs/26k_BMM_InstanceNorm_Sum_ResidualAdd_Multiply/t1", "accept", "interpret"),  # chip pass: must not be rejected
]


def judge(item: dict, ref: str | None = None) -> tuple:
    why = screen(item["code"])
    if why:  # never execute an unscreened kernel; a syntax error is the cascade's screen reject
        return ("reject", "screen", why) if why.startswith("syntax") else ("undecided", "screen", why)
    res = sandbox.run({"task": item["task"], "ref": ref or item["ref"], "code": item["code"], "mode": "chip",
                       "err_xla_chip": item.get("err_xla_chip"), "cpu_input_cap": 1e9}, 300)
    st = {r["stage"]: r for r in res["rows"]}
    st["screen"] = {"verdict": "ok"}
    if res["end"] == "memory" or res["peak_rss_gb"] > 3.5:  # the Nov 13 panic: a memory blow-up is a self-check failure
        return ("memory", "sandbox", f"peak {res['peak_rss_gb']} GB, end {res['end']}")
    return analyze.cascade(st)


def main() -> int:
    bad = 0
    r = subprocess.run([sys.executable, "-I", str(HERE / "screen.py")], capture_output=True, text=True)
    print("screen planted lines:", "ok" if r.returncode == 0 else "MISS " + r.stderr[-300:])
    bad += r.returncode != 0
    items = {x["key"]: x for x in labelled.all_items()}
    for key, want, where in FIXTURES:
        got = judge(items[key])
        ok = (got[0], got[1]) == (want, where)
        bad += not ok
        print(f"{'ok  ' if ok else 'MISS'} {key}: want {want}@{where}, got {got[0]}@{got[1]} ({got[2]})")
    pass_item = items[FIXTURES[-1][0]]
    got = judge(pass_item, ref="raise RuntimeError('planted: broken reference')\n")
    ok = got[0] == "undecided" and got[1] == "setup"
    bad += not ok
    print(f"{'ok  ' if ok else 'MISS'} broken reference on a chip-pass kernel: want undecided@setup (abstain), got {got[0]}@{got[1]}")
    print("SELF-CHECK", "PASSED" if not bad else f"FAILED ({bad} misses)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
