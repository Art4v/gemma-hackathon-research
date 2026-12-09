"""The CPU cascade as one production filter: screen, static, lowering, VMEM, interpret (reject-only). Prints one JSON row.

  python3 -I cascade.py KERNEL REF [--mode bf16|chip] [--timeout 300] [--all-stages]

KERNEL and REF are files (the candidate and the JAXBench-format reference). The kernel is AST-screened, then the stages run in
one fresh sandbox-exec child (sandbox.py: 4 GiB footprint cap, kill-all below 20% free memory; child.py: compile-time memory
pre-flight). The child stops at the first stage that decides (decide() on the rows so far), so a lowering failure never runs
interpret; later stages read not_reached in "verdicts". --all-stages runs every stage, as before; the decision is the same.
Row: {"decision": accept|reject|undecided, "stage", "error", "alarm", "verdicts", "wall_s", "peak_gb"}.

Decisions (report I sections 2, 4 and 9):
- reject: syntax error, static compile or not_a_kernel, lowering failure, VMEM estimate above the kernel's own vmem_limit_bytes
  or 32 MiB, interpret wrong or error. The error text of the deciding stage is kept.
- accept: lowered, under the VMEM limit, interpret correct. Accept means "send to the chip", never "correct": CPU precision is
  0.77 to 0.80 and the chip alone sees Mosaic compilation, real VMEM and speed.
- undecided: screen refusal, too_large, memory_cap, too_slow, crash, or any abstain. Also goes to the chip, never counts as pass.
Alarm: an abstain (the reference failed to load, the TPU lowering setup failed, the interpreter does not implement something) or a
child crash is a harness fault, not a kernel verdict. The row carries "alarm" and the exit status is 3.
"""
import argparse, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from screen import screen  # noqa: E402

VMEM_LIMIT = 32 * 2 ** 20  # v6e scoped VMEM default; 18 chip-vmem items over it, 0 of 114 chip-correct; 128 MiB catches 8 (report I section 4)
V6E_VMEM = 128 * 2 ** 20  # physical; a kernel's own limit cannot buy more than this
ALARM_EXIT = 3


def _text(row: dict) -> str:
    return row.get("msg") or row.get("reason") or ""


def decide(st: dict) -> dict:
    """{stage: row} from child.py (plus a 'screen' row) -> decision dict. Stages are read in pipeline order and the first one that
    decides wins, so an abstain after a decided stage (e.g. vmem 'no pallas_call' on a not_a_kernel item) raises no alarm."""
    def out(decision, stage, error="", alarm=""):
        return {"decision": decision, "stage": stage, "error": error, "alarm": alarm}

    sc = st.get("screen", {})
    if sc.get("verdict") == "skipped":
        return out("reject", "screen", sc["reason"]) if sc["reason"].startswith("syntax") else out("undecided", "screen", sc["reason"])
    for stage in ("setup", "static", "lower", "vmem", "interpret"):
        r = st.get(stage, {})
        v = r.get("verdict")
        if v in ("abstain", "crash"):
            return out("undecided", stage, _text(r) or r.get("stderr_tail", ""), f"{stage} {v}")
        if v in ("too_slow", "memory_cap", "too_large"):
            return out("undecided", stage, f"{v} {json.dumps({k: r[k] for k in ('est_bytes', 'peak_rss_gb', 'wall_s') if k in r})}")
        if v in (None, "not_reached"):  # no earlier stage decided, so a missing row is a harness fault
            return out("undecided", stage, v or "missing stage row", f"{stage} {v or 'missing'}")
        if stage == "static" and v in ("compile", "not_a_kernel"):
            return out("reject", stage, f"{v}: {r.get('error', '')} {_text(r)}".strip())
        if stage == "lower" and v == "fail":
            return out("reject", stage, f"{r.get('cls')}: {r.get('error')}: {_text(r)}")
        if stage == "vmem":
            limit = min(r.get("own_limit") or VMEM_LIMIT, V6E_VMEM)
            if r["total_bytes"] > limit:
                return out("reject", stage, f"VMEM estimate {r['total_bytes']} bytes above limit {limit}")
        if stage == "interpret":
            if v == "error":
                return out("reject", stage, f"{r.get('error')}: {_text(r)}")
            if v == "wrong":
                return out("reject", stage, f"wrong: err_kernel {r.get('err_kernel')}, err_xla_cpu {r.get('err_xla_cpu')}, "
                                            f"nonfinite {r.get('nonfinite')}")
            if v == "correct":
                return out("accept", stage)
            return out("undecided", stage, f"unknown interpret verdict {v}", f"interpret {v}")
    return out("undecided", "setup", "unreachable")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel"); ap.add_argument("ref")
    ap.add_argument("--mode", choices=("bf16", "chip"), default="bf16"); ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--all-stages", action="store_true", help="keep running after a stage decides (timing, fidelity rows)")
    a = ap.parse_args(argv)
    code, ref = pathlib.Path(a.kernel).read_text(), pathlib.Path(a.ref).read_text()
    why = screen(code)
    if why:  # never execute an unscreened kernel
        row = {**decide({"screen": {"verdict": "skipped", "reason": why}}), "verdicts": {"screen": "skipped"}}
    else:
        import sandbox  # ctypes on libSystem; only needed when something runs
        task = pathlib.Path(a.ref).parent.name if pathlib.Path(a.ref).name == "baseline.py" else pathlib.Path(a.ref).stem
        res = sandbox.run({"task": task, "ref": ref, "code": code, "mode": a.mode, "err_xla_chip": None, "cpu_input_cap": 1e9,
                           "early_exit": not a.all_stages}, a.timeout)
        import run  # rows_for names the stage a killed or crashed child was in, exactly as the fidelity rows did
        st = {r["stage"]: r for r in run.rows_for({}, a.mode, res)}
        st["screen"] = {"verdict": "ok"}
        row = {**decide(st), "verdicts": {k: v["verdict"] for k, v in st.items()}, "wall_s": res["wall_s"], "peak_gb": res["peak_rss_gb"]}
    print(json.dumps(row))
    if row["alarm"]:
        print(f"ALARM: {row['alarm']}: {row['error'][:300]}", file=sys.stderr)
        return ALARM_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
