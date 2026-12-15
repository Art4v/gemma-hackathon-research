"""Stage 2 pool filter (issue #5 comment 7722658503): measure each task's reference on a CPU host before its candidates are
packed, and exclude the tasks whose reference the TPU half cannot carry. finaltanh is the case: its judge process reached about
178 GB host RSS on a v6e-1 host with 172 GB (killed twice, round 3) and its reference hit the judge's timeout at awkward
(round 2), while the sizes.json estimate was 22.3e9 bytes (it counts chip bytes only).

  python3 gen2/judge/ref_cost.py ITEMS.jsonl OUT.json [--sizes realistic awkward] [--max-rss-gb 64] [--timeout 900]
  python3 gen2/judge/make_pack_v2.py ITEMS.jsonl PACK_DIR ... --exclude-tasks OUT.json

ITEMS.jsonl: judge items or Kimi candidates (judge_v2.load_items; for a pool with no candidates yet, items with "code": "").
Per task, one fresh process under sandbox_v2's RSS watchdog (not its sandbox: the task modules are ours, not model-written) runs
core_v2.reference(), the function the chip runs, on the CPU backend at each size in turn, keeping every size's reference as
tpu_v2's TaskState does. One task at a time: a large reference may need the whole host.

Measures: the process tree's peak RSS over all sizes (polled every 0.1 s; the process is killed at --max-rss-gb, or when the
host's available memory drops under 20%), and wall time per size. A task is excluded when it is killed for memory, a size
takes longer than --timeout, or the reference raises; the reason is recorded.
Does not measure: chip time (XLA:CPU and the v6e differ per op, so the CPU wall time is only a proxy for the chip's 900 s
alarm, pessimistic for matmul-heavy references), HBM, the candidate's own memory, libtpu's host memory, or the round cache's
disk use. The RSS includes XLA:CPU's temporaries, which live in HBM on the chip, so it overstates the chip host's share for a
reference whose temporaries dominate its outputs.

OUT.json: {"settings", "tasks": {task: {"keep", "why", "end", "rc", "peak_rss_gb", "sizes": {size: {"wall_s", "peak_rss_gb"}}}},
"excluded": {task: why}}, written after every task; resumable (tasks already in OUT.json are not measured again).
Pack tooling: not in judge_v2.JUDGE_FILES, so it does not change judge_sha.
"""
import argparse, json, pathlib, resource, shutil, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402

START_S = 120  # interpreter and JAX start-up, on top of --timeout per size


def decide(sizes: list, lines: list, res: dict, max_rss_gb: float, timeout_s: float, err: str = "") -> dict:
    """The keep/exclude decision from the child's per-size lines and sandbox_v2._spawn's result. Pure."""
    per = {l["size"]: {"wall_s": l["wall_s"], "peak_rss_gb": l["peak_rss_gb"]} for l in lines if "wall_s" in l}
    failed = next((l for l in lines if "error" in l), None)
    at = next((s for s in sizes if s not in per), None)
    if res["end"] == "memory":
        why = (f"reference over {max_rss_gb} GB host RSS at {at}" if res["peak_rss_gb"] > max_rss_gb
               else f"host memory ran low at {at} ({res['peak_rss_gb']} GB RSS)")
    elif res["end"] == "timeout":
        why = f"reference over {timeout_s} s at {at}"
    elif failed:
        why = f"reference failed at {failed['size']}: {failed['error']}"
    elif at or res["rc"]:
        why = f"process ended ({res['rc']}) before {at}: {err[-300:]}"
    else:
        slow = next((s for s in sizes if per[s]["wall_s"] > timeout_s), None)
        why = f"reference took {per[slow]['wall_s']} s at {slow} > {timeout_s} s" if slow else ""
    return {"keep": not why, "why": why, "end": res["end"], "rc": res["rc"], "peak_rss_gb": res["peak_rss_gb"], "sizes": per}


def measure(item: dict, sizes: list, max_rss_gb: float, timeout_s: float) -> dict:
    import sandbox_v2
    scratch = tempfile.mkdtemp(prefix="jv2_refcost_")
    try:
        pathlib.Path(scratch, "payload.json").write_text(json.dumps({k: item[k] for k in ("task", "task_code", "sizes")} | {"which": sizes}))
        res = sandbox_v2._spawn([sys.executable, str(HERE / "ref_cost.py"), "--child"], scratch, f"{scratch}/payload.json",
                                timeout_s * len(sizes) + START_S, int(max_rss_gb * 2 ** 20))
        lines = [json.loads(l) for l in open(f"{scratch}/out") if l.startswith("{")]
        err = pathlib.Path(scratch, "err").read_text(errors="replace")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return decide(sizes, lines, res, max_rss_gb, timeout_s, err)


def child() -> None:
    """One task's reference at each size in turn, every reference kept (as tpu_v2's TaskState); one line per size."""
    p = json.loads(sys.stdin.read())
    import core_v2 as C
    import inputs_v2 as iv
    C.init(cpu=True)
    task = C.Task(p["task"], p["task_code"], p["sizes"])
    seeds, kept = iv.fresh_seeds(p["which"]), []
    per_gb = 2 ** 30 if sys.platform == "darwin" else 2 ** 20  # ru_maxrss: bytes on macOS, KiB on Linux
    for s in p["which"]:
        t0 = time.time()
        try:
            kept.append(C.reference(task, s, seeds[s], check_determinism=not kept))
        except Exception as e:  # noqa: BLE001  the reference's failure is the finding
            print(json.dumps({"size": s, "error": f"{type(e).__name__}: {C.bound(str(e))[:500]}"}), flush=True)
            return
        print(json.dumps({"size": s, "wall_s": round(time.time() - t0, 2),
                          "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / per_gb, 2)}), flush=True)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--child"]:
        return child()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--sizes", nargs="*", default=["realistic", "awkward"], help="the sizes the chip computes a reference at")
    ap.add_argument("--max-rss-gb", type=float, default=64.0, help="host RSS a task's reference may use (a v6e-1 host has ~172 GB, "
                    "shared with the candidate, the input cache and libtpu)")
    ap.add_argument("--timeout", type=float, default=J.TIMEOUT_S, help="seconds per size (the chip's per-item alarm)")
    a = ap.parse_args(argv)
    tasks = {}
    for it in J.load_items(a.items):
        tasks.setdefault(it["task"], it)
    out = pathlib.Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {"tasks": {}}
    res["settings"] = {"sizes": a.sizes, "max_rss_gb": a.max_rss_gb, "timeout_s": a.timeout, "judge_sha": J.judge_sha()}
    for name, it in sorted(tasks.items()):
        if name in res["tasks"]:
            continue
        res["tasks"][name] = measure(it, a.sizes, a.max_rss_gb, a.timeout)
        res["excluded"] = {t: r["why"] for t, r in res["tasks"].items() if not r["keep"]}
        out.write_text(json.dumps(res, indent=1) + "\n")
        r = res["tasks"][name]
        print(name, "keep" if r["keep"] else "exclude", r["peak_rss_gb"], "GB", r["why"], flush=True)


if __name__ == "__main__":
    main()
