"""Run a judge v2 TPU pack to completion on the VM despite core halts, compiler crashes and hangs; run by the pack's run.sh.

  python3 judge/crashloop_v2.py PACK_DIR [--shards N] [--cpu-smoke] [--timeout 900] [--max-restarts 50]

The logic of crashloop.py (hruday/kimi-k31: kimi/tpu/crashloop.py), moved onto the VM so a pack is self-contained:
  - each shard is one `judge_v2.py tpu` process at a time; it writes every item's start to shards/<i>ofN.jsonl.progress first;
  - exit 75 (a core halt: tpu_v2.py leaves right after that row): restart the shard in a fresh process; it resumes, and the
    halt_victim row (if any) is re-run there. The halt_suspect and the item started just before it in that process are queued
    to run alone;
  - any other death (a signal from an XLA/Mosaic crash) or a hang (no progress for timeout + 300 s, then killed): the last
    started item with no row is the suspect, set aside in shards/<i>ofN.skip, and the shard restarts without it;
  - then every suspect runs alone in a fresh process (rows to shards/alone.jsonl, which override shard rows in collect_v2.py). A
    crash suspect that crashes alone too gets a harness_crash row (two crashes, the team rule) and is excluded.
  - then every correct kernel is re-timed alone in a fresh process (oracle_v3's fresh_process_timing; --no-fresh-timing skips);
  - finally collect_v2.py writes verdicts/, final/ and summary.json.
"""
import argparse, json, os, pathlib, subprocess, sys, threading, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402

HANG_GRACE_S = 300


def _lines(p: pathlib.Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")] if p.exists() else []


def row_ids(p: pathlib.Path) -> set:
    return {r["id"] for r in _lines(p) if not r.get("meta") and "id" in r}


def started(progress: pathlib.Path, pid: int | None = None) -> list:
    return [r["started"] for r in _lines(progress) if "started" in r and (pid is None or r.get("pid") == pid)]


def last_pid(progress: pathlib.Path):
    rows = [r for r in _lines(progress) if "pid" in r]
    return rows[-1]["pid"] if rows else None


def crash_suspect(out: pathlib.Path, progress: pathlib.Path, pid) -> str | None:
    """The last item this process started that has no row: the process died on it."""
    have = row_ids(out)
    s = [i for i in started(progress, pid) if i not in have]
    return s[-1] if s else None


def halt_followups(out: pathlib.Path, progress: pathlib.Path, pid) -> list:
    """After a core halt in process pid: to run alone, the halt_suspect (the kernel whose own stage saw the halt) and the item
    started just before the halting row in that process (an asynchronous halt can surface one item late; for a halt_victim,
    that earlier item is the likely halter)."""
    rows = [r for r in _lines(out) if r.get("halt") and r.get("pid") == pid]
    order = started(progress, pid)
    out_ids = []
    for r in rows:
        if r.get("halt_suspect"):
            out_ids.append(r["id"])
        if r["id"] in order and order.index(r["id"]) > 0:
            out_ids.append(order[order.index(r["id"]) - 1])
    return out_ids


def repeated_victims(out: pathlib.Path, n: int = 3) -> list:
    """Ids that came back halt_victim n times: something deterministic, not an earlier kernel; stop re-running them in parts."""
    c = {}
    for r in _lines(out):
        if r.get("verdict") == "halt_victim":
            c[r["id"]] = c.get(r["id"], 0) + 1
    return [i for i, k in c.items() if k >= n]


def _cmd(a, pack: pathlib.Path, out: pathlib.Path, extra: list) -> list:
    c = [sys.executable, str(pack / "judge" / "judge_v2.py"), "tpu", str(pack / "pack.json"), str(out), "--timeout", str(a.timeout)]
    if a.cpu_smoke:
        c += ["--cpu-smoke", "--no-jaxbench-timing"]
    return c + extra


def _env(i: int, n: int, smoke: bool) -> dict:
    env = dict(os.environ)
    if not smoke and n > 1:  # one process per chip, as v1's run.sh; not yet run on a real multi-chip VM
        env.update(TPU_VISIBLE_CHIPS=str(i), TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1", TPU_PROCESS_BOUNDS="1,1,1",
                   TPU_PROCESS_PORT=str(8476 + i))
    return env


def run_watched(cmd: list, env: dict, log: pathlib.Path, watch: list, idle_s: float) -> int | str:
    """Run cmd; kill it if none of `watch` files changed for idle_s. Returns the exit code or 'hung'."""
    with log.open("a") as lf:
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        last, seen = time.time(), None
        while p.poll() is None:
            time.sleep(2)
            m = tuple(f.stat().st_mtime if f.exists() else 0 for f in watch)
            if m != seen:
                seen, last = m, time.time()
            elif time.time() - last > idle_s:
                p.kill(); p.wait()
                return "hung"
        return p.returncode


def supervise_shard(a, pack: pathlib.Path, i: int, n: int, report: dict) -> None:
    out = pack / "shards" / f"{i}of{n}.jsonl"
    prog, skip, log = pathlib.Path(str(out) + ".progress"), pack / "shards" / f"{i}of{n}.skip", pack / "logs" / f"shard{i}.log"
    suspects, halts = [], []
    for restart in range(a.max_restarts + 1):
        before_rows, before_prog = len(row_ids(out)), len(started(prog))
        rc = run_watched(_cmd(a, pack, out, ["--shard", f"{i}/{n}", "--skip-file", str(skip)]), _env(i, n, a.cpu_smoke), log,
                         [out, prog], a.timeout + HANG_GRACE_S)
        pid = last_pid(prog)
        if rc == 0:
            break
        if rc == J.HALT_EXIT:
            halts += halt_followups(out, prog, pid)
            for sid in repeated_victims(out):
                if sid not in suspects:
                    suspects.append(sid)
                    with skip.open("a") as f:
                        f.write(sid + "\n")
            print(f"shard {i}: core halt; restarting in a fresh process", flush=True)
        else:
            sid = crash_suspect(out, prog, pid)
            if sid:
                suspects.append(sid)
                with skip.open("a") as f:
                    f.write(sid + "\n")
                print(f"shard {i}: process ended ({rc}) on {sid}; set aside as a suspect", flush=True)
            elif len(row_ids(out)) == before_rows and len(started(prog)) == before_prog:
                print(f"shard {i}: process ended ({rc}) before starting any item; giving up on this shard", flush=True)
                break
    else:
        print(f"shard {i}: {a.max_restarts} restarts; stopping", flush=True)
    report[i] = {"suspects": suspects, "halt_followups": halts}


def run_alone(a, pack: pathlib.Path, ids: list, crash_ids: set) -> dict:
    """Each id alone in a fresh process. A crash suspect that dies alone too gets a harness_crash row."""
    out = pack / "shards" / "alone.jsonl"
    prog = pathlib.Path(str(out) + ".progress")
    res = {}
    for sid in dict.fromkeys(ids):
        before = row_ids(out)
        rc = run_watched(_cmd(a, pack, out, ["--only", sid]), _env(0, 1, a.cpu_smoke), pack / "logs" / "alone.log", [out, prog],
                         a.timeout + HANG_GRACE_S)
        got = sid in row_ids(out) - before
        if not got and sid in crash_ids:
            row = {"schema": J.SCHEMA, "part": "tpu", "id": sid, "task": _task_of(pack, sid), "judge_sha": J.judge_sha(HERE),
                   "verdict": "harness_crash", "feedback": J.LABELS["harness_crash"], "decided_at": "crashloop", "exit": rc}
            with out.open("a") as f:
                f.write(json.dumps(J.contract(row)) + "\n")
        res[sid] = "judged alone" if got else ("harness_crash" if sid in crash_ids else f"no row alone ({rc})")
        print(f"alone {sid}: {res[sid]}", flush=True)
    return res


def fresh_phase(a, pack: pathlib.Path) -> dict:
    """oracle_v3's fresh_process_timing: every correct kernel re-timed alone in a fresh process (the chip is free once the shards
    are done), rows to shards/fresh.jsonl; collect_v2.py compares them with the in-process times."""
    import collect_v2
    shard_rows = [r for f in sorted((pack / "shards").glob("*of*.jsonl")) for r in _lines(f)]
    res = collect_v2.resolve(shard_rows, _lines(pack / "shards" / "alone.jsonl"))
    out = pack / "shards" / "fresh.jsonl"
    have = row_ids(out)
    got = {}
    for sid in sorted(i for i, r in res.items() if r.get("verdict") == "correct" and i not in have):
        rc = run_watched(_cmd(a, pack, out, ["--only", sid, "--fresh-timing"]), _env(0, 1, a.cpu_smoke), pack / "logs" / "fresh.log",
                         [out, pathlib.Path(str(out) + ".progress")], a.timeout + HANG_GRACE_S)
        got[sid] = rc
    return got


def _task_of(pack: pathlib.Path, sid: str) -> str | None:
    for it in json.loads((pack / "pack.json").read_text())["items"]:
        if it["id"] == sid:
            return it["task"]
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack"); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--timeout", type=int, default=J.TIMEOUT_S); ap.add_argument("--max-restarts", type=int, default=50)
    ap.add_argument("--no-fresh-timing", action="store_true", help="skip oracle_v3's fresh_process_timing re-runs")
    a = ap.parse_args(argv)
    pack = pathlib.Path(a.pack).resolve()
    (pack / "shards").mkdir(exist_ok=True); (pack / "logs").mkdir(exist_ok=True)
    report = {}
    th = [threading.Thread(target=supervise_shard, args=(a, pack, i, a.shards, report)) for i in range(a.shards)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    crash = {s for r in report.values() for s in r["suspects"]}
    halts = [s for r in report.values() for s in r["halt_followups"]]
    alone = run_alone(a, pack, [*sorted(crash), *halts], crash)
    fresh = {} if a.no_fresh_timing else fresh_phase(a, pack)
    (pack / "crashloop.json").write_text(json.dumps({"shards": report, "alone": alone, "fresh_timing": fresh}, indent=1) + "\n")
    import collect_v2
    try:
        collect_v2.main([str(pack)])
    except SystemExit as e:
        sys.exit(e.code)


if __name__ == "__main__":
    main()
