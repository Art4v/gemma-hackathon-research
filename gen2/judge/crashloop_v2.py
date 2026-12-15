"""Run a judge v2 TPU pack to completion on the VM despite core halts, compiler crashes and hangs; run by the pack's run.sh.

  python3 judge/crashloop_v2.py PACK_DIR [--shards N] [--cpu-smoke] [--timeout 900] [--max-restarts 50]

The logic of crashloop.py (hruday/kimi-k31: kimi/tpu/crashloop.py), moved onto the VM so a pack is self-contained:
  - each shard runs its items in task groups (--group-size items, tasks kept together), one `judge_v2.py tpu` process per group
    at a time, so a core halt costs only its group (calibration: 93 s per halt in one-process shards); with --ref-cache, a
    restarted group and the next group reuse the round's references. Every item's start goes to shards/<i>ofN.jsonl.progress;
  - exit 75 (a core halt: tpu_v2.py leaves right after that row): restart the shard in a fresh process; it resumes, and the
    halt_victim row (if any) is re-run there. The halt_suspect and the item started just before it in that process are queued
    to run alone;
  - any other death (a signal from an XLA/Mosaic crash) or a hang (no progress for timeout + 300 s, then killed): the last
    started item with no row is the suspect, set aside in shards/<i>ofN.skip, and the shard restarts without it;
  - then every suspect runs alone in a fresh process (rows to shards/alone.jsonl, which override shard rows in collect_v2.py). A
    crash suspect that crashes alone too gets a harness_crash row (two crashes, the team rule) and is excluded; one that
    aborted alone on a Mosaic/XLA `Check failed` while compiling the candidate gets a mosaic row instead (abort_verdict).
  - then every correct kernel is re-timed alone in a fresh process (oracle_v3's fresh_process_timing; --no-fresh-timing skips);
  - finally collect_v2.py writes verdicts/, final/ and summary.json.
"""
import argparse, json, os, pathlib, re, signal, subprocess, sys, threading, time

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
    if a.ref_cache:
        c += ["--ref-cache", a.ref_cache]
    if a.refs:
        c += ["--refs", a.refs] + (["--refs-manifest-sha256", a.refs_manifest_sha256] if a.refs_manifest_sha256 else [])
    if a.validate_refs:
        c += ["--validate-refs"]
    return c + extra


def task_groups(items: list, size: int) -> list:
    """Items in the judge's order (by task), cut into groups of about `size` items without splitting a task unless the task alone
    is larger (then it is cut into chunks of `size`). Each group is one process, so a core halt costs only its group; with the
    round's reference cache a task cut across groups still computes its reference once. size 0: one group."""
    import tpu_v2
    order = tpu_v2.judge_order(items)
    if size <= 0:
        return [order] if order else []
    by, groups, cur = {}, [], []
    for it in order:
        by.setdefault(it["task"], []).append(it)
    for task_items in by.values():
        for c in range(0, len(task_items), size):
            chunk = task_items[c:c + size]
            if cur and len(cur) + len(chunk) > size:
                groups.append(cur)
                cur = []
            cur += chunk
    if cur:
        groups.append(cur)
    return groups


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
    """Shard i's items, one task group per process (task_groups), each group restarted in a fresh process until it is done."""
    import tpu_v2
    out = pack / "shards" / f"{i}of{n}.jsonl"
    prog, skip, log = pathlib.Path(str(out) + ".progress"), pack / "shards" / f"{i}of{n}.skip", pack / "logs" / f"shard{i}.log"
    items = tpu_v2.select(json.loads((pack / "pack.json").read_text())["items"], f"{i}/{n}")
    suspects, halts, gdir = [], [], pack / "shards" / "groups"
    gdir.mkdir(exist_ok=True)
    groups = task_groups(items, a.group_size)
    for g, group in enumerate(groups):
        ids = gdir / f"{i}of{n}-g{g}.ids"
        ids.write_text("".join(it["id"] + "\n" for it in group))
        for restart in range(a.max_restarts + 1):
            before_rows, before_prog = len(row_ids(out)), len(started(prog))
            rc = run_watched(_cmd(a, pack, out, ["--ids-file", str(ids), "--skip-file", str(skip)]), _env(i, n, a.cpu_smoke), log,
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
                print(f"shard {i} group {g}: core halt; restarting the group in a fresh process", flush=True)
            else:
                sid = crash_suspect(out, prog, pid)
                if sid:
                    suspects.append(sid)
                    with skip.open("a") as f:
                        f.write(sid + "\n")
                    print(f"shard {i} group {g}: process ended ({rc}) on {sid}; set aside as a suspect", flush=True)
                elif len(row_ids(out)) == before_rows and len(started(prog)) == before_prog:
                    print(f"shard {i} group {g}: process ended ({rc}) before starting any item; giving up on this group", flush=True)
                    break
        else:
            print(f"shard {i} group {g}: {a.max_restarts} restarts; stopping", flush=True)
    report[i] = {"suspects": suspects, "halt_followups": halts, "groups": len(groups)}


_CHECK = re.compile(r"[\w./-]*:\d+\] Check failed:.*|Check failed:.*")


def abort_verdict(log: str, sid: str, rc) -> dict | None:
    """Stage 2 (issue #5 comment 7717259270): a process that aborted (SIGABRT) while compiling the candidate, its log carrying a
    Mosaic/XLA `Check failed` assertion after tpu_v2's last stage mark for sid (mark "compile", not yet "run"), failed to
    compile the kernel: verdict mosaic, as Mosaic's other compile failures. None otherwise (the caller keeps harness_crash).
    log: this run's part of the log only."""
    import tpu_v2
    if rc != -signal.SIGABRT:
        return None
    last, after = None, []
    for line in log.splitlines():
        if line.startswith(tpu_v2.STAGE_MARK):
            try:
                m = json.loads(line[len(tpu_v2.STAGE_MARK):])
            except ValueError:  # a line cut short by the abort
                continue
            if m.get("id") == sid:
                last, after = m, []
                continue
        after.append(line)
    check = next((c.group(0).strip() for c in map(_CHECK.search, after) if c), None)
    if not (last and last.get("stage") == "compile" and check):
        return None
    return {"verdict": "mosaic", "size": last["size"], "error": "SIGABRT", "msg": check, "decided_by_kernel": True,
            "feedback": J.error_feedback("mosaic", check, last["size"], last.get("dims"))}


def run_alone(a, pack: pathlib.Path, ids: list, crash_ids: set) -> dict:
    """Each id alone in a fresh process. A crash suspect that dies alone too gets a harness_crash row, or a mosaic row when it
    aborted on a `Check failed` while compiling the candidate (abort_verdict)."""
    out = pack / "shards" / "alone.jsonl"
    prog = pathlib.Path(str(out) + ".progress")
    log = pack / "logs" / "alone.log"
    res = {}
    for sid in dict.fromkeys(ids):
        before = row_ids(out)
        start = log.stat().st_size if log.exists() else 0
        rc = run_watched(_cmd(a, pack, out, ["--only", sid]), _env(0, 1, a.cpu_smoke), log, [out, prog], a.timeout + HANG_GRACE_S)
        got = sid in row_ids(out) - before
        if not got and sid in crash_ids:
            with log.open("rb") as f:
                f.seek(start)
                ab = abort_verdict(f.read().decode(errors="replace"), sid, rc)
            row = {"schema": J.SCHEMA, "part": "tpu", "id": sid, "task": _task_of(pack, sid), "judge_sha": J.judge_sha(HERE),
                   "verdict": "harness_crash", "feedback": J.LABELS["harness_crash"], "decided_at": "crashloop", "exit": rc, **(ab or {})}
            with out.open("a") as f:
                f.write(json.dumps(J.contract(row)) + "\n")
        res[sid] = "judged alone" if got else (row["verdict"] if sid in crash_ids else f"no row alone ({rc})")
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
    ap.add_argument("--group-size", type=int, default=16, help="items per process, tasks kept together (0: one process per shard)")
    ap.add_argument("--ref-cache", help="the round's reference cache (default: none)")
    ap.add_argument("--refs", help="prebuilt precise references (build_refs.py)"); ap.add_argument("--refs-manifest-sha256")
    ap.add_argument("--validate-refs", action="store_true")
    ap.add_argument("--build-refs", action="store_true", help="first build the precise references on this host's CPU into "
                    "PACK/refs (audit-1b), then use them")
    a = ap.parse_args(argv)
    pack = pathlib.Path(a.pack).resolve()
    (pack / "shards").mkdir(exist_ok=True); (pack / "logs").mkdir(exist_ok=True)
    if a.build_refs:  # on this host's CPU, in its own process (JAX on CPU only), before any chip work
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        with (pack / "logs" / "build_refs.log").open("a") as lf:
            rc = subprocess.run([sys.executable, str(pack / "judge" / "build_refs.py"), str(pack), "--out", str(pack / "refs")]
                                + (["--cpu-smoke"] if a.cpu_smoke else []),
                                env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc:
            sys.exit(f"build_refs.py failed ({rc}); see logs/build_refs.log")
        a.refs = str(pack / "refs")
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
