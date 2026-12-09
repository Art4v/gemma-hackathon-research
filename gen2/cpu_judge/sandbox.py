"""Run child.py on one payload in a fresh macOS sandbox-exec process: no network, no file writes outside one new scratch directory,
no exec of anything but the interpreter, a wall-clock timeout and an RSS cap enforced by polling (macOS ignores RLIMIT_AS)."""
import ctypes, json, os, pathlib, shutil, subprocess, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
PY = str(HERE.parent / ".venv/bin/python")
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Nov 13 03:09 kernel panic: the old guard polled `ps -o rss` every 0.5 s, which omits compressed pages, and a 2p_GQA_Attention
# reference allocated a 34 GB score tensor; the worker reached 23.9 GB on this 16 GB Mac. Now: phys_footprint (counts compressed
# memory, what jetsam uses) every 0.1 s, plus a floor on the system's free-memory level; child.py also refuses to run anything whose
# compiled XLA memory estimate exceeds its budget.
RSS_CAP_KB = 4 * 1024 * 1024  # 4 GiB footprint per worker
MIN_FREE_LEVEL = 20  # kern.memorystatus_level, percent of memory available; below it every worker is killed
POLL_S = 0.1
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def _footprint_kb(pid: int) -> int:
    """phys_footprint from proc_pid_rusage(RUSAGE_INFO_V0): 16-byte uuid then uint64 fields, footprint is the 8th."""
    buf = ctypes.create_string_buffer(256)
    if _libc.proc_pid_rusage(pid, 0, buf) != 0:
        return 0
    return int.from_bytes(buf.raw[72:80], "little") // 1024


def free_level() -> int:
    v, n = ctypes.c_int(0), ctypes.c_size_t(4)
    _libc.sysctlbyname(b"kern.memorystatus_level", ctypes.byref(v), ctypes.byref(n), None, 0)
    return v.value


def _sb(p: str) -> str:
    return json.dumps(p)  # an SBPL string literal: double quotes, backslash escapes


def profile(scratch: str) -> str:
    # a framework build re-spawns itself as .../Resources/Python.app/Contents/MacOS/Python, so the interpreter's own install tree
    # (Versions/3.x) may exec; nothing else may
    execs = " ".join([f"(literal {_sb(PY)})", f"(subpath {_sb(os.path.dirname(os.path.dirname(os.path.realpath(PY))))})"])
    return "\n".join(["(version 1)", "(allow default)", "(deny network*)", "(deny file-write*)",
                      f"(allow file-write* (subpath {_sb(scratch)}) (literal \"/dev/null\"))",
                      "(deny process-exec*)", f"(allow process-exec {execs})", "(deny process-fork)"])


def run(payload: dict, timeout_s: float, root: str | None = None) -> dict:
    """{'rows': [stage rows], 'end': 'exit'|'timeout'|'memory', 'rc', 'wall_s', 'peak_rss_gb', 'stderr_tail'}."""
    scratch = os.path.realpath(tempfile.mkdtemp(prefix="cj_", dir=root or os.environ.get("CPU_JUDGE_SCRATCH", "/private/tmp")))
    try:
        (pathlib.Path(scratch) / "payload.json").write_text(json.dumps(payload))
        env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
        with open(f"{scratch}/payload.json") as fin, open(f"{scratch}/out", "w") as fo, open(f"{scratch}/err", "w") as fe:
            proc = subprocess.Popen([SANDBOX_EXEC, "-p", profile(scratch), PY, "-I", str(HERE / "child.py")], stdin=fin, stdout=fo,
                                    stderr=fe, cwd=scratch, env=env)
            t0, peak, end = time.time(), 0, "exit"
            while proc.poll() is None:
                time.sleep(POLL_S)
                peak = max(peak, _footprint_kb(proc.pid))
                low = free_level() < MIN_FREE_LEVEL
                if peak > RSS_CAP_KB or low or time.time() - t0 > timeout_s:
                    end = "memory" if peak > RSS_CAP_KB or low else "timeout"
                    proc.kill()
                    proc.wait()
            wall = time.time() - t0
        rows = [json.loads(l[2:]) for l in open(f"{scratch}/out") if l.startswith("@@")]
        err = pathlib.Path(f"{scratch}/err").read_text(errors="replace")
        return {"rows": rows, "end": end, "rc": proc.returncode, "wall_s": round(wall, 2), "peak_rss_gb": round(peak / 2 ** 20, 2),
                "stderr_tail": err[-1500:]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
