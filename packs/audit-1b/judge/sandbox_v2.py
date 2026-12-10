"""Run child_v2.py on one payload in a fresh isolated process: no network (so no metadata server), no writes outside one new
scratch directory, a wall-clock timeout and a memory cap enforced by polling.

  macOS  sandbox-exec with v1's profile (sandbox_profile.py, verbatim from curation/sandbox/: no network, no writes outside the
         scratch dir, no exec but the interpreter, no reads under $HOME but the interpreter's install, the repo's .env denied)
         plus "(deny process-fork)", and Karthik's watchdog (gen2/cpu_judge/sandbox.py @ 3054954: phys_footprint polled every
         0.1 s, 4 GiB cap, every child killed when kern.memorystatus_level drops below 20).
  Linux  (the port SPEC_CHANGES item 4 asks for; for CPU VMs on GCP) bubblewrap when present: new user, network, pid, ipc and uts
         namespaces (no network at all, so 169.254.169.254 is unreachable), / read-only, /home /root /tmp /var/tmp empty,
         only the scratch dir writable, the interpreter's install bound read-only, a clean environment. Without bwrap:
         `unshare --user --map-root-user --net` (network isolated, filesystem NOT isolated; recorded in the row). Both get
         rlimits (no core files, 2 GiB file size, 1024 files) and an RSS watchdog over the process tree from /proc.
         Not run on Linux yet: sandbox-selfcheck must pass on the VM before the first real run.
  none   only for tests on code you wrote yourself (--isolation none).

The child reads nothing of the repository: the judge files are copied into the scratch dir first (as lower_filter.py does).
"""
import json, os, pathlib, platform, resource, shutil, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
RSS_CAP_KB = 4 * 1024 * 1024
MIN_FREE_LEVEL = 20
POLL_S = 0.1
CHILD_FILES = ("child_v2.py", "core_v2.py", "judge_v2.py", "inputs_v2.py", "vmem.py", "jaxbench_compat.py", "screen.py",
               "outside_ops.py", "tpu_check.py", "feedback_labels.json")
MIN_PATH = "/usr/bin:/bin"


def choose(isolation: str = "auto") -> str:
    if isolation != "auto":
        return isolation
    if platform.system() == "Darwin":
        return "sandbox-exec"
    if shutil.which("bwrap"):
        return "bwrap"
    if shutil.which("unshare"):
        return "unshare"
    raise SystemExit("no sandbox available (need sandbox-exec, bwrap or unshare); nothing was run. --isolation none only for "
                     "code you wrote yourself.")


# ---- memory polling ----

def _mac_footprint_kb(pid: int) -> int:
    import ctypes
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    buf = ctypes.create_string_buffer(256)
    if lib.proc_pid_rusage(pid, 0, buf) != 0:
        return 0
    return int.from_bytes(buf.raw[72:80], "little") // 1024


def _mac_free_level() -> int:
    import ctypes
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    v, n = ctypes.c_int(0), ctypes.c_size_t(4)
    lib.sysctlbyname(b"kern.memorystatus_level", ctypes.byref(v), ctypes.byref(n), None, 0)
    return v.value


def _linux_tree_rss_kb(root: int) -> int:
    """VmRSS summed over root and its descendants (bwrap and unshare put the interpreter one or two levels down)."""
    kids, rss = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = open(f"/proc/{d}/stat").read()
            ppid = int(st[st.rindex(")") + 2:].split()[1])
            kids.setdefault(ppid, []).append(int(d))
            for l in open(f"/proc/{d}/status"):
                if l.startswith("VmRSS:"):
                    rss[int(d)] = int(l.split()[1])
        except (OSError, ValueError):
            continue
    total, todo = 0, [root]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total


def _mem_kb(pid: int) -> int:
    return _mac_footprint_kb(pid) if platform.system() == "Darwin" else _linux_tree_rss_kb(pid)


def _low_memory() -> bool:
    if platform.system() == "Darwin":
        return _mac_free_level() < MIN_FREE_LEVEL
    try:
        info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return info["MemAvailable"] * 100 < MIN_FREE_LEVEL * info["MemTotal"]
    except (OSError, KeyError, ValueError):
        return False


# ---- command lines ----

def _python_paths(py: str) -> list:
    code = "import json, os, sys; print(json.dumps([sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.realpath(sys.executable)]))"
    out = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=60, env={"PATH": MIN_PATH})
    *dirs, exe = json.loads(out.stdout)
    return sorted({q for p in [*dirs, os.path.dirname(exe)] for q in (p, os.path.realpath(p))})


def symlink_hops(py: str) -> list:
    """Every symlink on the way from `py` to the real interpreter, and the real one. Copied from gen2/calib/cpu_lower.py (calib
    stream, gen2/calib @ 66d6c29): a uv venv's python is .venv/bin/python -> ~/.local/share/uv/python/cpython-3.12-<plat> (a
    directory link) -> the real binary, and v1's profile allows exec and read of the first and last only, so sandbox-exec exits 71
    and nothing runs (gen-1's lowering gate abstained on all 2,988 kernels that way)."""
    hops, q = set(), py
    for _ in range(10):
        parts = pathlib.PurePath(q).parts
        for i in range(2, len(parts) + 1):
            pre = str(pathlib.PurePath(*parts[:i]))
            if os.path.islink(pre):
                hops.add(pre)
        if not os.path.islink(q):
            break
        q = os.path.normpath(os.path.join(os.path.dirname(q), os.readlink(q)))
    return sorted(hops | {os.path.realpath(py)})


def command(kind: str, py: str, scratch: str, argv: list) -> list:
    """The full command line that runs `py -I argv...` isolated, in `scratch`."""
    if kind == "sandbox-exec":
        sys.path.insert(0, str(HERE))
        import sandbox_profile as sp
        sp._require_sandbox()
        lits = " ".join(f"(literal {sp._sb(h)})" for h in symlink_hops(py))
        prof = (sp._profile(os.path.realpath(os.path.expanduser("~")), scratch, py) + f"\n(allow process-exec {lits})"
                f"\n(allow file-read* {lits})\n(deny process-fork)")
        return [sp.SANDBOX_EXEC, "-p", prof, py, "-I", *argv]
    if kind == "bwrap":
        binds = []
        for p in _python_paths(py):
            if os.path.exists(p):
                binds += ["--ro-bind", p, p]
        return ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--ro-bind", "/", "/", "--dev", "/dev",
                "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp", "--tmpfs", "/home", "--tmpfs", "/root", *binds,
                "--bind", scratch, scratch, "--chdir", scratch, py, "-I", *argv]
    if kind == "unshare":
        return ["unshare", "--user", "--map-root-user", "--net", "--", py, "-I", *argv]
    if kind == "none":
        return [py, "-I", *argv]
    raise ValueError(kind)


def _limits() -> None:  # Linux preexec: rlimits that do not break XLA's large virtual reservations
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))


def _spawn(cmd: list, scratch: str, stdin_path: str, timeout_s: float) -> dict:
    # TPU_SKIP_MDS_QUERY: libtpu (the deviceless compile stage) must not look for the GCE metadata server, which is unreachable here
    env = {"PATH": MIN_PATH, "HOME": scratch, "TMPDIR": scratch, "JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1",
           "TPU_SKIP_MDS_QUERY": "1"}
    with open(stdin_path) as fin, open(f"{scratch}/out", "w") as fo, open(f"{scratch}/err", "w") as fe:
        proc = subprocess.Popen(cmd, stdin=fin, stdout=fo, stderr=fe, cwd=scratch, env=env,
                                preexec_fn=_limits if platform.system() == "Linux" else None)
        t0, peak, end = time.time(), 0, "exit"
        while proc.poll() is None:
            time.sleep(POLL_S)
            peak = max(peak, _mem_kb(proc.pid))
            low = _low_memory()
            if peak > RSS_CAP_KB or low or time.time() - t0 > timeout_s:
                end = "memory" if peak > RSS_CAP_KB or low else "timeout"
                proc.kill()
                proc.wait()
        wall = time.time() - t0
    return {"end": end, "rc": proc.returncode, "wall_s": round(wall, 2), "peak_rss_gb": round(peak / 2 ** 20, 2)}


def run(payload: dict, timeout_s: float, py: str | None = None, isolation: str = "auto") -> dict:
    """{'rows': [stage rows], 'end': exit|timeout|memory, 'rc', 'wall_s', 'peak_rss_gb', 'stderr_tail', 'sandbox'}."""
    py = py or sys.executable
    kind = choose(isolation)
    scratch = os.path.realpath(tempfile.mkdtemp(prefix="jv2_", dir="/private/tmp" if platform.system() == "Darwin" else None))
    try:
        jd = pathlib.Path(scratch, "judge")
        jd.mkdir()
        for f in CHILD_FILES:
            shutil.copyfile(HERE / f, jd / f)
        pathlib.Path(scratch, "payload.json").write_text(json.dumps(payload))
        res = _spawn(command(kind, py, scratch, [str(jd / "child_v2.py")]), scratch, f"{scratch}/payload.json", timeout_s)
        rows = [json.loads(l[2:]) for l in open(f"{scratch}/out") if l.startswith("@@")]
        err = pathlib.Path(f"{scratch}/err").read_text(errors="replace")
        return {**res, "rows": rows, "stderr_tail": err[-1500:], "sandbox": kind}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


PROBE = r'''
import json, os, socket, subprocess, sys
home, out = sys.argv[1], {}
for name, addr in (("metadata", ("169.254.169.254", 80)), ("internet", ("8.8.8.8", 53))):
    try:
        socket.create_connection(addr, timeout=3).close(); out[name] = "REACHABLE"
    except OSError as e:
        out[name] = "blocked: " + type(e).__name__
try:
    os.listdir(home); out["read_home"] = "ALLOWED"
except OSError as e:
    out["read_home"] = "blocked: " + type(e).__name__
try:
    p = os.path.join(home, ".jv2_probe"); open(p, "w").write("x"); os.remove(p); out["write_home"] = "ALLOWED"
except OSError as e:
    out["write_home"] = "blocked: " + type(e).__name__
try:
    subprocess.run(["/bin/echo", "x"], capture_output=True, check=True); out["exec"] = "ALLOWED"
except Exception as e:
    out["exec"] = "blocked: " + type(e).__name__
print(json.dumps(out))
'''


def selfcheck(py: str | None = None, isolation: str = "auto") -> dict:
    """Run a probe in the sandbox: the metadata server and the internet unreachable, $HOME unreadable and unwritable, no exec.
    unshare isolates only the network, so its home and exec probes are expected to be allowed (reported, not failed)."""
    py = py or sys.executable
    kind = choose(isolation)
    scratch = os.path.realpath(tempfile.mkdtemp(prefix="jv2p_", dir="/private/tmp" if platform.system() == "Darwin" else None))
    try:
        pathlib.Path(scratch, "probe.py").write_text(PROBE)
        pathlib.Path(scratch, "in").write_text("")
        res = _spawn(command(kind, py, scratch, [f"{scratch}/probe.py", os.path.expanduser("~")]), scratch, f"{scratch}/in", 60)
        txt = pathlib.Path(scratch, "out").read_text()
        try:
            probe = json.loads(txt.strip().splitlines()[-1])
        except (ValueError, IndexError):
            probe = {"error": txt[-300:] + pathlib.Path(scratch, "err").read_text()[-500:]}
        must = ("metadata", "internet") if kind == "unshare" else ("metadata", "internet", "read_home", "write_home", "exec")
        ok = all(str(probe.get(k, "")).startswith("blocked") for k in must)
        return {"sandbox": kind, "ok": ok, "required_blocked": list(must), "probe": probe, **res}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
