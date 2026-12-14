"""Deny execve and execveat to this process and everything it starts, with a seccomp filter (Linux; a no-op elsewhere, where
sandbox-exec's profile denies exec). Installed by the sandboxed child before it imports JAX or loads any candidate, so a
candidate can never start a program: bwrap's namespaces block the network and hide $HOME, and this blocks exec, which bwrap
alone does not (Karthik's audit-1b VM, issue #5 comment 7572007182). A seccomp filter cannot be removed once installed.

Pure ctypes, no dependencies: a classic BPF program that checks the architecture (a foreign-architecture call is killed), denies
the x32 syscall range on x86_64, answers execve and execveat with EPERM, and allows everything else. Applied to every thread
(SECCOMP_FILTER_FLAG_TSYNC) after PR_SET_NO_NEW_PRIVS.
"""
import ctypes, os, platform, struct, sys

PR_SET_NO_NEW_PRIVS = 38
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_TSYNC = 1
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_KILL_PROCESS = 0x80000000
EPERM = 1
# (audit arch, seccomp syscall nr, execve, execveat)
ARCH = {"x86_64": (0xC000003E, 317, 59, 322), "aarch64": (0xC00000B7, 277, 221, 281)}
# BPF opcodes
LD_W_ABS, JEQ_K, JGE_K, RET_K = 0x20, 0x15, 0x35, 0x06
OFF_NR, OFF_ARCH = 0, 4  # struct seccomp_data: int nr; __u32 arch; ...


def _ins(code, jt, jf, k):
    return struct.pack("HBBI", code, jt, jf, k)


def program(machine: str | None = None) -> bytes:
    audit_arch, _, execve, execveat = ARCH[machine or platform.machine()]
    deny = SECCOMP_RET_ERRNO | EPERM
    p = [_ins(LD_W_ABS, 0, 0, OFF_ARCH),
         _ins(JEQ_K, 1, 0, audit_arch),               # our architecture: go on; else kill
         _ins(RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS),
         _ins(LD_W_ABS, 0, 0, OFF_NR)]
    if (machine or platform.machine()) == "x86_64":
        p += [_ins(JGE_K, 0, 1, 0x40000000),          # x32 syscalls: deny (they would otherwise reach execve as 59 | 0x40000000)
              _ins(RET_K, 0, 0, deny)]
    p += [_ins(JEQ_K, 0, 1, execve), _ins(RET_K, 0, 0, deny),
          _ins(JEQ_K, 0, 1, execveat), _ins(RET_K, 0, 0, deny),
          _ins(RET_K, 0, 0, SECCOMP_RET_ALLOW)]
    return b"".join(p)


def install() -> str:
    """Install the filter; returns what was done. Raises on Linux if it cannot be installed (never run unprotected)."""
    if sys.platform != "linux":
        return "not linux: exec is denied by the platform sandbox"
    machine = platform.machine()
    if machine not in ARCH:
        raise OSError(f"noexec: no seccomp filter for {machine}")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    prog = program(machine)
    buf = ctypes.create_string_buffer(prog)

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = SockFprog(len(prog) // 8, ctypes.cast(buf, ctypes.c_void_p))
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(ctypes.c_long(ARCH[machine][1]), ctypes.c_ulong(SECCOMP_SET_MODE_FILTER),
                      ctypes.c_ulong(SECCOMP_FILTER_FLAG_TSYNC), ctypes.byref(fprog))
    if rc != 0:
        raise OSError(ctypes.get_errno(), f"seccomp(SET_MODE_FILTER) failed: {os.strerror(ctypes.get_errno())}")
    return f"seccomp: execve and execveat denied ({machine})"
