"""Build a self-contained judge v2 TPU pack: one folder that a Cloud TPU VM (or Karthik's agent) runs with no checkout.

  python gen2/judge/make_pack_v2.py ITEMS.jsonl OUT_DIR --round R --owner NAME [--pack-id ID] [--cpu-rows CPU.jsonl] [--all]
                                    [--shards 1] [--timeout 900] [--preflight task_preflight.json [--max-rss-gb G] [--max-seconds S]]

ITEMS.jsonl: judge_v2's items or the Kimi runner's candidates (judge_v2.load_items reads both). With --cpu-rows, only candidates
the CPU half accepted or left undecided go in (--all: every candidate, for audits), each with the sizes the TPU must check
(realistic and awkward, plus any small size the CPU could not decide), and the CPU rows are copied in for the final combine.
With --preflight (preflight.py's task_preflight.json), the candidates of tasks whose reference the chip cannot compile (or, with
--max-rss-gb / --max-seconds, whose CPU reference cost is over them) are left out; MANIFEST.json's excluded_tasks records why.

Hand-off (SPEC_CHANGES 2026-12-09): commit OUT_DIR to branch gen2-packs/<round> (packs/<round>/<pack_id>/); the TPU side runs
`bash run.sh` in it and returns verdicts/<pack_id>.jsonl (and final/, summary.json, shards/, logs/) on oracle-results/gen2-<round>.
Nothing here pushes.

OUT_DIR gets:
  judge/          judge_v2's files copied verbatim (judge_sha hashes judge_v2.JUDGE_FILES in order), crashloop_v2.py, collect_v2.py
  pack.json       {"round", "pack_id", "tasks": {task: {"code", "sizes"}}, "items": [{id, task, code, sizes_to_check}]}
  cpu_rows.jsonl  the CPU rows of these items, when given, plus those of their duplicates (which inherit at collect)
  run.sh          checks every file against MANIFEST.json, the VM's security (v1's checks), pins JAX, then crashloop_v2.py
  MANIFEST.json   round, pack_id, owner, judge_sha, judge_commit, n_items, shards, timeout, results_branch, the sha256 of every
                  file, and per item its code, task module and sizes sha256 and its CPU decision
Pure: imports without JAX; nothing here runs any candidate.
"""
import argparse, json, pathlib, re, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
EXTRA_FILES = ("crashloop_v2.py", "collect_v2.py", "sandbox_v2.py", "sandbox_profile.py", "noexec.py")

RUN_SH = r'''#!/usr/bin/env bash
# judge v2 TPU pack __PACK__ (round __ROUND__, __OWNER__): __N_ITEMS__ items, __SHARDS__ shard(s); judge_sha __JUDGE_SHA__.
#   bash run.sh [--cpu-smoke]   -> verdicts/__PACK__.jsonl (TPU rows), final/__PACK__.jsonl (CPU + TPU), summary.json
# Resumable: rerun after any stop. Return everything under this folder (verdicts/, final/, summary.json, shards/, logs/,
# crashloop.json) on branch __RESULTS__. --cpu-smoke: interpret mode on CPU at the small sizes, plumbing only.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
SMOKE=""
[ "${1:-}" = "--cpu-smoke" ] && SMOKE="--cpu-smoke"
"$PY" - <<'EOF'
import hashlib, json, pathlib, sys
m = json.loads(pathlib.Path("MANIFEST.json").read_text())
bad = [p for p, h in m["files"].items() if not pathlib.Path(p).is_file() or hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() != h]
sys.exit(f"refusing to run: changed or missing since the pack was built: {bad}" if bad else 0)
EOF
export JUDGE_COMMIT=__COMMIT__ PYTHONDONTWRITEBYTECODE=1
if [ "$(uname -s)" = Linux ]; then  # the sandbox (bwrap) hides /home and /root: an interpreter there would vanish inside it
  "$PY" -c 'import os, sys; p = [sys.prefix, sys.base_prefix, os.path.realpath(sys.executable)]; sys.exit(any(x == d or x.startswith(d + "/") for x in p for d in ("/home", "/root")))' || {
    echo "refusing to run: the interpreter ($PY) lives under /home or /root, which the candidate sandbox hides; make the venv under /opt (e.g. /opt/oracle/venv) and set PYTHON" >&2; exit 1; }
fi
# the candidate sandbox must block the network (metadata server included), $HOME and exec before anything runs (Dec 9)
"$PY" judge/judge_v2.py sandbox-selfcheck > logs_sandbox_selfcheck.json || {
  echo "refusing to run: judge/judge_v2.py sandbox-selfcheck failed (logs_sandbox_selfcheck.json); install bubblewrap or allow" \
       "unprivileged user namespaces, then rerun" >&2; exit 1; }
VM_CHECKS=1
if [ "${ORACLE_ON_COLAB:-}" = 1 ]; then  # as v1: Colab runs as root and holds no credentials of ours (oracle/colab.sh)
  echo "ORACLE_ON_COLAB=1: Cloud VM security checks skipped (no project credentials in a Colab session); file check done above" >&2
  VM_CHECKS=""
fi
if [ -z "$SMOKE" ] && [ -n "$VM_CHECKS" ]; then  # v1's checks, verbatim: model-written code must not reach the service-account token
  command -v curl >/dev/null || { echo "refusing to run: no curl to verify the metadata block" >&2; exit 1; }
  for u in http://169.254.169.254 http://metadata.google.internal "http://[fd20:ce::254]"; do
    if [ "$(curl -s -m 4 -o /dev/null -w '%{http_code}' -H 'Metadata-Flavor: Google' \
          "$u/computeMetadata/v1/instance/service-accounts/default/token" 2>/dev/null)" = 200 ]; then
      echo "refusing to run: the metadata token is reachable at $u; block it first (QUEUE.md, VM security)" >&2; exit 1; fi
  done
  if sudo -n true 2>/dev/null; then
    echo "refusing to run: this user has passwordless sudo and could lift the metadata block; run jobs as a no-sudo user (QUEUE.md)" >&2; exit 1; fi
  for s in ${RUNSH_SOCKETS:-/var/run/docker.sock /run/docker.sock /run/containerd/containerd.sock}; do
    if [ -w "$s" ]; then echo "refusing to run: this user can write the container socket $s, which is root (QUEUE.md)" >&2; exit 1; fi
  done
  if id -Gn | tr ' ' '\n' | grep -qxE 'docker|sudo|adm|google-sudoers|wheel|lxd|disk|root'; then
    echo "refusing to run: this user is in an admin group ($(id -Gn)); run jobs as a no-sudo user (QUEUE.md)" >&2; exit 1; fi
fi
if [ -z "$SMOKE" ]; then  # with the metadata server blocked, libtpu needs these (as oracle/vm.sh sets them); env overrides win
  export TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-v6e-1}" TPU_WORKER_ID="${TPU_WORKER_ID:-0}" \
         TPU_WORKER_HOSTNAMES="${TPU_WORKER_HOSTNAMES:-localhost}" TPU_HOST_BOUNDS="${TPU_HOST_BOUNDS:-1,1,1}" \
         TPU_CHIPS_PER_HOST_BOUNDS="${TPU_CHIPS_PER_HOST_BOUNDS:-1,1,1}"
fi
if [ -z "$SMOKE" ]; then  # pin JAX once here, not in N shards at once
  PIN=$(sed -n 's/^JAX_PIN = "\([^"]*\)".*/\1/p' judge/tpu_check.py)
  "$PY" -c "import jax, sys; sys.exit(jax.__version__ != '$PIN')" 2>/dev/null || "$PY" -m pip install -q "jax[tpu]==$PIN"
fi
mkdir -p shards logs verdicts
# the round's reference cache (seeds, precise and XLA answers, XLA timings), shared by every process and pack of round __ROUND__;
# one round on this disk at a time (Stage 2): other rounds' cache directories are deleted first, so never run two rounds at once
ROOT="${JV2_REF_CACHE:-$HOME/jv2_refcache}" ROUND=__ROUND__
__CLEAN_CACHE__
CACHE="$ROOT/$ROUND"
REFS=()
[ -n "${JV2_REFS:-}" ] && REFS=(--refs "$JV2_REFS" __REFS_SHA__)
rc=0
"$PY" judge/crashloop_v2.py . --shards __SHARDS__ --timeout __TIMEOUT__ --ref-cache "$CACHE" ${REFS[@]+"${REFS[@]}"} __CRASHLOOP__ $SMOKE || rc=$?
__POST__
exit $rc
'''


# Deletes only directories that hold a round cache (some <task key>/seeds.json under them), so a $JV2_REF_CACHE pointed at a
# wrong place loses nothing else.
CLEAN_CACHE_SH = r'''if [ -d "$ROOT" ]; then
  for d in "$ROOT"/*/; do
    if [ "$(basename "$d")" != "$ROUND" ] && compgen -G "${d}*/seeds.json" > /dev/null; then echo "deleting round cache $d" >&2; rm -rf "$d"; fi
  done
fi'''


README = """# judge v2 TPU pack {pack} (round {round})

{n} candidates, judge_sha {sha}, {shards} shard(s). Self-contained: nothing outside this folder is read.
{extra}
## Run (on a TPU v6e VM, as a user with no sudo and the metadata server blocked; on-demand only, post on #5 first)

    bash run.sh            # or: bash run.sh --cpu-smoke   (CPU, interpret mode, small sizes: plumbing only)

run.sh refuses to start if any file differs from MANIFEST.json, if the interpreter lives under /home or /root (the sandbox hides
them: put the venv under /opt and set PYTHON), if `judge/judge_v2.py sandbox-selfcheck` fails (Linux: bubblewrap, plus the
child's seccomp exec filter; every probe must be blocked), or if the VM
security checks fail (v1's: metadata token reachable, passwordless sudo, container socket, admin group). It pins jax[tpu]==0.10.2,
sets libtpu's TPU_* variables for a v6e-1 (TPU_SKIP_MDS_QUERY, TPU_ACCELERATOR_TYPE, ...; set them yourself for other
shapes), then judge/crashloop_v2.py runs the shards, restarts a shard in a fresh process after a core halt, runs suspects alone, and
collects. It is resumable: rerun after any stop.

## Expected outputs (return all of them on branch {results})

- `verdicts/{pack}.jsonl`: one TPU verdict row per candidate (the rows the Kimi runner's adapter reads).
- `final/{pack}.jsonl`: CPU and TPU rows combined (when cpu_rows.jsonl is present).
- `summary.json`: validity against MANIFEST.json, verdict counts, speedups.
- `shards/`, `logs/`, `crashloop.json`, `logs_sandbox_selfcheck.json`: raw rows and logs.

Row fields: judge/judge_v2.py's docstring.
"""


def build(items: list, out: pathlib.Path, *, round_id: str, pack_id: str, owner: str, shards: int = 1, timeout: int = J.TIMEOUT_S,
          cpu_rows: list | None = None, include_all: bool = False, sizes_to_check: list | None = None, readme_extra: str = "",
          refs_manifest: str | None = None, validate_refs: bool = False, build_refs_on_host: bool = False, group_size: int = 16,
          extra_files: dict | None = None, post: str = "", excluded_tasks: dict | None = None) -> dict:
    """refs_manifest: a build_refs.py refs_manifest.json; its sha256 goes in MANIFEST.json and run.sh passes it with $JV2_REFS
    (the folder the references were shipped to). build_refs_on_host: run.sh builds them on the VM's own CPU first (audit-1b).
    validate_refs: compute the precise answer on the chip too and report both. extra_files {served path: source path} are
    copied in (and hashed); post is a shell line run.sh runs after crashloop_v2 (the audit's scorer). excluded_tasks
    {task: why} (preflight.exclusions): their candidates are left out, and MANIFEST.json's excluded_tasks says why."""
    """sizes_to_check: every item checks these sizes on the chip (audits); default: realistic and awkward plus CPU-undecided ones."""
    for name, v in (("round", round_id), ("pack_id", pack_id)):
        if not ID.fullmatch(v or ""):
            raise ValueError(f"{name} {v!r}: letters, digits, '.', '_', '-' only")
    out = pathlib.Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: a pack is built once")
    cpu = {r["id"]: r for r in (cpu_rows or []) if r.get("part") == "cpu"}
    chosen, excluded_tasks = [], excluded_tasks or {}
    for it in items:
        if it["task"] in excluded_tasks:
            continue
        c = cpu.get(it["id"])
        if cpu_rows is not None and not include_all and (c is None or c.get("decision") not in (J.ACCEPT, J.UNDECIDED)):
            continue
        chosen.append((it, c))
    if not chosen:
        raise ValueError("no items to pack (none accepted or undecided by the CPU half?)")
    tasks = {}
    for it, _ in chosen:
        tasks.setdefault(it["task"], {"code": it["task_code"], "sizes": it["sizes"]})
    pack_items = [{"id": it["id"], "task": it["task"], "code": it["code"],
                   "sizes_to_check": sizes_to_check or (J.tpu_sizes_for(c) if c else ["realistic", "awkward"])} for it, c in chosen]
    (out / "judge").mkdir(parents=True)
    for f in (*J.JUDGE_FILES, *EXTRA_FILES):
        shutil.copyfile(HERE / f, out / "judge" / f)
    for rel, src in (extra_files or {}).items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / rel)
    (out / "pack.json").write_text(json.dumps({"round": round_id, "pack_id": pack_id, "tasks": tasks, "items": pack_items}))
    if cpu:
        packed = {it["id"] for it, _ in chosen}
        dups = [r for r in cpu.values() if r.get("verdict") == "duplicate" and r.get("duplicate_of") in packed]  # inherit at collect
        (out / "cpu_rows.jsonl").write_text("".join(json.dumps(c) + "\n" for _, c in chosen if c) + "".join(json.dumps(r) + "\n" for r in dups))
    sha, commit = J.judge_sha(out / "judge"), J.judge_commit()
    results = f"oracle-results/gen2-{round_id}"
    refs_sha = J.sha256(pathlib.Path(refs_manifest).read_bytes()) if refs_manifest else None
    cl = ([f"--group-size {group_size}"] + (["--validate-refs"] if validate_refs else []) + (["--build-refs"] if build_refs_on_host else []))
    subs = {"__CLEAN_CACHE__": CLEAN_CACHE_SH, "__POST__": post or ":", "__REFS_SHA__": f"--refs-manifest-sha256 {refs_sha}" if refs_sha else "", "__CRASHLOOP__": " ".join(cl),
            "__PACK__": pack_id, "__ROUND__": round_id, "__OWNER__": owner, "__N_ITEMS__": str(len(pack_items)),
            "__SHARDS__": str(shards), "__JUDGE_SHA__": sha, "__COMMIT__": commit, "__TIMEOUT__": str(timeout), "__RESULTS__": results}
    sh = RUN_SH
    for k, v in subs.items():
        sh = sh.replace(k, v)
    (out / "run.sh").write_text(sh)
    (out / "run.sh").chmod(0o755)
    (out / "README.md").write_text(README.format(pack=pack_id, round=round_id, n=len(pack_items), sha=sha, results=results,
                                                 shards=shards, extra=readme_extra))
    m = {"round": round_id, "pack_id": pack_id, "owner": owner, "judge_sha": sha, "judge_commit": commit, "n_items": len(pack_items),
         "shards": shards, "timeout_s": timeout, "results_branch": results, "results": f"verdicts/{pack_id}.jsonl",
         "labels_status": J.LABELS_STATUS, "refs_manifest_sha256": refs_sha, "validate_refs": validate_refs,
         "build_refs_on_host": build_refs_on_host, "group_size": group_size,
         "excluded_tasks": {t: w for t, w in excluded_tasks.items() if any(it["task"] == t for it in items)},
         "files": {str(p.relative_to(out)): J.sha256(p.read_bytes()) for p in sorted(out.rglob("*")) if p.is_file()},
         "items": [{"id": it["id"], "task": it["task"], "code_sha256": J.sha256(it["code"]), "task_sha256": J.sha256(it["task_code"]),
                    "sizes_sha256": J.sha256(json.dumps(it["sizes"], sort_keys=True)), "do_not_train": J.DO_NOT_TRAIN in it["code"],
                    "cpu_decision": (c or {}).get("decision"), "sizes_to_check": pi["sizes_to_check"]}
                   for (it, c), pi in zip(chosen, pack_items)]}
    (out / "MANIFEST.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--round", required=True); ap.add_argument("--pack-id"); ap.add_argument("--owner", required=True)
    ap.add_argument("--cpu-rows"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--timeout", type=int, default=J.TIMEOUT_S)
    ap.add_argument("--refs-manifest", help="build_refs.py's refs_manifest.json; ship its folder and set JV2_REFS on the VM")
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--preflight", help="preflight.py's task_preflight.json: leave out the tasks whose reference cannot compile")
    ap.add_argument("--max-rss-gb", type=float, help="with --preflight: also leave out tasks whose CPU reference RSS is over this")
    ap.add_argument("--max-seconds", type=float, help="with --preflight: also leave out tasks whose CPU reference takes longer at a size")
    a = ap.parse_args(argv)
    cpu_rows = J.read_rows(a.cpu_rows) if a.cpu_rows else None
    items = J.load_items(a.items)
    excluded = None
    if a.preflight:
        import preflight
        excluded = preflight.exclusions(json.loads(pathlib.Path(a.preflight).read_text()), items, a.max_rss_gb, a.max_seconds)
    m = build(items, pathlib.Path(a.out), round_id=a.round, pack_id=a.pack_id or f"{a.round}-p000", owner=a.owner,
              shards=a.shards, timeout=a.timeout, cpu_rows=cpu_rows, include_all=a.all, refs_manifest=a.refs_manifest,
              group_size=a.group_size, excluded_tasks=excluded)
    print(f"{a.out}: {m['n_items']} items, {m['shards']} shard(s), judge_sha {m['judge_sha']}; results on {m['results_branch']}")


if __name__ == "__main__":
    main()
