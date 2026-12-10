#!/usr/bin/env bash
# judge v2 TPU pack audit-1d-p000 (round audit-1d, judge-audit): 65 items, 1 shard(s); judge_sha ba03c6109840.
#   bash run.sh [--cpu-smoke]   -> verdicts/audit-1d-p000.jsonl (TPU rows), final/audit-1d-p000.jsonl (CPU + TPU), summary.json
# Resumable: rerun after any stop. Return everything under this folder (verdicts/, final/, summary.json, shards/, logs/,
# crashloop.json) on branch oracle-results/gen2-audit-1d. --cpu-smoke: interpret mode on CPU at the small sizes, plumbing only.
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
export JUDGE_COMMIT=e4725c4f PYTHONDONTWRITEBYTECODE=1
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
# the round's reference cache (seeds, precise and XLA answers, XLA timings), shared by every process and pack of round audit-1d
CACHE="${JV2_REF_CACHE:-$HOME/jv2_refcache}/audit-1d"
REFS=()
[ -n "${JV2_REFS:-}" ] && REFS=(--refs "$JV2_REFS" )
rc=0
"$PY" judge/crashloop_v2.py . --shards 1 --timeout 900 --ref-cache "$CACHE" ${REFS[@]+"${REFS[@]}"} --group-size 16 --validate-refs --build-refs $SMOKE || rc=$?
"$PY" audit/score_tpu.py . --cases audit/cases.json || echo "scoring failed (the run itself is unaffected)" >&2
exit $rc
