#!/bin/bash
# Run as root on the replay VM (Ubuntu 22.04). Sandbox prerequisites for judge v2, then the oracle user's venv and checkouts.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -y -q bubblewrap git iptables curl
id oracle 2>/dev/null || useradd -m -s /bin/bash oracle
iptables -C OUTPUT -m owner --uid-owner oracle -d 169.254.169.254 -j REJECT 2>/dev/null || iptables -A OUTPUT -m owner --uid-owner oracle -d 169.254.169.254 -j REJECT
ip6tables -C OUTPUT -m owner --uid-owner oracle -d fd20:ce::254 -j REJECT 2>/dev/null || ip6tables -A OUTPUT -m owner --uid-owner oracle -d fd20:ce::254 -j REJECT
mkdir -p /opt/oracle && chown oracle:oracle /opt/oracle
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
sudo -u oracle -H bash -euxo pipefail <<'EOS'
export UV_PYTHON_INSTALL_DIR=/opt/oracle/py UV_CACHE_DIR=/opt/oracle/uvcache
cd /opt/oracle
uv venv -q --python 3.12 /opt/oracle/venv
uv pip install -q --python /opt/oracle/venv/bin/python "jax[tpu]==0.10.2" "scipy==1.18.1"
S=/opt/oracle/scratch; mkdir -p $S/src
git clone -q https://github.com/Art4v/gemma-hackathon-research $S/src/repo
git -C $S/src/repo fetch -q origin '+refs/tags/*:refs/tags/*' '+refs/heads/gen2/judge:refs/remotes/origin/gen2/judge' '+refs/heads/karthik/gen2-cpu-judge:refs/remotes/origin/karthik/gen2-cpu-judge'
git -C $S/src/repo worktree add --detach $S/main_snapshot 1c10e7a
git -C $S/src/repo worktree add --detach /opt/oracle/judge e4725c4
git -C $S/src/repo worktree add --detach /opt/oracle/karthik 64c2b96
/opt/oracle/venv/bin/python -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)"
uv pip list --python /opt/oracle/venv/bin/python 2>/dev/null | grep -i -E "jax|libtpu|numpy|scipy|ml.dtypes"
EOS
id oracle; iptables -S OUTPUT; ip6tables -S OUTPUT; bwrap --version; nproc; free -g | head -2
