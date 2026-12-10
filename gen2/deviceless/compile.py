"""Gate G1: compile each pack item's kernel for a virtual TPU v6e-1 on a CPU-only host ("deviceless" AOT compile, libtpu's real
Mosaic and XLA:TPU compilers), so chip-side compile failures (Mosaic, VMEM) can be caught without a chip.

  python -I compile.py PACK.json OUT.jsonl [--workers 4] [--timeout 300]   # parent: one subprocess per item, resumable
  python -I compile.py --child < item.json                                    # one item; prints one '@@' JSON line

Needs jax[tpu]==0.10.2 (G1 ran jax 0.10.2, jaxlib 0.10.2, libtpu 0.0.42.1, numpy 2.5.5, Python 3.12 on an n2-standard-8 with
no TPU) and gen2/cpu_judge/oracle_copy next to this folder. Runs with JAX_PLATFORMS=cpu: the
only devices are CPU, and the v6e device comes from jax.experimental.topologies as a compile-only device. Kernel text is never
edited. Inputs are the reference's create_inputs() under jax.eval_shape (as the chip oracle's Task.load did: the task's own
default dtype and CONFIG), placed on the v6e device with SingleDeviceSharding; nothing is allocated.
"""
import argparse, concurrent.futures as cf, json, os, pathlib, subprocess, sys, tempfile, threading, time

HERE = pathlib.Path(__file__).resolve().parent
ORACLE = HERE.parent / "cpu_judge" / "oracle_copy"
# v6e-1, as MaxText's accelerator_to_spec_map names it
TOPOLOGY = dict(platform="tpu", topology_name="v6e:1x1", chip_config_name="default", chips_per_host_bounds=(1, 1, 1),
                num_slices=1, wrap=(False, False, False))
SCREEN_SKIP = "screen"


def child() -> None:
    p = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # the candidate's prints go to stderr
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"  # libtpu takes a host-wide lockfile; parallel children each load it
    sys.path[:0] = [str(ORACLE)]
    import tpu_oracle as o
    o.init(cpu_smoke=True)
    jax = o.jax
    from jax.experimental import topologies
    from jax._src.pallas.mosaic import tpu_info
    res, stage, t0 = {}, "topology", time.time()
    try:
        dev = topologies.get_topology_desc(**TOPOLOGY).devices[0]
        sh = jax.sharding.SingleDeviceSharding(dev)
        stage = "ref"
        task = o.Task(p["task"], p["ref"])
        task.load()
        res["input_dtype"], res["shapes"] = task.info["input_dtype"], task.info["shapes"]
        on_dev = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh) if isinstance(x, jax.ShapeDtypeStruct) else x
        args = [x if i in task.static else jax.tree_util.tree_map(on_dev, x) for i, x in enumerate(task.abstract)]
        stage = "load"
        with tempfile.TemporaryDirectory() as d:
            cand = o.tc.load(p["code"], "cand", d)
            # Pallas reads the chip (tiling, generation) from the default device; on this host that is the CPU unless set
            with jax.default_device(dev):
                res["device_kind"] = tpu_info.get_device_kind()
                stage = "lower"
                t1 = time.time()
                low = jax.jit(cand.workload, static_argnums=task.static).trace(*args).lower()
                res["lower_s"] = round(time.time() - t1, 3)
                stage = "compile"
                t1 = time.time()
                comp = low.compile()
                res["compile_s"] = round(time.time() - t1, 3)
        m = comp.memory_analysis()
        res.update(verdict="ok", hbm_temp=m.temp_size_in_bytes, hbm_args=m.argument_size_in_bytes, hbm_out=m.output_size_in_bytes)
    except BaseException as e:  # noqa: BLE001  any failure, SystemExit from candidate top-level code included, is the result
        if isinstance(e, KeyboardInterrupt):
            raise
        msg = str(e)
        res.update(verdict="fail", stage=stage, error=type(e).__name__, msg=msg,
                   cls=o.classify_error("compile" if stage in ("load", "lower", "compile") else "ref", type(e).__name__, msg))
    res["s"] = round(time.time() - t0, 3)
    out.write("@@" + json.dumps(res, default=str) + "\n")
    out.flush()


def run_one(item: dict, timeout: float) -> dict:
    """The child for one item, its own process; peak RSS from wait4 for that process alone."""
    t0 = time.time()
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        pr = subprocess.Popen([sys.executable, "-I", __file__, "--child"], stdin=subprocess.PIPE, stdout=fo, stderr=fe)
        pr.stdin.write(json.dumps({k: item[k] for k in ("task", "ref", "code")}).encode())
        pr.stdin.close()
        timer = threading.Timer(timeout, pr.kill)
        timer.start()
        _, status, ru = os.wait4(pr.pid, 0)
        timer.cancel()
        pr.returncode = os.waitstatus_to_exitcode(status)
        fo.seek(0), fe.seek(0)
        got = [l[2:] for l in fo.read().decode(errors="replace").splitlines() if l.startswith("@@")]
        err = fe.read().decode(errors="replace")
    wall = round(time.time() - t0, 2)
    base = {"key": item["key"], "wall_s": wall, "peak_rss_mb": round(ru.ru_maxrss / 1024, 1), "rc": pr.returncode}
    if got:
        return {**base, **json.loads(got[-1])}
    end = "timeout" if wall >= timeout else "crash"
    return {**base, "verdict": end, "stderr_tail": err[-3000:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    items = json.loads(pathlib.Path(a.pack).read_text())
    if a.only:
        items = [x for x in items if x["key"] in set(a.only.split(","))]
    out = pathlib.Path(a.out)
    done = {json.loads(l)["key"] for l in out.read_text().splitlines()} if out.exists() else set()
    lock = threading.Lock()

    def one(it: dict) -> str:
        r = ({"key": it["key"], "verdict": "not_run", "reason": f"{SCREEN_SKIP}: {it['screen']}"} if it["screen"]
             else run_one(it, a.timeout))
        with lock, out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        return f"{r['verdict']} {r.get('cls', '')} {r.get('wall_s', '')}s"

    todo = [x for x in items if x["key"] not in done]
    print(f"{len(todo)} items, {a.workers} workers", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for it, msg in zip(todo, ex.map(one, todo)):
            print(it["key"], it["chip"], "->", msg, flush=True)


if __name__ == "__main__":
    child() if sys.argv[1:] == ["--child"] else main()
