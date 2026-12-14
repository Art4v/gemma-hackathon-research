"""Run one task's reference workload alone on the chip, as judge v2's core_v2.answer_key/reference compile it:
f32 inputs at matmul precision highest, native dtype at highest, native dtype at XLA default. Each (size, mode) runs in
its own process so a compiler segfault is recorded as an exit code, not lost.
Usage (on the TPU VM, as the oracle user): python probe.py PACK_JSON TASK_ID [SIZE ...]  -> one JSON line per run on stdout."""
import json, pathlib, subprocess, sys, tempfile, time

CHILD = r'''
import importlib.util, json, sys, jax, jax.numpy as jnp
path, size, mode, dims, dtype = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5]
spec = importlib.util.spec_from_file_location("task_mod", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
xs = m.create_inputs(dims, dtype)
if mode == "f32_highest":
    xs = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, xs)
f = jax.jit(m.workload)
prec = "default" if mode == "native_default" else "highest"
with jax.default_matmul_precision(prec):
    ys = jax.block_until_ready(f(*xs))
print(json.dumps({"shapes": [list(y.shape) for y in jax.tree_util.tree_leaves(ys)], "device": jax.devices()[0].device_kind}))
'''

def main():
    pack, task_id, sizes = sys.argv[1], sys.argv[2], sys.argv[3:] or ["realistic", "awkward"]
    t = json.loads(pathlib.Path(pack).read_text())["tasks"][task_id]
    d = tempfile.mkdtemp(prefix="refprobe_")
    src = pathlib.Path(d, "task_mod.py"); src.write_text(t["code"])
    for size in sizes:
        for mode in ("f32_highest", "native_highest", "native_default"):
            t0 = time.time()
            p = subprocess.run([sys.executable, "-c", CHILD, str(src), size, mode, json.dumps(t["sizes"][size]), t["sizes"]["dtype"]],
                               capture_output=True, text=True, timeout=900)
            err = [l for l in p.stderr.splitlines() if "SIGSEGV" in l or "PC: @" in l or "Error" in l][:4]
            print(json.dumps({"task": task_id, "size": size, "mode": mode, "exit": p.returncode, "s": round(time.time() - t0, 1),
                              "out": p.stdout.strip()[-300:], "err": err}), flush=True)

if __name__ == "__main__":
    main()
