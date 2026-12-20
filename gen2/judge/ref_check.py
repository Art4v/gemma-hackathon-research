"""Is a task's own answer key accurate enough? For each task, size and input variant: the judge's float32 key against the float64
answer (core_v2.key64). Not in judge_v2.JUDGE_FILES: it decides nothing at judging time.

  python -I gen2/judge/ref_check.py --tasks-dir gen2/tasks --list IDS.json --out OUT.jsonl [--sizes small small_awkward]
                                    [--seeds 2] [--shard I N] [--max-flops 2e12] [--max-gb 6]

The question each row answers: would a PERFECT kernel (the float64 answer rounded to the task's dtype) fail against the float32
key under the judge's rule? perfect_rejected true means the key is wrong there. xla_default is the CPU's, not the chip's.
Resumable: (task, size) pairs already in OUT are skipped.
"""
import argparse, json, pathlib, sys, time, zlib

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks-dir", required=True); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", nargs="*", default=["small", "small_awkward"]); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--shard", nargs=2, type=int, default=[0, 1]); ap.add_argument("--max-flops", type=float, default=2e12)
    ap.add_argument("--max-gb", type=float, default=6.0)
    a = ap.parse_args(argv)
    import core_v2 as C, inputs_v2 as iv, judge_v2 as J
    C.init(cpu=True)
    jax, jnp, np, tc = C.jax, C.jnp, C.np, C.tc
    out = pathlib.Path(a.out)
    done = {(r["task"], r["size"]) for r in map(json.loads, out.open())} if out.exists() else set()
    with out.open("a") as fh:
        for name in json.loads(pathlib.Path(a.list).read_text())[a.shard[0]::a.shard[1]]:
            todo = [s for s in a.sizes if (name, s) not in done]
            if not todo:
                continue
            d = pathlib.Path(a.tasks_dir) / name
            try:
                t = C.Task(name, (d / "task.py").read_text(), json.loads((d / "sizes.json").read_text()))
            except Exception as e:  # noqa: BLE001
                fh.write(json.dumps({"task": name, "size": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n"); continue
            for size in todo:
                row, t0 = {"task": name, "size": size, "dtype": t.dtype, "checks": []}, time.time()
                fh.write(json.dumps({"task": name, "size": size, "started": True}) + "\n"); fh.flush()   # a killed task is not retried
                try:
                    floor = C.error_floor(t, size)["floor"]
                    for v in iv.VARIANTS:
                        for k in range(a.seeds if v != "own" else 1):
                            k32, k64 = None, {}
                            seed, lv = zlib.crc32(f"refcheck/{name}/{size}/{v}/{k}".encode()), 0
                            while iv.plan(v, seed, lv) is not None:
                                xs, _ = t.build(size, v, seed, lv, use_cache=False)
                                k64 = C.key64(t, xs, a.max_flops, a.max_gb * 1e9)   # first: it checks operations and memory before running
                                if "want" not in k64:
                                    break
                                k32 = C.answer_key(t, xs, {"precision": "f32_highest", "failed": []})
                                if k32 is not None and iv.all_finite(k32):
                                    break
                                lv, k32 = lv + 1, None
                            if "why" in k64:
                                row["checks"].append({"variant": v, "seed": seed, "level": lv, "why": k64["why"]}); break
                            if k32 is None:
                                row["checks"].append({"variant": v, "seed": seed, "legal": False}); continue
                            xla = C.host(jax.block_until_ready(jax.jit(t.mod.workload)(*xs)))
                            rnd = jax.tree_util.tree_map(lambda w, x: np.asarray(jnp.asarray(np.asarray(w, np.float32)).astype(
                                jnp.asarray(x).dtype)), k64["want"], xla)
                            ex, ep = tc.rel_err(k32, xla), tc.rel_err(k32, rnd)
                            row["checks"].append({"variant": v, "seed": seed, "level": lv, "err_key32": tc.rel_err(k64["want"], k32),
                                "err_xla": tc.rel_err(k64["want"], xla), "rounding": tc.rel_err(k64["want"], rnd),
                                "perfect_rejected": not (tc.close(k32, rnd) or J.xla_eq(ep, ex, floor))})
                            del xs, k32, k64, xla, rnd
                except Exception as e:  # noqa: BLE001
                    row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                row["wall_s"] = round(time.time() - t0, 2)
                fh.write(C.dumps(row) + "\n"); fh.flush()
                jax.clear_caches()


if __name__ == "__main__":
    main()
