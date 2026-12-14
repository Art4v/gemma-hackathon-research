"""Build the precise references of a pack ahead of time on a CPU machine, so the TPU half does not compute them on the chip
(Karthik's side and Hruday's agent, issue #5 comment 7570173133; the calibration measured the reference at ~80% of chip time and
the precise answer at 65-78% of that).

  JAX_PLATFORMS=cpu python3 judge/build_refs.py PACK_DIR --out REFS_DIR [--sizes realistic awkward] [--workers 1]

Standalone: needs only the pack folder (judge/ and pack.json) and jax 0.10.2 on a large-memory CPU VM (EC2 or GCP). For every
task in pack.json it draws the round's seeds (os.urandom, once, at build time: the TPU half then uses exactly these), builds the
inputs as the chip will (inputs_v2), computes the float32 precision-"highest" answer for each size and variant, and writes:
  REFS_DIR/<task key>/precise-<size>-<variant>-<seed>.npz   the answer's output leaves (allow_pickle=False)
  REFS_DIR/<task key>/precise-<size>-<variant>-<seed>.json  legal, level, inputs_sha (sha256 of the inputs), record, precision
  REFS_DIR/refs_manifest.json                               round, seeds per task, sha256 of every file above, build host
Resumable: a task whose files are listed in refs_manifest.json is skipped. The task key is the sha256 of the task module and of
its sizes.json (RefCache.task_key). Put refs_manifest.json's sha256 in the pack's MANIFEST (make_pack_v2.py --refs-manifest) and
ship REFS_DIR with the pack; the TPU half (tpu_v2.py --refs REFS_DIR) checks every hash before use and computes on the chip
whatever is missing, mismatched, or built from different inputs (row field ref_source: cpu_prebuilt | chip).

What stays on the chip: XLA default's output and timing (the 2x-XLA rule, upstream's column and the speedups are about the
chip's XLA), the bf16 run of upstream's column for float32 tasks, and every candidate.
"""
import argparse, datetime as dt, json, os, pathlib, platform, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import judge_v2 as J  # noqa: E402
import inputs_v2 as iv  # noqa: E402

CPU_SIZES_DEFAULT = ("realistic", "awkward")


def _name(size: str, variant: str, seed: int) -> str:
    return f"precise-{size}-{variant}-{seed}"


def save_precise(root: pathlib.Path, tkey: str, size: str, seeds: dict, precise: dict, C) -> dict:
    """Write one size's precise answers; return {relpath: sha256}."""
    import numpy as np
    d = root / tkey
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for v, p in precise.items():
        base = d / _name(size, v, seeds[v])
        meta = {k: x for k, x in p.items() if k != "want"}
        if p.get("legal"):
            leaves = C.jax.tree_util.tree_leaves(p["want"])
            with open(str(base) + ".npz.tmp", "wb") as fh:
                np.savez(fh, **{f"leaf_{i}": np.asarray(a, np.float32) for i, a in enumerate(leaves)})
            os.replace(str(base) + ".npz.tmp", str(base) + ".npz")
            meta["n_leaves"] = len(leaves)
            files[f"{tkey}/{base.name}.npz"] = J.sha256(pathlib.Path(str(base) + ".npz").read_bytes())
        pathlib.Path(str(base) + ".json").write_text(C.dumps(meta))
        files[f"{tkey}/{base.name}.json"] = J.sha256(pathlib.Path(str(base) + ".json").read_bytes())
    return files


def load_precise(root: pathlib.Path, manifest: dict, tkey: str, size: str, seeds: dict) -> dict:
    """{variant: precise answer} for one size, every file checked against refs_manifest.json's sha256. A missing or mismatched file
    gives {"load_error": why} for that variant (the chip then computes it)."""
    import numpy as np
    out = {}
    skipped = ((manifest.get("tasks") or {}).get(tkey) or {}).get("skipped", {}).get(size)
    for v in iv.VARIANTS:
        rel = f"{tkey}/{_name(size, v, seeds[v])}"
        if skipped:
            out[v] = {"legal": True, "load_error": f"skipped at build: {skipped}", "level": 0}
            continue
        try:
            mj = root / (rel + ".json")
            want_sha = manifest["files"].get(rel + ".json")
            if not mj.exists() or want_sha is None:
                raise FileNotFoundError(f"{rel}.json missing")
            b = mj.read_bytes()
            if J.sha256(b) != want_sha:
                raise ValueError(f"{rel}.json sha256 differs from refs_manifest.json")
            meta = json.loads(b)
            if meta.get("legal"):
                mz = root / (rel + ".npz")
                bz = mz.read_bytes()
                if J.sha256(bz) != manifest["files"].get(rel + ".npz"):
                    raise ValueError(f"{rel}.npz sha256 differs from refs_manifest.json")
                import io
                with np.load(io.BytesIO(bz), allow_pickle=False) as z:
                    meta["want"] = [z[f"leaf_{i}"] for i in range(meta["n_leaves"])]
            out[v] = meta
        except Exception as e:  # noqa: BLE001  any problem: the chip computes this one
            out[v] = {"legal": True, "load_error": f"{type(e).__name__}: {e}", "level": 0}
    return out


def read_manifest(root: pathlib.Path) -> dict:
    p = pathlib.Path(root) / "refs_manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"files": {}, "tasks": {}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack"); ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", nargs="*", default=list(CPU_SIZES_DEFAULT))
    ap.add_argument("--only-tasks", nargs="*", help="build these tasks only")
    ap.add_argument("--cpu-smoke", action="store_true", help="as tpu_v2 --cpu-smoke: realistic and awkward mean the small sizes")
    ap.add_argument("--max-output-gb", type=float, default=1.0, help="skip a (task, size) whose three float32 answers exceed this "
                    "(the chip computes it): on the ports sample 1 GB keeps 81%% of (task, size) entries and 264 of 2,808 GB")
    a = ap.parse_args(argv)
    import core_v2 as C
    C.init(cpu=True)
    pack = json.loads((pathlib.Path(a.pack) / "pack.json").read_text())
    root = pathlib.Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    man = read_manifest(root)
    man.setdefault("round", pack.get("round"))
    man.update(judge_sha=J.judge_sha(HERE), jax=C.jax.__version__, host=platform.machine(), platform=platform.platform(),
               cpu_count=os.cpu_count())
    for name, spec in sorted(pack["tasks"].items()):
        if a.only_tasks and name not in a.only_tasks:
            continue
        import core_v2
        tkey = core_v2.RefCache.task_key(spec["code"], spec["sizes"])
        t = man["tasks"].setdefault(tkey, {"task": name, "seeds": iv.fresh_seeds(J.SIZES), "sizes": {}})
        task = C.Task(name, spec["code"], spec["sizes"])
        if a.cpu_smoke:
            task.sizes = {**task.sizes, "realistic": task.sizes["small"], "awkward": task.sizes["small_awkward"]}
        for size in a.sizes:
            if size in t["sizes"] or size in t.get("skipped", {}):
                continue
            t0 = time.time()
            ab = task.abstract(size)
            f32 = lambda x: C.jax.ShapeDtypeStruct(x.shape, C.jnp.float32) if C.jnp.issubdtype(x.dtype, C.jnp.floating) else x
            outs = C.jax.tree_util.tree_leaves(C.jax.eval_shape(task.mod.workload, *[f32(x) for x in ab]))
            nbytes = 3 * sum(int(C.np.prod(o.shape)) * 4 for o in outs)
            if nbytes > a.max_output_gb * 1e9:
                t.setdefault("skipped", {})[size] = f"three float32 answers are {nbytes / 1e9:.1f} GB > {a.max_output_gb} GB: chip computes"
                (root / "refs_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
                print(name, size, t["skipped"][size], flush=True)
                continue
            precise = C.build_precise(task, size, t["seeds"][size])
            files = save_precise(root, tkey, size, t["seeds"][size], precise, C)
            man["files"].update(files)
            t["sizes"][size] = {"wall_s": round(time.time() - t0, 2), "legal": {v: p.get("legal") for v, p in precise.items()}}
            man["built_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            (root / "refs_manifest.json").write_text(json.dumps(man, indent=1) + "\n")  # after every size: resumable
            print(name, size, t["sizes"][size], flush=True)
            del precise
            C.jax.clear_caches()
    print(f"{root}/refs_manifest.json: {len(man['files'])} files; sha256 {J.sha256((root / 'refs_manifest.json').read_bytes())}")


if __name__ == "__main__":
    main()
