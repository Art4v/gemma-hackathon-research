"""VMEM block-bytes estimate (Karthik's CPU cascade, stage 4), copied for judge v2.

vmem_walk and _vmem_limit are copied unchanged from gen2/cpu_judge/child.py on branch karthik/gen2-cpu-judge @ 3054954 (which
copied vmem_walk from dataset/scripts/v3_block_bytes.py, repo commit 1c10e7a); the limits and the decision are from that
branch's gen2/cpu_judge/cascade.py. Measured there: a 32 MiB estimate caught 18 of 26 chip VMEM failures with 0 of 114
chip-correct kernels over it. A lower bound: in-kernel temporaries are not counted.
"""

DEFAULT_SCOPED_VMEM = 32 * 2 ** 20  # v6e scoped VMEM when a kernel sets no vmem_limit_bytes
V6E_VMEM = 128 * 2 ** 20  # physical; a kernel's own limit cannot buy more than this


def _vmem_limit(cp, depth: int = 0):
    """The kernel's own vmem_limit_bytes from compiler_params (dict or dataclass, maybe nested), else None. From v3_block_bytes.py."""
    if cp is None or depth > 3:
        return None
    v = cp.get("vmem_limit_bytes") if isinstance(cp, dict) else getattr(cp, "vmem_limit_bytes", None)
    if isinstance(v, int):
        return v
    for s in (cp.values() if isinstance(cp, dict) else []):
        v = _vmem_limit(s, depth + 1)
        if v is not None:
            return v
    return None


def vmem_walk(jaxpr, np, out: list, tiles: set | None = None) -> list:
    """Per pallas_call: (2 x VMEM block bytes, VMEM scratch bytes, own limit). Copied from dataset/scripts/v3_block_bytes.py (repo
    commit 1c10e7a); blocks in ANY/SMEM skipped, squeezed dims count 1, in-kernel temporaries not counted (a lower bound).
    tiles, when given, collects (array dim, block dim) for every blocked dimension with an int block above 1 that is smaller than
    the array dim or does not divide it (second_config/ derives its non-dividing sizes from these)."""
    for e in jaxpr.eqns:
        if e.primitive.name == "pallas_call":
            gm, total = e.params["grid_mapping"], 0
            for bm in gm.block_mappings:
                if tiles is not None:
                    for d, b in zip(getattr(bm.array_aval, "shape", ()), getattr(bm, "block_shape", ()) or ()):
                        b = getattr(b, "block_size", b)
                        if isinstance(d, int) and isinstance(b, int) and 1 < b and (b < d or d % b):
                            tiles.add((d, b))
                ms = str(getattr(getattr(bm, "block_aval", None), "memory_space", "default")).lower()
                if ms not in ("default", "vmem", "none"):
                    continue
                shape = [getattr(d, "block_size", d) if not isinstance(d, int) else d for d in getattr(bm, "block_shape", ())]
                n = 1
                for d in shape:
                    n *= d if isinstance(d, int) else 1
                total += n * np.dtype(bm.array_aval.dtype).itemsize
            ns, scratch = getattr(gm, "num_scratch_operands", 0) or 0, 0
            for v in (e.params["jaxpr"].invars[-ns:] if ns else []):
                if "vmem" in str(getattr(v.aval, "memory_space", "")).lower():
                    try:
                        scratch += int(np.prod(v.aval.shape)) * np.dtype(v.aval.dtype).itemsize
                    except Exception:  # noqa: BLE001  a semaphore or odd aval has no byte size: not VMEM data
                        pass
            out.append((2 * total, scratch, _vmem_limit(e.params.get("compiler_params"))))
        for p in e.params.values():
            for s in (p if isinstance(p, (list, tuple)) else [p]):
                j = getattr(s, "jaxpr", s)
                if hasattr(j, "eqns"):
                    vmem_walk(j, np, out, tiles)
    return out



def estimate(jaxpr, np) -> dict:
    """cascade.py's stage 4 on one traced jaxpr: the worst pallas_call's 2 x block bytes + VMEM scratch, against
    min(own vmem_limit_bytes or 32 MiB, 128 MiB). verdict: over | under | abstain (no pallas_call)."""
    calls = vmem_walk(jaxpr, np, [])
    if not calls:
        return {"verdict": "abstain", "reason": "no pallas_call"}
    worst = max(calls, key=lambda c: c[0] + c[1])
    total, limit = worst[0] + worst[1], min(worst[2] or DEFAULT_SCOPED_VMEM, V6E_VMEM)
    return {"verdict": "over" if total > limit else "under", "total_bytes": int(total), "limit_bytes": int(limit),
            "own_limit": worst[2], "calls": len(calls)}
