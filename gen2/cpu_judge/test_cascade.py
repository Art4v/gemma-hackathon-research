"""Replay cascade.decide over the saved fidelity rows (mode chip, 323 items) and check report I's figures. Stdlib only, no JAX.

  python3 -I test_cascade.py [ROWS]        # exit 1 on any miss

Replay, not re-run: every row in results/fidelity_v0.jsonl carries the chip label and each stage's verdict, error text, VMEM
bytes and own limit, which is all decide() reads. Checks:
- 323 items; 0 rejects among the 114 chip pass/correct_slow items except the named contract violation (report I section 4);
- 62 of 62 executed chip-side compile failures rejected;
- 0 abstain alarms;
- at least 18 chip-vmem items over the VMEM limit (fails at a 128 MiB threshold, which catches 8);
- no accept on a chip-wrong item (report I: none in the sample);
- synthetic rows: abstain raises an alarm, undecided ends are never accepted.
"""
import collections, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import cascade  # noqa: E402

CORRECT = {"pass", "correct_slow"}
CONTRACT_VIOLATION = "gemini-3.6-flash:docs/24k_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish/t1"


def load(path: pathlib.Path) -> dict:
    """{key: {stage: row}} for mode chip."""
    out = collections.defaultdict(dict)
    for r in map(json.loads, path.read_text().splitlines()):
        if r["mode"] == "chip":
            out[r["key"]][r["stage"]] = r
    return out


def vmem_over(r: dict) -> bool:
    """The VMEM stage's own verdict at cascade.VMEM_LIMIT, whatever stage decided the item (report I counts it this way)."""
    return r.get("total_bytes") is not None and r["total_bytes"] > min(r.get("own_limit") or cascade.VMEM_LIMIT, cascade.V6E_VMEM)


def synthetic() -> list:
    """Planted stage rows (no kernel code): each must give the decision and alarm listed."""
    ok = {"screen": {"verdict": "ok"}, "setup": {"verdict": "ok"}, "static": {"verdict": "static_ok"},
          "lower": {"verdict": "lowered"}, "vmem": {"verdict": "under", "total_bytes": 1, "own_limit": None}}
    cases = [
        ({**ok, "setup": {"verdict": "abstain", "reason": "reference: RuntimeError"}}, "undecided", True),
        ({**ok, "lower": {"verdict": "abstain", "reason": "setup: KeyError"}}, "undecided", True),
        ({**ok, "interpret": {"verdict": "abstain", "msg": "not implemented"}}, "undecided", True),
        ({**ok, "interpret": {"verdict": "crash", "stderr_tail": "Segmentation fault"}}, "undecided", True),
        ({**ok, "interpret": {"verdict": "too_large", "est_bytes": {"key": 9e9}}}, "undecided", False),
        ({**ok, "interpret": {"verdict": "memory_cap"}}, "undecided", False),
        ({**ok}, "undecided", True),  # interpret row missing
        ({**ok, "interpret": {"verdict": "correct"}}, "accept", False),
        ({**ok, "vmem": {"verdict": "under", "total_bytes": 40 * 2 ** 20, "own_limit": None}, "interpret": {"verdict": "correct"}}, "reject", False),
        ({**ok, "vmem": {"verdict": "under", "total_bytes": 40 * 2 ** 20, "own_limit": 64 * 2 ** 20}, "interpret": {"verdict": "correct"}}, "accept", False),
        ({**ok, "static": {"verdict": "not_a_kernel"}, "vmem": {"verdict": "abstain", "reason": "no pallas_call"}}, "reject", False),
        ({"screen": {"verdict": "skipped", "reason": "import time"}}, "undecided", False),
    ]
    return [f"synthetic case {i}: want {want}/alarm {alarm}, got {d['decision']}/alarm {bool(d['alarm'])}"
            for i, (st, want, alarm) in enumerate(cases) for d in [cascade.decide(st)] if (d["decision"], bool(d["alarm"])) != (want, alarm)]


def main(path: pathlib.Path) -> int:
    data = load(path)
    dec = {k: cascade.decide(st) for k, st in data.items()}
    chip = {k: st["screen"]["chip"] for k, st in data.items()}
    stage = {k: st["screen"].get("chip_stage") for k, st in data.items()}
    executed = {k for k, st in data.items() if st["screen"]["verdict"] == "ok"}
    correct = [k for k in data if chip[k] in CORRECT]
    false_rej = sorted(k for k in correct if dec[k]["decision"] == "reject")
    comp = [k for k in data if chip[k] == "compile" and stage[k] != "static" and k in executed]
    comp_rej = [k for k in comp if dec[k]["decision"] == "reject"]
    alarms = sorted(k for k in data if dec[k]["alarm"])
    vm = [k for k in data if chip[k] == "vmem" and k in executed]
    vm_over = [k for k in vm if vmem_over(data[k].get("vmem", {}))]
    wrong_acc = sorted(k for k in data if chip[k] == "wrong" and dec[k]["decision"] == "accept")
    no_text = sorted(k for k in data if dec[k]["decision"] == "reject" and not dec[k]["error"].strip())

    print(f"items {len(data)}; decisions {dict(collections.Counter(d['decision'] for d in dec.values()))}")
    print(f"deciding stage: {dict(collections.Counter(d['decision'] + '@' + d['stage'] for d in dec.values()))}")
    print(f"chip-correct {len(correct)}: accept {sum(dec[k]['decision'] == 'accept' for k in correct)}, reject {len(false_rej)}, "
          f"undecided {sum(dec[k]['decision'] == 'undecided' for k in correct)}")
    for k in false_rej:
        print(f"  false reject {k} at {dec[k]['stage']}: {dec[k]['error'][:160]}")
    print(f"executed chip compile failures {len(comp)}: rejected {len(comp_rej)}")
    print(f"abstain alarms {len(alarms)} {alarms[:5]}")
    print(f"chip vmem executed {len(vm)}: over the {cascade.VMEM_LIMIT // 2 ** 20} MiB limit or own limit {len(vm_over)}")
    print(f"chip-wrong accepted {len(wrong_acc)}; rejects without error text {len(no_text)}")

    misses = synthetic()
    misses += [f"items {len(data)} != 323"] if len(data) != 323 else []
    misses += [f"chip-correct {len(correct)} != 114"] if len(correct) != 114 else []
    misses += [f"false rejects {false_rej} != [{CONTRACT_VIOLATION}]"] if false_rej != [CONTRACT_VIOLATION] else []
    misses += [f"compile failures rejected {len(comp_rej)} of {len(comp)}, want 62 of 62"] if (len(comp_rej), len(comp)) != (62, 62) else []
    misses += [f"abstain alarms {alarms}"] if alarms else []
    misses += [f"VMEM catches {len(vm_over)} < 18"] if len(vm_over) < 18 else []
    misses += [f"chip-wrong accepted {wrong_acc}"] if wrong_acc else []
    misses += [f"rejects without error text {no_text}"] if no_text else []
    for m in misses:
        print("MISS", m)
    print("TEST_CASCADE", "PASSED" if not misses else f"FAILED ({len(misses)} misses)")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/fidelity_v0.jsonl"))
