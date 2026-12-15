"""Score G2: precision of the CPU judge (--tpu-compile) accepts against the final chip verdicts.

Usage: python3 score.py rows.jsonl chip.json base_ok.json
Scored set: ids the pilot's CPU tier marked cpu_ok whose final chip verdict is not harness_* (the 142).
Also reports rows outside that set that the new run accepts, so nothing is silently dropped.
"""
import json, math, sys
from collections import Counter

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

rows = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
chip = json.load(open(sys.argv[2]))
base_ok = set(json.load(open(sys.argv[3])))
scored = [i for i in chip if i in base_ok and not chip[i]["verdict"].startswith("harness")]
assert all(i in rows for i in scored), "missing rows for scored ids"
print("scored", len(scored), "| new-run CPU verdicts over all", len(rows), dict(Counter(r["verdict"] for r in rows.values())))
for label, keep in (("all", lambda i: True), ("bf16", lambda i: chip[i]["dtype"] == "bfloat16"), ("f32", lambda i: chip[i]["dtype"] == "float32")):
    s = [i for i in scored if keep(i)]
    acc = [i for i in s if rows[i]["verdict"] == "cpu_ok"]
    tp = sum(chip[i]["verdict"] == "correct" for i in acc)
    lo, hi = wilson(tp, len(acc))
    base_tp = sum(chip[i]["verdict"] == "correct" for i in s); blo, bhi = wilson(base_tp, len(s))
    fr = [i for i in s if chip[i]["verdict"] == "correct" and rows[i]["verdict"] != "cpu_ok"]
    fa = Counter(chip[i]["verdict"] for i in acc if chip[i]["verdict"] != "correct")
    caught = Counter(f"{chip[i]['verdict']}->{rows[i]['verdict']}" for i in s if chip[i]["verdict"] != "correct" and rows[i]["verdict"] != "cpu_ok")
    print(f"[{label}] without compile {base_tp}/{len(s)} = {base_tp/len(s):.3f} ({blo:.3f}-{bhi:.3f})")
    print(f"[{label}] with compile    {tp}/{len(acc)} = {tp/len(acc):.3f} ({lo:.3f}-{hi:.3f}); false rejects {len(fr)} {fr}")
    print(f"[{label}] false accepts left {dict(fa)}; caught by compile {dict(caught)}")
other = [i for i in rows if i not in scored and rows[i]["verdict"] == "cpu_ok"]
print("accepted outside the scored set:", [(i, chip[i]["verdict"], i in base_ok) for i in other])
