"""Build the G1 item pack: the 323 chip-labelled items of cpu_judge/results/fidelity_v0.jsonl (mode chip) with kernel code,
reference, chip verdict, the CPU cascade's decision (cpu_judge/analyze.cascade) and the safety screen's answer. Pure Python plus
git through labelled.py and kimi.py; imports no JAX.

  GEN2_SCRATCH=<dir with src/repo and main_snapshot> python3 -I build_pack.py PACK.json
"""
import json, pathlib, sys

CJ = pathlib.Path(__file__).resolve().parent.parent / "cpu_judge"
sys.path[:0] = [str(CJ)]
import analyze, kimi, labelled  # noqa: E402
from screen import screen  # noqa: E402

META_KEYS = ("key", "task", "chip", "chip_stage", "input_dtype", "chip_msg", "code", "ref", "ref_ok")


def build() -> list:
    data = analyze.load(CJ / "results/fidelity_v0.jsonl")
    meta = {x["key"]: x for x in labelled.all_items() + kimi.all_items()}
    items = []
    for (key, mode), st in sorted(data.items()):
        if mode != "chip":
            continue
        m = meta[key]  # KeyError here means the clone does not match the one the fidelity study read
        dec, where, why = analyze.cascade(st)
        items.append({**{k: m.get(k) for k in META_KEYS}, "cpu_dec": dec, "cpu_where": where, "cpu_why": why,
                      "cpu_input_dtype": st.get("setup", {}).get("input_dtype"), "screen": screen(m["code"])})
    return items


if __name__ == "__main__":
    its = build()
    assert len(its) == 323, len(its)
    pathlib.Path(sys.argv[1]).write_text(json.dumps(its))
    print(len(its), "items;", sum(bool(x["screen"]) for x in its), "screened out")
