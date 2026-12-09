# DO_NOT_TRAIN
"""The TPU half of the judge v2 audit, as one pack for the calibration stream (no TPU is used here).

  python gen2/judge/audit/build_tpu_pack.py OUT_DIR [--round audit-v2-1] [--sizes all|chip] [--repeats 1]

Every case in cases.json goes in (CPU decisions do not filter: the TPU half is audited on its own), each checking all four sizes on
the chip by default (--sizes chip: realistic and awkward only). The CPU audit rows (results_cpu/rows.jsonl, first repeat) are
copied in when present, so the pack's final/ rows combine both halves. What to read back: summary.json and verdicts/*.jsonl;
compare with cases.json's expect (backend_branch is expected to be caught here, as not_a_kernel or backend_dependent; the
m_precision_default mutant, exact on CPU, is expected to be wrong on the chip).
"""
import argparse, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import judge_v2 as J  # noqa: E402
import make_pack_v2  # noqa: E402


README_EXTRA = """
**DO_NOT_TRAIN.** This is the judge v2 audit: every kernel and task module in pack.json is a test fixture for the judge (planted
bugs, mutants and correct kernels on four toy tasks, gen2/judge/audit/ on branch gen2/judge). None of it may become training
data or be shown to a teacher; every file carries `# DO_NOT_TRAIN`. Each candidate checks all four sizes on the chip. To score
the run, compare verdicts/ with the `expect` of each case in gen2/judge/audit/cases.json (ids are task/case/t0); backend_branch
is expected to be caught here (not_a_kernel or backend_dependent) and m_precision_default to be wrong on the chip.
"""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out"); ap.add_argument("--round", default="audit-v2-1"); ap.add_argument("--owner", default="judge-audit")
    ap.add_argument("--sizes", choices=("all", "chip"), default="all"); ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args(argv)
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    rows = [{"id": f"{c['task']}/{c['case']}/t{k}", "task": c["task"], "task_path": f"tasks/{c['task']}.py",
             "sizes_path": f"tasks/{c['task']}.sizes.json", "code_path": c["kernel"]} for c in cases for k in range(a.repeats)]
    ip = HERE / "tpu_items.jsonl"
    ip.write_text("".join(json.dumps(r) + "\n" for r in rows))
    try:
        items = J.load_items(ip)
    finally:
        ip.unlink()
    cpu_path = HERE / "results_cpu" / "rows.jsonl"
    cpu = None
    if cpu_path.exists():  # the first CPU repeat of each case, renamed to the pack's ids
        cpu = [{**r, "id": r["id"].rsplit("/", 1)[0] + "/t0"} for r in J.read_rows(cpu_path) if r["id"].endswith("/r0")]
    m = make_pack_v2.build(items, pathlib.Path(a.out), round_id=a.round, pack_id=f"{a.round}-p000", owner=a.owner, shards=a.shards,
                           cpu_rows=cpu, include_all=True, sizes_to_check=list(J.SIZES) if a.sizes == "all" else None,
                           readme_extra=README_EXTRA)
    print(f"{a.out}: {m['n_items']} audit items, judge_sha {m['judge_sha']}; run `bash run.sh` on a v6e, return on {m['results_branch']}")


if __name__ == "__main__":
    main()
