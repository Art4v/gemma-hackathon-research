"""Kimi K3.1 teacher kernels (new pool, first attempt, ids kimiN1/...) with their TPU v6e verdict, rebuilt the way the team's
kimi/tpu/build_items_n.py built the oracle packs: code from out/new/k31_*.jsonl (ok rows), reference from new/new_refs.jsonl. Only
problems with exactly one distinct ok code are kept (the builder's last-row-wins order is not recoverable), and only rows whose
reference hash equals the verdict's ref_sha256. Halt victims (harness_oom) carry no verdict on their kernel and are dropped.
Read with `git show` from the team's clone; nothing is checked out.

  python3 -I kimi.py   # composition of the stratified sample
"""
import collections, hashlib, json, random, subprocess

from labelled import REPO, SEED

CODE_REF, RESULTS_REF = "archive/hruday/kimi-k31", "origin/hruday/archive-local"
CODE_FILES = ("kimi/data/out/new/k31_new_global_s0.jsonl", "kimi/data/out/new/k31_new_us_s1.jsonl",
              "kimi/data/out/new/k31_scale_global_s0.jsonl", "kimi/data/out/new/k31_scale_us_s1.jsonl")
REF_FILES = ("kimi/data/new/new_refs.jsonl",)
QUOTA = {"pass": 25, "correct_slow": 10, "wrong": 20, "compile": 20, "mosaic": 15, "vmem": 10, "runtime": 10}


def _show(ref: str, path: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{path}"], capture_output=True, text=True, check=True).stdout


def _jsonl(text: str) -> list:
    out = []
    for l in text.splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def all_items() -> list:
    codes = collections.defaultdict(set)
    for f in CODE_FILES:
        for d in _jsonl(_show(CODE_REF, f)):
            if d.get("ok") and d.get("code"):
                codes[d["problem_id"]].add(d["code"])
    refs = {x["problem_id"]: x["ref_code"] for f in REF_FILES for x in _jsonl(_show(CODE_REF, f))}
    names = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", RESULTS_REF, "archive/oracle-results/results/"],
                           capture_output=True, text=True, check=True).stdout.split()
    items, seen = [], set()
    for n in sorted(x for x in names if "/kimi-n1" in x and x.endswith(".jsonl")):
        for v in _jsonl(_show(RESULTS_REF, n)):
            if v.get("meta") or not v.get("id", "").startswith("kimiN1/") or v.get("verdict") == "harness_oom":
                continue
            pid = v["id"].split("/", 1)[1]
            if pid in seen or len(codes.get(pid, ())) != 1 or pid not in refs:
                continue
            if hashlib.sha256(refs[pid].encode()).hexdigest() != v.get("ref_sha256"):
                continue
            seen.add(pid)
            items.append({"key": f"kimi:{v['id']}", "run": "kimi-k31-n1", "id": v["id"], "task": v["task"], "source": "kimi",
                          "level1": False, "chip": v["verdict"], "chip_stage": v.get("failed_stage"), "input_dtype": v.get("input_dtype"),
                          "chip_msg": (v.get("msg") or v.get("feedback") or "")[-400:],
                          "chip_bad_seeds": [s["seed"] for s in v.get("per_seed") or [] if not s.get("ok")],
                          "err_xla_chip": next((s["err_xla_default"] for s in v.get("per_seed") or [] if s.get("seed") == 0), None),
                          "code": next(iter(codes[pid])), "ref": refs[pid], "ref_ok": True})
    return items


def sample(items: list | None = None) -> list:
    items = all_items() if items is None else items
    rng, out = random.Random(SEED), []
    for v, n in QUOTA.items():
        pool = sorted((x for x in items if x["chip"] == v), key=lambda x: x["key"])
        out += rng.sample(pool, min(n, len(pool)))
    return out


if __name__ == "__main__":
    its = all_items()
    print(len(its), "usable Kimi n1 rows:", collections.Counter(x["chip"] for x in its))
    s = sample(its)
    print(len(s), "sampled:", collections.Counter(x["chip"] for x in s), "tasks:", len({x["task"] for x in s}))
