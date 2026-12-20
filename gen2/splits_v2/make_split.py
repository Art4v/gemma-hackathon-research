"""Split v2 and the batch-1 pick, from features.jsonl (one row per task; no task code). Deterministic; standard library only.

  python gen2/splits_v2/make_split.py        # writes split_v2_draft.json and batch1_pick.json next to this file

Uses task features only (family, op counts, sizes, reference checks), never any model's pass rate.
"""
import collections as C, json, pathlib, random

D = pathlib.Path(__file__).resolve().parent
F = [json.loads(l) for l in open(D / "features.jsonl")]
X = {r["task"]: r for r in F}
pool = [r["task"] for r in F if r["set"] == "pool"]
old = [r["task"] for r in F if r["set"] == "old_practice"]
ops = {t: C.Counter(X[t]["ops"]) for t in X}
n_ops = {t: sum(ops[t].values()) for t in X}
tiny = lambda t: X[t]["input_bytes"] < 1e6 and X[t]["work"] < 1e8
# Found by reading, after the first draw: a lookup whose index is always 0 (SCALE = 1.0 // 2), and two masks that are almost
# always constant.
READ_AND_DROPPED = {"kbook_10461_getsegpred", "kbook_1840_learnmaskeddefault", "kbook_4823_similaritymatrix"}


def jaccard(a, b):
    return sum((ops[a] & ops[b]).values()) / max(1, sum((ops[a] | ops[b]).values()))


def near(t, ref):
    r = X[t]["repo_hash"]
    return any(jaccard(t, p) >= .8 or (r and r == X[p]["repo_hash"] and jaccard(t, p) >= .5) for p in ref)


def quotas(tasks, cell, total, key):
    n = C.Counter(map(cell, tasks))
    q = {k: total * v / len(tasks) for k, v in n.items()}
    take = {k: int(v) for k, v in q.items()}
    for k in sorted(q, key=lambda k: key(q[k] - take[k], k)):
        if sum(take.values()) >= total:
            break
        take[k] += 1
    return take


def celler(tasks):
    L = sorted(n_ops[t] for t in tasks)
    lo, hi = L[len(L) // 3], L[2 * len(L) // 3]
    return lambda t: (X[t]["family"], (n_ops[t] > lo) + (n_ops[t] > hi))


def main():
    drop = {}
    for t in pool + old:
        if X[t]["reference"] not in ("ok", "unchecked"):
            drop[t] = X[t]["reference"]
        elif X[t]["shortcut"]:
            drop[t] = "answer can be reached while skipping real work"
    clean = [t for t in pool if t not in drop]
    ready = [t for t in clean if X[t]["cost_end"] == "exit" and not tiny(t)]
    # 1. practice_matched: 100 checked tasks, quotas = family x op-count tercile
    base = [t for t in clean if not tiny(t)]
    cell, rng = celler(base), random.Random(20261216)
    elig = [t for t in ready if not X[t]["pilot"] and not X[t]["high_similarity"]]
    take, matched = quotas(base, cell, 100, lambda r, k: -r), []
    for k, n in sorted(take.items()):
        c = sorted(t for t in elig if cell(t) == k)
        rng.shuffle(c)
        matched += c[:n]
    assert len(matched) == 100
    hard = [t for t in old if t not in drop]
    # 2. training: minus near-duplicates of either practice set, minus tasks dropped by reading
    s = set(matched)
    nd_m = [t for t in clean if t not in s and near(t, matched)]
    rest = [t for t in clean if t not in s and t not in set(nd_m)]
    nd_h = [t for t in rest if near(t, hard)]
    train = [t for t in rest if t not in set(nd_h) and t not in READ_AND_DROPPED]
    drop.update({t: "broken task found by reading" for t in READ_AND_DROPPED})
    batch = [t for t in train if t in set(ready)]
    json.dump({"status": "DRAFT, pending review (issue #5); 200 of the 500 tasks in practice_matched + batch1_pick have been read",
               "seed": 20261216, "drop": drop, "practice_matched": sorted(matched), "practice_hard": sorted(hard),
               "removed_near_practice_matched": sorted(nd_m), "removed_near_practice_hard": sorted(nd_h),
               "training_pool": sorted(train), "batch1_ready": sorted(batch)}, open(D / "split_v2_draft.json", "w"), indent=1)
    # 3. batch-1 pick: 400, same quota rule over the training pool; pilot tasks excluded
    base = [t for t in train if not tiny(t)]
    cell, rng = celler(base), random.Random(20261217)
    elig = [t for t in batch if not X[t]["pilot"]]
    take, pick, spare = quotas(base, cell, 400, lambda r, k: (-r, k)), [], {}
    for k in sorted(take):
        c = sorted(t for t in elig if cell(t) == k)
        rng.shuffle(c)
        pick += c[:take[k]]
        spare["|".join(map(str, k))] = c[take[k]:]
    extra = sorted(t for v in spare.values() for t in v)
    rng.shuffle(extra)
    extra = extra[:400 - len(pick)]
    pick += extra
    json.dump({"seed": 20261217, "picked": sorted(pick), "spares": {k: [t for t in v if t not in set(extra)] for k, v in spare.items()}},
              open(D / "batch1_pick.json", "w"), indent=1)
    print({"training_pool": len(train), "batch1_ready": len(batch), "practice_matched": len(matched), "practice_hard": len(hard),
           "near_matched": len(nd_m), "near_hard": len(nd_h), "dropped": len(drop), "picked": len(pick)})


if __name__ == "__main__":
    main()
