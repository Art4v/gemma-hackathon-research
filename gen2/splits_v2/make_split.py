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
# Dec 20 task audit, applied after the draws so nothing else moves: lazy answers (all zeros, a constant, a copy of an input) that
# pass the judge's rule at small or realistic, an answer that is not finite at realistic, and reading confirmed by running.
# Each replacement was read and checked at both sizes. Practice is not redrawn: that would change the near-duplicate removal.
DEC20_NOTE = ("Dec 20 task audit (lazy-answer check under the 9e8fa28d pass rule, full-size finiteness, reading); "
              "work/task-audit/swap_proposal.md")
DEC20_SWAP = {
    "kbook_10380_sentinelmbsi": "kbook_11586_symmsoftplus", "kbook_10775_weightedbce": "kbook_14620_sine",
    "kbook_11384_modrelu": "kbook_12382_cosrelu", "kbook_15349_noise": "auth_quant_036", "kbook_15353_round": "auth_quant_037",
    "kbook_16297_attendnodemodule": "kbook_15939_attention", "kbook_16948_filtered_softmax": "kbook_10571_keypoint2dloss",
    "kbook_17997_kldivloss": "kbook_15188_crelu_in", "kbook_10176_reinforce": "kbook_13247_actor",
    "kbook_14098_flowentropy": "kbook_15010_l2distance", "kbook_16735_attention": "kbook_14303_grammseloss",
    "kbook_12513_ge2eloss": "kbook_15586_arcfaceloss", "kbook_15248_dicelossv1": "kbook_12096_selfattnpooler",
    "kbook_15466_centerloss": "kbook_14260_diaynactionmodel"}
DEC20_PRACTICE_DROP = ["kbook_15459_grammatrix", "kbook_16209_spatialsoftmax", "kbook_16686_entropicriskmeasure",
                       "kbook_18078_attention", "kbook_18328_angleerror"]
DEC20_SPARE_DROP = ["kbook_10077_relutwosided", "kbook_1474_vectorquantizer", "kbook_16793_quantization",
                    "kbook_16687_vectorquantizer", "kbook_17814_vectorquantizer", "kbook_16126_learnableclstoken"]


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
    draw_train, draw_batch = train, batch            # the Dec 16 draws; the Dec 20 audit is applied to what they picked
    train = [t for t in train if t not in DEC20_SWAP]
    batch = [t for t in batch if t not in DEC20_SWAP]
    matched = [t for t in matched if t not in DEC20_PRACTICE_DROP]
    drop.update({t: "swapped out or dropped: " + DEC20_NOTE for t in [*DEC20_SWAP, *DEC20_PRACTICE_DROP]})
    json.dump({"status": "DRAFT, pending review (issue #5); all 500 read and checked Dec 20 (swap_proposal.md)",
               "seed": 20261216, "drop": drop, "practice_matched": sorted(matched), "practice_hard": sorted(hard),
               "removed_near_practice_matched": sorted(nd_m), "removed_near_practice_hard": sorted(nd_h),
               "training_pool": sorted(train), "batch1_ready": sorted(batch)}, open(D / "split_v2_draft.json", "w"), indent=1)
    # 3. batch-1 pick: 400, same quota rule over the training pool; pilot tasks excluded
    base = [t for t in draw_train if not tiny(t)]
    cell, rng = celler(base), random.Random(20261217)
    elig = [t for t in draw_batch if not X[t]["pilot"]]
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
    assert set(DEC20_SWAP) <= set(pick) and not set(DEC20_SWAP.values()) & set(pick)
    gone = set(extra) | set(DEC20_SWAP.values()) | set(DEC20_SPARE_DROP)
    pick = [DEC20_SWAP.get(t, t) for t in pick]
    json.dump({"seed": 20261217, "picked": sorted(pick), "spares": {k: [t for t in v if t not in gone] for k, v in spare.items()},
               "swapped": {"note": DEC20_NOTE, "out_in": DEC20_SWAP, "spares_removed": DEC20_SPARE_DROP}},
              open(D / "batch1_pick.json", "w"), indent=1)
    print({"training_pool": len(train), "batch1_ready": len(batch), "practice_matched": len(matched), "practice_hard": len(hard),
           "near_matched": len(nd_m), "near_hard": len(nd_h), "dropped": len(drop), "picked": len(pick)})


if __name__ == "__main__":
    main()
