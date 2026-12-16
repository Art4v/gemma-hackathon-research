"""Protocol v2 sections 7-9 (gen2/PROTOCOL.md): solve rate and the pre-declared secondary metrics, the confirmatory paired sign-flip
test with Holm, the family-clustered paired bootstrap (also the section 7 adoption rule) and Wilson intervals. Standard library
only, so it runs on any host.

Input: JSON lines, one per attempt (the eval loop's rows, mapped to these fields):
  {"arm": "ft_12b", "task": "kbook_1_x", "family": "reduction_norm", "seed": 0, "chain": 3, "turn": 1, "correct": true,
   "speedup": 1.31}
seed is the training seed (0 for a base arm); correct is the judge's final verdict, chip included (null counts as not correct);
speedup is the judge's speedup of a correct attempt, else null.

  python -I gen2/stats/stats.py summary ROWS.jsonl [--tasks IDS]
  python -I gen2/stats/stats.py compare ROWS.jsonl --a ft_12b --b base_12b [--tasks IDS]
  python -I gen2/stats/stats.py confirm --set jaxbench=ROWS.jsonl --set external=ROWS.jsonl --a ft_12b --b base_12b
IDS is a file of task ids (one per line), for the splits section 8 asks for (overlap tag, the OOD slice).
"""
import argparse
import json
import math
import random
from collections import defaultdict

CHAINS = 8
PASS_K = (1, 4, 8)
FAST = (1.0, 0.7)
EXACT_MAX = 20  # section 9: exact when there are at most 2^20 sign patterns
FLIPS = 100_000
RESAMPLES = 10_000
ALPHA = 0.05
Z95 = 1.959963984540054


def load(path: str, tasks: set | None = None) -> list:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if tasks is None or r["task"] in tasks]


def chains(rows: list, n: int = CHAINS) -> dict:
    """{arm: {task: {"family", "seeds": {seed: [n chain summaries]}}}}. A chain is solved if an attempt is correct; its kernel is
    that attempt (the loop stops at the first correct one; the best speedup if there are several). Raises unless every
    (arm, task, seed) has exactly chains 0..n-1, or if a task's family differs between rows."""
    acc = defaultdict(lambda: defaultdict(lambda: {"family": None, "seeds": defaultdict(dict)}))
    for r in rows:
        t = acc[r["arm"]][r["task"]]
        if t["family"] not in (None, r["family"]):
            raise ValueError(f"{r['task']}: family {r['family']!r} and {t['family']!r}")
        t["family"] = r["family"]
        c = t["seeds"][r.get("seed", 0)].setdefault(int(r["chain"]), {"solved": False, "turn0": False, "speedup": None})
        if r.get("correct") is True:
            c["solved"] = True
            c["turn0"] = c["turn0"] or int(r["turn"]) == 0
            s = r.get("speedup")
            if s is not None and (c["speedup"] is None or s > c["speedup"]):
                c["speedup"] = float(s)
    out = {}
    for arm, tasks in acc.items():
        out[arm] = {}
        for task, t in tasks.items():
            for seed, cs in t["seeds"].items():
                if sorted(cs) != list(range(n)):
                    raise ValueError(f"{arm} {task} seed {seed}: chains {sorted(cs)}, expected 0..{n - 1}")
            out[arm][task] = {"family": t["family"], "seeds": {s: [cs[i] for i in range(n)] for s, cs in t["seeds"].items()}}
    return out


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def task_metrics(t: dict) -> dict:
    """One task's metrics, each averaged over seeds (section 8); s is s_t. best_speedup: the best correct kernel over all seeds."""
    per = []
    for cs in t["seeds"].values():
        n, c = len(cs), sum(x["solved"] for x in cs)
        m = {"s": c / n, "turn0_pass@1": sum(x["turn0"] for x in cs) / n}
        m.update({f"pass@{k}": pass_at_k(n, c, k) for k in PASS_K if k <= n})
        m.update({f"fast_{f}": sum(x["solved"] and x["speedup"] is not None and x["speedup"] >= f for x in cs) / n for f in FAST})
        per.append(m)
    out = {k: sum(m[k] for m in per) / len(per) for k in per[0]}
    sp = [x["speedup"] for cs in t["seeds"].values() for x in cs if x["solved"] and x["speedup"] is not None]
    out["best_speedup"] = max(sp) if sp else None
    return out


def quantile(xs: list, q: float) -> float:
    """q-quantile of sorted xs, linear interpolation between order statistics."""
    h = (len(xs) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def cluster_bootstrap(values: dict, family: dict, resamples: int = RESAMPLES, seed: int = 0, level: float = 0.95) -> tuple:
    """Percentile interval for the mean over tasks of values {task: v}: resample families with replacement, keep every task of
    each drawn family (section 9). For a paired interval, pass d_t."""
    groups = defaultdict(list)
    for t, v in values.items():
        groups[family[t]].append(v)
    fams = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        draw = rng.choices(fams, k=len(fams))
        stats.append(sum(s for s, _ in draw) / sum(n for _, n in draw))
    stats.sort()
    a = (1 - level) / 2
    return quantile(stats, a), quantile(stats, 1 - a)


def sign_flip_p(d: list, flips: int = FLIPS, exact_max: int = EXACT_MAX, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test of mean(d) = 0. Zero differences carry no sign, so the patterns are those of
    the m nonzero d_t: exact over all 2^m when m <= exact_max, else `flips` random patterns with p = (1 + hits) / (1 + flips)."""
    x = [v for v in d if v != 0]
    if not x:
        return 1.0
    obs = abs(sum(x)) - 1e-9 * sum(abs(v) for v in x)  # ties up to float rounding count as hits
    if len(x) <= exact_max:
        sums = [0.0]
        for v in x:
            sums = [s + v for s in sums] + [s - v for s in sums]
        return sum(abs(s) >= obs for s in sums) / len(sums)
    rng = random.Random(seed)
    hits = sum(abs(sum(v if rng.random() < 0.5 else -v for v in x)) >= obs for _ in range(flips))
    return (1 + hits) / (1 + flips)


def holm(ps: list) -> list:
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def wilson(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for k successes in n."""
    if n == 0:
        return 0.0, 1.0
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def _geomean(xs: list) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def summary(tab: dict) -> dict:
    """Per arm: the mean over tasks of every section 8 metric, and the family-clustered 95% interval of the solve rate."""
    out = {}
    for arm, tasks in sorted(tab.items()):
        per = {t: task_metrics(x) for t, x in tasks.items()}
        keys = [k for k in next(iter(per.values())) if k != "best_speedup"]
        out[arm] = {"tasks": len(per), **{k: sum(m[k] for m in per.values()) / len(per) for k in keys},
                    "solve_rate_ci95": cluster_bootstrap({t: m["s"] for t, m in per.items()}, {t: x["family"] for t, x in tasks.items()}),
                    "solved_tasks": sum(m["s"] > 0 for m in per.values())}
    return out


def compare(tab: dict, a: str, b: str) -> dict:
    """Arm a against arm b on the same tasks: d_t = s_t(a) - s_t(b), its family-clustered 95% interval, the sign-flip p, the
    section 7 adoption rule (lower bound above 0) and the paired geometric-mean speedup on tasks both arms solve."""
    ta, tb = tab[a], tab[b]
    if set(ta) != set(tb):
        raise ValueError(f"{a} and {b} cover different tasks: {len(set(ta) ^ set(tb))} differ")
    ma, mb = {t: task_metrics(x) for t, x in ta.items()}, {t: task_metrics(x) for t, x in tb.items()}
    d = {t: ma[t]["s"] - mb[t]["s"] for t in ta}
    lo, hi = cluster_bootstrap(d, {t: x["family"] for t, x in ta.items()})
    both = [t for t in ta if ma[t]["best_speedup"] and mb[t]["best_speedup"]]
    speed = {"tasks": len(both)}
    if both:
        speed.update(geomean_a=_geomean([ma[t]["best_speedup"] for t in both]), geomean_b=_geomean([mb[t]["best_speedup"] for t in both]),
                     geomean_ratio=_geomean([ma[t]["best_speedup"] / mb[t]["best_speedup"] for t in both]))
    return {"a": a, "b": b, "tasks": len(d), "mean_d": sum(d.values()) / len(d), "d_ci95": (lo, hi),
            "p_sign_flip": sign_flip_p(list(d.values())), "adopt_section7": lo > 0, "speed_both_solved": speed}


def confirm(sets: dict, a: str, b: str, alpha: float = ALPHA) -> dict:
    """Section 9's confirmatory tests: compare() on each set, Holm-corrected across the sets."""
    res = {name: compare(tab, a, b) for name, tab in sets.items()}
    for name, adj in zip(res, holm([r["p_sign_flip"] for r in res.values()])):
        res[name].update(p_holm=adj, reject_h0=adj <= alpha)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "compare", "confirm"):
        s = sub.add_parser(name)
        if name == "confirm":
            s.add_argument("--set", action="append", required=True, metavar="NAME=ROWS.jsonl")
        else:
            s.add_argument("rows")
        if name != "summary":
            s.add_argument("--a", required=True)
            s.add_argument("--b", required=True)
        s.add_argument("--tasks", help="file of task ids, one per line: only these tasks")
        s.add_argument("--chains", type=int, default=CHAINS)
    a = p.parse_args(argv)
    keep = {line.strip() for line in open(a.tasks) if line.strip()} if a.tasks else None
    if a.cmd == "confirm":
        sets = dict(s.split("=", 1) for s in a.set)
        out = confirm({k: chains(load(v, keep), a.chains) for k, v in sets.items()}, a.a, a.b)
    else:
        tab = chains(load(a.rows, keep), a.chains)
        out = summary(tab) if a.cmd == "summary" else compare(tab, a.a, a.b)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
