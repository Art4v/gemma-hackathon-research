"""Tests for gen2/stats/stats.py: python -I -m unittest discover -s gen2/stats (standard library only)."""
import itertools
import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stats as S  # noqa: E402


def rows(arm, task, family, solved_turns, seed=0, speedup=1.0):
    """One attempt row per turn: solved_turns[i] is the turn chain i is solved at, or None (three wrong attempts)."""
    out = []
    for chain, st in enumerate(solved_turns):
        for turn in range(3 if st is None else st + 1):
            ok = st is not None and turn == st
            out.append({"arm": arm, "task": task, "family": family, "seed": seed, "chain": chain, "turn": turn, "correct": ok,
                        "speedup": speedup if ok else None})
    return out


class TestMetrics(unittest.TestCase):
    def test_pass_at_k_matches_enumeration(self):
        n = 8
        for c in range(n + 1):
            for k in (1, 4, 8):
                draws = list(itertools.combinations([1] * c + [0] * (n - c), k))
                self.assertAlmostEqual(S.pass_at_k(n, c, k), sum(any(d) for d in draws) / len(draws), places=12)

    def test_chain_rules(self):
        r = rows("a", "t", "f", [0, 1, 2, None, None, None, None, None])
        r.append({**r[-1], "correct": None})  # a null verdict is not correct
        m = S.task_metrics(S.chains(r)["a"]["t"])
        self.assertEqual((m["s"], m["turn0_pass@1"]), (3 / 8, 1 / 8))
        self.assertAlmostEqual(m["pass@1"], m["s"])

    def test_missing_chain_and_family_mismatch_raise(self):
        with self.assertRaises(ValueError):
            S.chains(rows("a", "t", "f", [0] * 7))
        with self.assertRaises(ValueError):
            S.chains(rows("a", "t", "f", [0] * 8) + rows("a", "t", "g", [0]))

    def test_seeds_are_averaged(self):
        r = rows("a", "t", "f", [0] * 8, seed=0) + rows("a", "t", "f", [None] * 8, seed=1)
        self.assertEqual(S.task_metrics(S.chains(r)["a"]["t"])["s"], 0.5)

    def test_fast_thresholds(self):
        r = rows("a", "t", "f", [0] * 4 + [None] * 4, speedup=0.8)
        m = S.task_metrics(S.chains(r)["a"]["t"])
        self.assertEqual((m["fast_1.0"], m["fast_0.7"], m["best_speedup"]), (0.0, 0.5, 0.8))


class TestTests(unittest.TestCase):
    def test_sign_flip_exact(self):
        self.assertEqual(S.sign_flip_p([1, 1, 1]), 0.25)  # 2 of 8 patterns reach |sum| = 3
        self.assertEqual(S.sign_flip_p([0, 0, 1, 1, 1]), 0.25)  # zeros carry no sign
        self.assertEqual(S.sign_flip_p([0.5, -0.5]), 1.0)
        self.assertEqual(S.sign_flip_p([0, 0]), 1.0)

    def test_sign_flip_monte_carlo_agrees_with_exact(self):
        rng = random.Random(1)
        d = [rng.choice([-1, 1]) * rng.choice([0.125, 0.25, 0.5]) + 0.1 for _ in range(12)]
        self.assertLess(abs(S.sign_flip_p(d) - S.sign_flip_p(d, flips=20_000, exact_max=0)), 0.02)

    def test_holm(self):
        self.assertEqual([round(p, 10) for p in S.holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])

    def test_wilson_matches_the_g1_number(self):
        lo, hi = S.wilson(89, 89)
        self.assertEqual(round(lo, 3), 0.959)  # gen2/PROTOCOL.md section 11 item 4
        self.assertAlmostEqual(hi, 1.0)

    def test_cluster_bootstrap(self):
        one = {f"t{i}": v for i, v in enumerate([0.0, 0.5, 1.0])}
        lo, hi = S.cluster_bootstrap(one, {t: "f" for t in one}, resamples=200)
        self.assertAlmostEqual(lo, 0.5)  # one family: every resample is the whole set
        self.assertAlmostEqual(hi, 0.5)
        two = {"a1": 1.0, "a2": 1.0, "a3": 1.0, "b1": 0.0}
        lo, hi = S.cluster_bootstrap(two, {"a1": "a", "a2": "a", "a3": "a", "b1": "b"}, resamples=2000)
        self.assertEqual((lo, hi), (0.0, 1.0))  # two families: all-a and all-b draws are each about a quarter of resamples


class TestCompare(unittest.TestCase):
    def tab(self, b_turns):
        r = []
        for i in range(3):
            r += rows("ft", f"t{i}", f"f{i}", [0] * 8, speedup=2.0) + rows("base", f"t{i}", f"f{i}", b_turns, speedup=1.0)
        return S.chains(r)

    def test_compare(self):
        c = S.compare(self.tab([None] * 8), "ft", "base")
        self.assertEqual((c["mean_d"], c["d_ci95"], c["p_sign_flip"], c["adopt_section7"]), (1.0, (1.0, 1.0), 0.25, True))
        self.assertEqual(c["speed_both_solved"], {"tasks": 0})
        c = S.compare(self.tab([0] + [None] * 7), "ft", "base")
        self.assertAlmostEqual(c["speed_both_solved"]["geomean_ratio"], 2.0)

    def test_compare_needs_the_same_tasks(self):
        tab = self.tab([None] * 8)
        del tab["base"]["t0"]
        with self.assertRaises(ValueError):
            S.compare(tab, "ft", "base")

    def test_confirm_applies_holm(self):
        res = S.confirm({"x": self.tab([None] * 8), "y": self.tab([0] * 8)}, "ft", "base")
        self.assertEqual((res["x"]["p_holm"], res["y"]["p_holm"]), (0.5, 1.0))
        self.assertFalse(res["x"]["reject_h0"])


if __name__ == "__main__":
    unittest.main()
