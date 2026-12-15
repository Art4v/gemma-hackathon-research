"""Tests for judge v2. Pure parts (decisions, combine, the row contract, items, packs, collect, crash isolation) run without JAX;
the JAX tests (inputs and variants, fingerprints, one CPU cascade end to end) need jax 0.10.2 and are skipped without it.

  python3 -m unittest discover -s gen2/judge/tests -v
"""
import hashlib, importlib.util, json, pathlib, subprocess, sys, tempfile, unittest

JUDGE = pathlib.Path(__file__).resolve().parent.parent
REPO = JUDGE.parent.parent
sys.path.insert(0, str(JUDGE))
import judge_v2 as J  # noqa: E402
import inputs_v2 as iv  # noqa: E402
import collect_v2, crashloop_v2, make_pack_v2, ref_cost  # noqa: E402

HAVE_JAX = importlib.util.find_spec("jax") is not None
AUDIT = JUDGE / "audit"


class Copies(unittest.TestCase):
    def test_v1_oracle_unchanged(self):
        h = hashlib.sha256(b"".join((REPO / "oracle" / p).read_bytes() for p in ("tpu_oracle.py", "tpu_check.py", "outside_ops.py")))
        self.assertEqual(h.hexdigest()[:12], "c9a07d9298a1")

    def test_verbatim_copies(self):
        for mine, theirs in (("outside_ops.py", "oracle/outside_ops.py"), ("tpu_check.py", "oracle/tpu_check.py"),
                             ("sandbox_profile.py", "curation/sandbox/sandbox_profile.py")):
            self.assertEqual((JUDGE / mine).read_bytes(), (REPO / theirs).read_bytes(), mine)

    def test_screen_is_karthiks(self):
        p = subprocess.run(["git", "-C", str(REPO), "show", "3054954:gen2/cpu_judge/screen.py"], capture_output=True)
        if p.returncode:
            self.skipTest("karthik/gen2-cpu-judge @ 3054954 not fetched")
        self.assertEqual((JUDGE / "screen.py").read_bytes(), p.stdout)


class Labels(unittest.TestCase):
    def test_pending_status_and_origins(self):
        d = json.loads((JUDGE / "feedback_labels.json").read_text())
        # pending until a person approves it (D6); approved by Hruday on 2026-12-10 (commit 0a2bbcc9)
        self.assertTrue(d["status"].startswith(("PENDING HRUDAY APPROVAL (rule D6", "APPROVED by Hruday Nara (a person, rule D6)")))
        for sec in ("labels", "templates"):
            for k, v in d[sec].items():
                self.assertIn(v["origin"].split()[0], ("v1", "v2-draft"), k)

    def test_v1_label_text_kept(self):
        self.assertEqual(J.LABELS["vmem"], "VMEM out of memory")
        self.assertEqual(J.feedback_for("timeout", "", timeout_s=9), "timeout: no result within 9 s on the TPU")

    def test_paths_masked_in_feedback(self):
        fb = J.feedback_for("runtime", "boom in /private/tmp/jv2_abc/judge/cand.py line 3")
        self.assertNotIn("/private/tmp", fb)
        self.assertIn("<path>", fb)


def _ok_cpu_stages():
    return {"screen": {"verdict": "ok"}, "setup": {"verdict": "ok"}, "static": {"verdict": "ok"}, "lower": {"verdict": "ok"},
            "vmem": {"verdict": "under"}, "tpu_compile": {"verdict": "off"}, "interpret": {"verdict": "correct"},
            "consistency": {"verdict": "ok"}}


SIZES = {s: {"N": 8} for s in J.SIZES}


class CpuDecide(unittest.TestCase):
    def test_all_ok_accepts(self):
        d = J.cpu_decide(_ok_cpu_stages(), SIZES)
        self.assertEqual((d["decision"], d["verdict"]), ("accept", "cpu_ok"))

    def test_first_deciding_stage_wins(self):
        st = _ok_cpu_stages()
        st["lower"] = {"verdict": "fail", "size": "awkward", "cls": "compile", "error": "ValueError", "msg": "block shape (4, 100)"}
        st["interpret"] = {"verdict": "wrong", "size": "small", "feedback": "x"}
        d = J.cpu_decide(st, SIZES)
        self.assertEqual((d["decision"], d["verdict"], d["decided_at"], d["size"]), ("reject", "compile", "lower", "awkward"))
        self.assertTrue(d["feedback"].startswith("at awkward (N=8): compile error (TPU lowering, checked on a CPU host): ValueError"))

    def test_interpret_abstain_is_undecided(self):
        st = _ok_cpu_stages()
        st["interpret"] = {"verdict": "abstain", "reason": "small: interpreter: NotImplementedError"}
        self.assertEqual(J.cpu_decide(st, SIZES)["decision"], "undecided")

    def test_screen_refusal_never_runs(self):
        d = J.cpu_decide({"screen": J.screen_row("import os\ndef workload(x):\n    return x")}, SIZES)
        self.assertEqual((d["decision"], d["verdict"]), ("reject", "refused"))

    def test_skip_jit_is_not_a_kernel(self):
        d = J.cpu_decide({"screen": J.screen_row("_skip_jit = True\ndef workload(x):\n    return x")}, SIZES)
        self.assertEqual(d["verdict"], "not_a_kernel")

    def test_backend_dependent(self):
        st = _ok_cpu_stages()
        st["consistency"] = {"verdict": "differs", "size": "small", "pair": ["interpret", "static"], "fps": {}}
        self.assertEqual(J.cpu_decide(st, SIZES)["verdict"], "backend_dependent")

    def test_child_timeout_is_undecided_without_alarm(self):
        st = {"screen": {"verdict": "ok"}, "setup": {"verdict": "ok"}, "static": {"verdict": "ok"},
              "_end": {"end": "timeout", "rc": -9}}
        d = J.cpu_decide(st, SIZES)
        self.assertEqual((d["decision"], d["alarm"]), ("undecided", ""))

    def test_vmem_over_rejects(self):
        st = _ok_cpu_stages()
        st["vmem"] = {"verdict": "over", "size": "realistic", "total_bytes": 40 << 20, "limit_bytes": 32 << 20}
        d = J.cpu_decide(st, SIZES)
        self.assertEqual((d["verdict"], d["decided_at"]), ("vmem", "vmem"))

    def test_reference_compile_failure_is_task_side(self):
        """Stage 2 (b): a reference program that fails the deviceless compile is the task's problem: harness_oom, as the chip
        records a failed reference, with harness_oom's label (not the candidate's tpu_compile label), never counted incorrect."""
        st = _ok_cpu_stages()
        st["tpu_compile"] = {"verdict": "fail", "size": "awkward", "cls": J.classify_error("ref", "XlaRuntimeError", "x"),
                             "program": "reference/jaxbench", "error": "reference jaxbench: XlaRuntimeError", "msg": "boom"}
        d = J.cpu_decide(st, SIZES)
        self.assertEqual((d["decision"], d["verdict"], d["decided_at"], d["size"]), ("reject", "harness_oom", "tpu_compile", "awkward"))
        self.assertIn(J.LABELS["harness_oom"], d["feedback"])
        self.assertNotIn(J.LABELS["tpu_compile"], d["feedback"])
        self.assertIsNone(J.contract({"part": "cpu", **d})["correct"])
        self.assertIsNone(J.combine({"part": "cpu", "id": "a", "task": "t", **d}, None)["correct"])


def _check(size, ok=True):
    return {"size": size, "variant": "own", "seed": 1, "legal": True, "ok": ok, "err_kernel": 0.0, "err_xla_default": 0.0}


class Combine(unittest.TestCase):
    cpu = {"part": "cpu", "id": "a", "task": "t", "decision": "accept", "verdict": "cpu_ok", "correct_by_size": {"small": True, "small_awkward": True},
           "checks": [_check("small")], "jaxpr_fp": {"static/realistic": "f1", "static/awkward": "f2"},
           "jaxbench": {"by_size": {"small": {"correct": True}, "small_awkward": {"correct": True}}}}
    tpu = {"part": "tpu", "id": "a", "task": "t", "verdict": "correct", "correct_by_size": {"realistic": True, "awkward": True},
           "checks": [_check("realistic")], "jaxpr_fp": {"tpu/realistic": "f1", "tpu/awkward": "f2"}, "speedup_vs_xla": 1.2,
           "speed_vs_xla_v1": 0.8, "speed_inputs_ok": True,
           "jaxbench": {"by_size": {"realistic": {"correct": True}, "awkward": {"correct": False}}}}

    def test_correct_everywhere(self):
        r = J.contract(J.combine(self.cpu, self.tpu))
        self.assertEqual((r["verdict"], r["correct"], r["pass"], r["stage"], r["speedup"], r["speedup_median20"], r["pass_0p7"]),
                         ("correct", True, True, "final", 1.2, 0.8, True))
        self.assertFalse(r["jaxbench"]["correct"])
        self.assertEqual(len(r["checks"]), 2)

    def test_pass_uses_v1_timing(self):
        r = J.combine(self.cpu, {**self.tpu, "speedup_vs_xla": 2.0, "speed_vs_xla_v1": 0.6})
        self.assertEqual((r["correct"], r["pass"]), (True, False))

    def test_chip_trace_differs(self):
        r = J.combine(self.cpu, {**self.tpu, "jaxpr_fp": {"tpu/realistic": "OTHER", "tpu/awkward": "f2"}})
        self.assertEqual((r["verdict"], r["size"]), ("backend_dependent", "realistic"))

    def test_cpu_reject_passes_through(self):
        r = J.combine({**self.cpu, "decision": "reject", "verdict": "wrong"}, None)
        self.assertEqual((r["verdict"], r["correct"]), ("wrong", False))

    def test_pending(self):
        self.assertEqual(J.combine(self.cpu, None)["verdict"], "pending_tpu")

    def test_undecided_small_size_goes_to_tpu(self):
        self.assertEqual(J.tpu_sizes_for({"correct_by_size": {"small": True, "small_awkward": None}}),
                         ["small_awkward", "realistic", "awkward"])


class Contract(unittest.TestCase):
    def test_kimi_adapter_fields(self):
        r = J.contract({"part": "cpu", "id": "x", "task": "t", "decision": "accept", "verdict": "cpu_ok",
                        "correct_by_size": {"small": True, "small_awkward": True}})
        for k in ("attempt_id", "task_id", "stage", "verdict", "correct", "speedup", "speedup_median20", "pass_0p7", "utc"):
            self.assertIn(k, r)
        self.assertEqual((r["attempt_id"], r["task_id"], r["stage"], r["correct"]), ("x", "t", "cpu", True))

    def test_tpu_harness_rows_are_not_incorrect(self):
        self.assertIsNone(J.contract({"part": "tpu", "verdict": "harness_oom"})["correct"])
        self.assertFalse(J.contract({"part": "tpu", "verdict": "mosaic"})["correct"])


class Items(unittest.TestCase):
    def test_kimi_candidate_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "c.jsonl"
            sizes = json.loads((AUDIT / "tasks/rmsnorm.sizes.json").read_text())
            p.write_text(json.dumps({"attempt_id": "k1", "task_id": "rmsnorm", "task_dir": str(AUDIT / "tasks"), "module_file": "rmsnorm.py",
                                     "sizes": sizes, "code": "def workload(x, s):\n    return x", "code_sha256": "-"}) + "\n")
            it = J.load_items(p)[0]
            self.assertEqual((it["id"], it["task"]), ("k1", "rmsnorm"))
            self.assertIn("def workload", it["task_code"])


class Seeds(unittest.TestCase):
    def test_plans_are_recorded_and_deterministic(self):
        self.assertEqual(iv.plan("edge", 7), iv.plan("edge", 7))
        self.assertNotEqual(iv.plan("shifted", 7), iv.plan("shifted", 8))
        self.assertIsNone(iv.plan("own", 1, 1))
        self.assertEqual(iv.plan("edge", 3, 2)["zero_rows"], 0.0)

    def test_fresh_seeds(self):
        a, b = iv.fresh_seeds(J.SIZES), iv.fresh_seeds(J.SIZES)
        self.assertNotEqual(a, b)
        self.assertEqual(set(a), set(J.SIZES))


class Packs(unittest.TestCase):
    def _items(self, d):
        rows = [{"id": f"rmsnorm/{c}", "task": "rmsnorm", "task_path": str(AUDIT / "tasks/rmsnorm.py"),
                 "sizes_path": str(AUDIT / "tasks/rmsnorm.sizes.json"), "code_path": str(AUDIT / f"kernels/rmsnorm/{c}.py")}
                for c in ("correct_padded", "dropped_remainder", "m_sqrt")]
        p = pathlib.Path(d) / "items.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return J.load_items(p)

    def test_cpu_rows_select_and_manifest_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            items = self._items(d)
            cpu = [{"part": "cpu", "id": "rmsnorm/correct_padded", "decision": "accept", "correct_by_size": {"small": True, "small_awkward": True}},
                   {"part": "cpu", "id": "rmsnorm/dropped_remainder", "decision": "reject"},
                   {"part": "cpu", "id": "rmsnorm/m_sqrt", "decision": "undecided", "correct_by_size": {"small": None, "small_awkward": None}}]
            out = pathlib.Path(d) / "pack"
            m = make_pack_v2.build(items, out, round_id="r1", pack_id="r1-p000", owner="t", cpu_rows=cpu)
            self.assertEqual([i["id"] for i in m["items"]], ["rmsnorm/correct_padded", "rmsnorm/m_sqrt"])
            self.assertEqual(m["items"][1]["sizes_to_check"], ["small", "small_awkward", "realistic", "awkward"])
            for f, h in m["files"].items():
                self.assertEqual(hashlib.sha256((out / f).read_bytes()).hexdigest(), h)
            self.assertEqual(m["judge_sha"], J.judge_sha())
            self.assertEqual(m["results_branch"], "oracle-results/gen2-r1")

    def test_excluded_tasks_left_out_with_reason(self):
        with tempfile.TemporaryDirectory() as d:
            items = self._items(d) + [{"id": "cumsum/correct_padded", "task": "cumsum", "task_code": (AUDIT / "tasks/cumsum.py").read_text(),
                                       "sizes": json.loads((AUDIT / "tasks/cumsum.sizes.json").read_text()), "code": "x"}]
            why = "reference over 64.0 GB host RSS at awkward"
            m = make_pack_v2.build(items, pathlib.Path(d) / "pack", round_id="r1", pack_id="r1-p000", owner="t",
                                   excluded_tasks={"rmsnorm": why, "not_in_items": "y"})
            self.assertEqual([i["id"] for i in m["items"]], ["cumsum/correct_padded"])
            self.assertEqual(m["excluded_tasks"], {"rmsnorm": why})

    def test_collect_resolves_victims_and_alone_runs(self):
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "pack"
            m = make_pack_v2.build(self._items(d), out, round_id="r1", pack_id="r1-p000", owner="t")
            sha = m["judge_sha"]
            (out / "shards").mkdir()
            rows = [{"meta": True}, {"id": "rmsnorm/correct_padded", "verdict": "correct", "judge_sha": sha},
                    {"id": "rmsnorm/dropped_remainder", "verdict": "halt_victim", "judge_sha": sha},
                    {"id": "rmsnorm/dropped_remainder", "verdict": "wrong", "judge_sha": sha},
                    {"id": "rmsnorm/m_sqrt", "verdict": "runtime", "halt_suspect": True, "judge_sha": sha}]
            (out / "shards/0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (out / "shards/alone.jsonl").write_text(json.dumps({"id": "rmsnorm/m_sqrt", "verdict": "wrong", "judge_sha": sha}) + "\n")
            s, res = collect_v2.check(out)
            self.assertTrue(s["valid"], s)
            self.assertEqual(s["verdicts"], {"correct": 1, "wrong": 2})
            self.assertEqual(s["halt_victim_rows_dropped"], 1)


class OracleV3Checks(unittest.TestCase):
    def test_dedup_by_normalised_ast_within_a_task(self):
        a = "def workload(x):\n    y = x + 1\n    return y\n"
        b = "def workload(x):\n    \"\"\"doc\"\"\"\n    zz = x + 1\n    return zz\n"
        c = "def workload(x):\n    y = x + 2\n    return y\n"
        items = [{"id": "1", "task": "t", "code": a}, {"id": "2", "task": "t", "code": b}, {"id": "3", "task": "t", "code": c},
                 {"id": "4", "task": "u", "code": b}]
        self.assertEqual(J.dedup(items), {"2": "1"})
        self.assertEqual(J.dedup(items[2:3], {f"t:{J.norm_hash(c)}": "old"}), {"3": "old"})
        d = J.cpu_decide({"screen": {"verdict": "duplicate", "of": "1"}}, SIZES)
        self.assertEqual((d["decision"], d["verdict"]), ("reject", "duplicate"))
        self.assertIsNone(J.contract({"part": "cpu", "decision": "reject", "verdict": "duplicate"})["correct"])

    def test_speed_gate(self):
        row = {"verdict": "correct", "t_kernel_s": 1.0, "speedup_vs_xla": 2.0, "speed_vs_xla_v1": 1.5, "pass": True, "feedback": "correct: 2.00x XLA",
               "pallas_share": {"status": "pass", "share": 0.9}}
        ok = J.gate_speed(row, {"fresh_t_kernel_s": 1.2})
        self.assertEqual((ok["fresh_process_timing"]["status"], ok["speedup_vs_xla"]), ("pass", 2.0))
        bad = J.gate_speed(row, {"fresh_t_kernel_s": 3.0})
        self.assertEqual((bad["fresh_process_timing"]["status"], bad["speedup_vs_xla"], bad["pass"], bad["speed_gated_by"]),
                         ("fail", None, False, ["fresh_process_timing"]))
        self.assertEqual(bad["speed_ungated"]["speedup_vs_xla"], 2.0)
        self.assertEqual(J.gate_speed({**row, "pallas_share": {"status": "abstain"}}, None)["speedup_vs_xla"], 2.0)
        rep = J.gate_speed({**row, "pallas_share": {"status": "fail", "share": 0.2}}, None)  # report-only (Dec 10)
        self.assertEqual((rep["speedup_vs_xla"], rep.get("speed_gated_by"), rep["pallas_share"]["status"]), (2.0, None, "fail"))

    def test_error_floor_rule(self):
        """audit-1c false reject: cumsum/correct_padded at L = 8192, error 2.12e-6 of max|ref|, XLA default's error 0."""
        import math
        floor = math.sqrt(8192) * 2.0 ** -23
        self.assertFalse(J.xla_eq(2.12e-6, 0.0))
        self.assertTrue(J.xla_eq(2.12e-6, 0.0, floor))
        self.assertFalse(J.xla_eq(1e-3, 0.0, floor))  # a real error is still one

    def test_static_reject_feedback(self):
        v, fb = J.static_reject("alias_coverage", {"output": 0, "missing": 1, "blocks": 8, "block_shape": [8, 4], "array_shape": [64, 4]},
                                "small", {"R": 64})
        self.assertEqual(v, "wrong")
        self.assertIn("1 of 8 blocks", fb)
        self.assertEqual(J.static_reject("donation", "pjit donated_invars=[True]", "small", {})[0], "not_a_kernel")


class Grouping(unittest.TestCase):
    def test_task_groups_keep_tasks_together(self):
        items = [{"id": f"{t}{k}", "task": t} for t, n in (("a", 3), ("b", 5), ("c", 1)) for k in range(n)]
        g = crashloop_v2.task_groups(items, 4)
        self.assertEqual([[x["id"] for x in grp] for grp in g], [["a0", "a1", "a2"], ["b0", "b1", "b2", "b3"], ["b4", "c0"]])
        self.assertEqual(len(crashloop_v2.task_groups(items, 0)), 1)


class Sandbox(unittest.TestCase):
    def test_uv_venv_python_starts_in_the_sandbox(self):
        """Calibration finding (gen2/calib @ 66d6c29): a uv venv python is a chain of symlinks; v1's profile let sandbox-exec exit
        71 on it, so gen-1's lowering gate abstained on every kernel. The probe must start and find everything blocked."""
        import shutil, sandbox_v2
        if sys.platform != "darwin" or not shutil.which("uv"):
            self.skipTest("needs macOS and uv")
        with tempfile.TemporaryDirectory(dir="/private/tmp") as d:
            if subprocess.run(["uv", "venv", "-q", "--python", "3.12", f"{d}/v"], capture_output=True).returncode:
                self.skipTest("uv could not make a venv")
            r = sandbox_v2.selfcheck(py=f"{d}/v/bin/python")
        self.assertEqual(r["rc"], 0, r)
        self.assertTrue(r["ok"], r)


class NoExecFilter(unittest.TestCase):
    """noexec.py's BPF program, run by a small interpreter of the opcodes it uses (x86_64 cannot be run on this arm64 Mac:
    emulated containers have no seccomp)."""
    def _run(self, machine, arch, nr):
        import struct, noexec
        prog = noexec.program(machine)
        ins = [struct.unpack("HBBI", prog[i:i + 8]) for i in range(0, len(prog), 8)]
        data = {noexec.OFF_NR: nr & 0xFFFFFFFF, noexec.OFF_ARCH: arch}
        pc, acc = 0, 0
        while True:
            code, jt, jf, k = ins[pc]
            if code == noexec.LD_W_ABS:
                acc, pc = data[k], pc + 1
            elif code == noexec.JEQ_K:
                pc += 1 + (jt if acc == k else jf)
            elif code == noexec.JGE_K:
                pc += 1 + (jt if acc >= k else jf)
            elif code == noexec.RET_K:
                return k

    def test_exec_denied_everything_else_allowed(self):
        import noexec
        deny = noexec.SECCOMP_RET_ERRNO | noexec.EPERM
        for machine, (arch, _, execve, execveat) in noexec.ARCH.items():
            self.assertEqual(self._run(machine, arch, execve), deny, machine)
            self.assertEqual(self._run(machine, arch, execveat), deny, machine)
            for other in (0, 1, 2, 56, 57, 60, 220, 222, 435):
                if other not in (execve, execveat):
                    self.assertEqual(self._run(machine, arch, other), noexec.SECCOMP_RET_ALLOW, (machine, other))
            self.assertEqual(self._run(machine, 0x40000003, 1), noexec.SECCOMP_RET_KILL_PROCESS, machine)  # foreign arch
        self.assertEqual(self._run("x86_64", noexec.ARCH["x86_64"][0], 0x40000000 | 59), deny)  # x32 execve


class DuplicatesInherit(unittest.TestCase):
    """Dec 10 (Karthik's 323-item replay): a duplicate takes its original's final verdict and speed, with duplicate_of."""
    cpu_orig = {"part": "cpu", "id": "a1", "task": "t", "decision": "accept", "verdict": "cpu_ok",
                "correct_by_size": {"small": True, "small_awkward": True}, "checks": [], "jaxpr_fp": {}}
    cpu_dup = {"part": "cpu", "id": "a2", "task": "t", "decision": "reject", "verdict": "duplicate", "duplicate_of": "a1", "msg": "a1"}
    tpu = {"part": "tpu", "id": "a1", "task": "t", "verdict": "correct", "correct_by_size": {"realistic": True, "awkward": True},
           "checks": [], "jaxpr_fp": {}, "speedup_vs_xla": 1.37, "speed_vs_xla_v1": 1.2, "speed_inputs_ok": True}

    def test_combine_inherits(self):
        final = J.inherit_duplicates({"a1": J.combine(self.cpu_orig, self.tpu), "a2": J.combine(self.cpu_dup, None)})
        d = J.contract(final["a2"])
        self.assertEqual((d["id"], d["verdict"], d["correct"], d["speedup"], d["duplicate_of"], d["inherited"]),
                         ("a2", "correct", True, 1.37, "a1", True))
        self.assertTrue(d["pass_0p7"])
        self.assertEqual(J.contract(final["a1"])["speedup"], 1.37)

    def test_original_elsewhere_stays_pending(self):
        final = J.inherit_duplicates({"a2": J.combine(self.cpu_dup, None)})
        self.assertEqual((final["a2"]["verdict"], J.contract(final["a2"])["correct"]), ("duplicate", None))

    def test_two_identical_candidates_through_pack_and_collect(self):
        """Two identical candidates: the CPU half marks the second duplicate, only the first is packed and judged correct on
        the chip; collect_v2 gives the duplicate the original's verdict and speed in verdicts/ and final/."""
        with tempfile.TemporaryDirectory() as d:
            code = (AUDIT / "kernels/rmsnorm/correct_padded.py").read_text()
            rows = [{"id": i, "task": "rmsnorm", "task_path": str(AUDIT / "tasks/rmsnorm.py"), "sizes_path": str(AUDIT / "tasks/rmsnorm.sizes.json"),
                     "code": code} for i in ("k1", "k2")]
            ip = pathlib.Path(d) / "items.jsonl"
            ip.write_text("".join(json.dumps(r) + "\n" for r in rows))
            items = J.load_items(ip)
            self.assertEqual(J.dedup(items), {"k2": "k1"})
            cpu = [{**self.cpu_orig, "id": "k1", "task": "rmsnorm"},
                   {**self.cpu_dup, "id": "k2", "task": "rmsnorm", "duplicate_of": "k1", "msg": "k1"}]
            pack = pathlib.Path(d) / "pack"
            m = make_pack_v2.build(items, pack, round_id="r1", pack_id="r1-p000", owner="t", cpu_rows=cpu)
            self.assertEqual([i["id"] for i in m["items"]], ["k1"])
            (pack / "shards").mkdir()
            (pack / "shards/0of1.jsonl").write_text(json.dumps({**self.tpu, "id": "k1", "task": "rmsnorm", "judge_sha": m["judge_sha"]}) + "\n")
            with self.assertRaises(SystemExit) as ex:
                collect_v2.main([str(pack)])
            self.assertEqual(ex.exception.code, 0)
            for sub in ("verdicts", "final"):
                got = {r["id"]: r for r in (json.loads(l) for l in (pack / sub / "r1-p000.jsonl").read_text().splitlines())}
                self.assertEqual((got["k2"]["verdict"], got["k2"]["correct"], got["k2"]["speedup"], got["k2"]["duplicate_of"]),
                                 ("correct", True, 1.37, "k1"), sub)


class Memory(unittest.TestCase):
    def test_sizes_json_estimate_wins_and_rule_is_recorded(self):
        import tpu_v2
        sz = {"meta": {"probe": {"realistic": {"estimate_bytes": 25e9}}}}
        m = tpu_v2.memory_check(sz, "realistic", 10)
        self.assertEqual((m["rule"], m["too_large"]), ("spec_change_6", True))
        m = tpu_v2.memory_check({}, "realistic", 10e9)
        self.assertEqual((m["rule"], m["too_large"]), ("v1_3x_input", True))
        self.assertFalse(tpu_v2.memory_check(sz, "awkward", 1e9)["too_large"])


class Replay(unittest.TestCase):
    def test_adapter_and_labels(self):
        import replay_labelled as R
        its, skipped = R.to_judge_items([
            {"key": "k1", "task": "t", "ref": "def create_inputs(dtype=None):\n    return ()\ndef workload():\n    return 0\n",
             "code": "x", "chip": "mosaic", "chip_stage": "compile"},
            {"key": "k2", "task": "t", "ref": "f = jax.jit(workload, static_argnums=(1,))", "code": "x", "chip": "pass"}], "chip")
        self.assertEqual([i["id"] for i in its], ["k1"])
        self.assertEqual(skipped[0]["key"], "k2")
        self.assertIn("DTYPE = \"asis\"", its[0]["task_code"])
        self.assertEqual(R.chip_class("compile", "static"), "chip_compile")
        self.assertEqual(R.chip_class("mosaic", "compile"), "chip_failed_compile")
        t = R.table([{"id": "k1", "decision": "reject", "decided_at": "tpu_compile"}], {"k1": ("mosaic", "compile")})
        self.assertEqual((t["chip_failed_compile"], t["chip_failed_compile_caught"], t["caught_by_stage"]), (1, 1, {"tpu_compile": 1}))


class CrashLoop(unittest.TestCase):
    def test_suspects_from_progress(self):
        with tempfile.TemporaryDirectory() as d:
            out, prog = pathlib.Path(d) / "o.jsonl", pathlib.Path(d) / "o.jsonl.progress"
            prog.write_text("".join(json.dumps({"started": i, "pid": 5}) + "\n" for i in ("a", "b", "c")))
            out.write_text(json.dumps({"id": "a", "verdict": "correct", "pid": 5}) + "\n" +
                           json.dumps({"id": "b", "verdict": "runtime", "halt": True, "halt_suspect": True, "pid": 5}) + "\n")
            self.assertEqual(crashloop_v2.crash_suspect(out, prog, 5), "c")
            self.assertEqual(crashloop_v2.halt_followups(out, prog, 5), ["b", "a"])

    def test_victim_points_at_the_previous_item(self):
        with tempfile.TemporaryDirectory() as d:
            out, prog = pathlib.Path(d) / "o.jsonl", pathlib.Path(d) / "o.jsonl.progress"
            prog.write_text("".join(json.dumps({"started": i, "pid": 9}) + "\n" for i in ("a", "b")))
            out.write_text(json.dumps({"id": "b", "verdict": "halt_victim", "halt": True, "pid": 9}) + "\n")
            self.assertEqual(crashloop_v2.halt_followups(out, prog, 9), ["a"])

    SID = "kbook_13607_lovaszhingeloss/s1/r3/t0"

    def test_mosaic_check_failed_abort_is_mosaic(self):
        """Stage 2 (e): round 3's lovaszhingeloss/s1 aborted (-6) twice on a Mosaic layout assertion while compiling the
        candidate; the fixture is its real logs/alone.log (cut), plus the stage mark tpu_v2 now prints before compiling."""
        log = (JUDGE / "tests/fixtures/alone_mosaic_check_failed.log").read_text()
        ab = crashloop_v2.abort_verdict(log, self.SID, -6)
        self.assertEqual((ab["verdict"], ab["size"], ab["decided_by_kernel"]), ("mosaic", "realistic", True))
        self.assertEqual(ab["msg"], "layout.h:341] Check failed: arr.size() >= layout_rank(implicit_dim) (1 vs. 2)")
        self.assertTrue(ab["feedback"].startswith("at realistic (N=4096): " + J.LABELS["mosaic"] + ": layout.h:341] Check failed"))

    def test_other_crashes_stay_harness_crash(self):
        log = (JUDGE / "tests/fixtures/alone_mosaic_check_failed.log").read_text()
        self.assertIsNone(crashloop_v2.abort_verdict(log, self.SID, -11))  # not an abort (attblockv2's segfault)
        self.assertIsNone(crashloop_v2.abort_verdict(log, "other/id", -6))  # no stage mark for this id
        after_compile = log.replace('"stage": "compile"', '"stage": "run"')  # compiled; died later (the bf16 program, timing)
        self.assertIsNone(crashloop_v2.abort_verdict(after_compile, self.SID, -6))
        no_check = "\n".join(l for l in log.splitlines() if "Check failed" not in l)
        self.assertIsNone(crashloop_v2.abort_verdict(no_check, self.SID, -6))

    def test_run_alone_writes_the_mosaic_row(self):
        import argparse
        fixture = (JUDGE / "tests/fixtures/alone_mosaic_check_failed.log").read_text()
        with tempfile.TemporaryDirectory() as d:
            pack = pathlib.Path(d)
            (pack / "shards").mkdir(); (pack / "logs").mkdir()
            (pack / "pack.json").write_text(json.dumps({"items": [{"id": self.SID, "task": "kbook_13607_lovaszhingeloss"},
                                                                  {"id": "x/1", "task": "x"}]}))
            (pack / "logs/alone.log").write_text("an earlier run\n")

            def fake(cmd, env, log, watch, idle):
                with log.open("a") as f:
                    f.write(fixture if self.SID in cmd else "F1214 00:00:00.0 1 foo.cc:1] Check failed: not compiling\n")
                return -6
            a = argparse.Namespace(cpu_smoke=False, ref_cache=None, refs=None, validate_refs=False, timeout=900)
            orig, crashloop_v2.run_watched = crashloop_v2.run_watched, fake
            try:
                res = crashloop_v2.run_alone(a, pack, [self.SID, "x/1"], {self.SID, "x/1"})
            finally:
                crashloop_v2.run_watched = orig
            rows = {r["id"]: r for r in (json.loads(l) for l in (pack / "shards/alone.jsonl").read_text().splitlines())}
        self.assertEqual(res, {self.SID: "mosaic", "x/1": "harness_crash"})
        self.assertEqual((rows[self.SID]["verdict"], rows[self.SID]["correct"], rows[self.SID]["exit"]), ("mosaic", False, -6))
        self.assertEqual((rows["x/1"]["verdict"], rows["x/1"]["correct"]), ("harness_crash", None))


class RefCacheCap(unittest.TestCase):
    def test_lru_eviction_under_a_tiny_cap(self):
        """Stage 2 (c): before a write, least recently used reference entries go until the new entry fits; seeds stay."""
        import os
        import core_v2 as C
        with tempfile.TemporaryDirectory() as d:
            tk = pathlib.Path(d) / "tk"
            tk.mkdir()
            (tk / "seeds.json").write_text("{}")
            for i, name in enumerate(("ref-small-1-2-3", "ref-small-4-5-6", "ref-awkward-7-8-9")):
                (tk / f"{name}.npz").write_bytes(b"x" * 100)
                (tk / f"{name}.json").write_text("{}")
                os.utime(tk / f"{name}.npz", (1000 + i, 1000 + i))
            os.utime(tk / "ref-small-1-2-3.npz", (2000, 2000))  # the oldest write, but hit last (load_ref's utime)
            cache = C.RefCache(d, max_bytes=320)  # 2 + 3 * 102 bytes = 308 now
            self.assertEqual(cache._evict(100), ["ref-small-4-5-6"])  # 408 > 320: one entry goes, 306 <= 320
            self.assertEqual(sorted(f.name for f in tk.iterdir()), ["ref-awkward-7-8-9.json", "ref-awkward-7-8-9.npz",
                                                                    "ref-small-1-2-3.json", "ref-small-1-2-3.npz", "seeds.json"])
            self.assertEqual(cache._evict(0), [])
            self.assertEqual(C.RefCache(d, max_bytes=10)._evict(0), ["ref-awkward-7-8-9", "ref-small-1-2-3"])
            self.assertEqual([f.name for f in tk.iterdir()], ["seeds.json"])


class RefCost(unittest.TestCase):
    """Stage 2 (d): the pool filter's decision from measured lines."""
    S = ["realistic", "awkward"]
    ok = {"end": "exit", "rc": 0, "peak_rss_gb": 3.0}
    lines = [{"size": "realistic", "wall_s": 10.0, "peak_rss_gb": 2.0}, {"size": "awkward", "wall_s": 20.0, "peak_rss_gb": 3.0}]

    def test_keep(self):
        r = ref_cost.decide(self.S, self.lines, self.ok, 64, 900)
        self.assertEqual((r["keep"], r["why"], r["sizes"]["awkward"]["wall_s"]), (True, "", 20.0))

    def test_exclusions(self):
        mem = ref_cost.decide(self.S, self.lines[:1], {"end": "memory", "rc": -9, "peak_rss_gb": 64.5}, 64, 900)
        self.assertEqual((mem["keep"], mem["why"]), (False, "reference over 64 GB host RSS at awkward"))
        slow = ref_cost.decide(self.S, self.lines[:1], {"end": "timeout", "rc": -9, "peak_rss_gb": 5.0}, 64, 900)
        self.assertEqual(slow["why"], "reference over 900 s at awkward")
        long = ref_cost.decide(self.S, [self.lines[0], {**self.lines[1], "wall_s": 950.0}], self.ok, 64, 900)
        self.assertEqual(long["why"], "reference took 950.0 s at awkward > 900 s")
        err = ref_cost.decide(self.S, [self.lines[0], {"size": "awkward", "error": "RuntimeError: x"}], self.ok, 64, 900)
        self.assertEqual(err["why"], "reference failed at awkward: RuntimeError: x")
        died = ref_cost.decide(self.S, [], {"end": "exit", "rc": 1, "peak_rss_gb": 0.1}, 64, 900, "Traceback ... ImportError")
        self.assertTrue(died["why"].startswith("process ended (1) before realistic"))


@unittest.skipUnless(HAVE_JAX, "needs jax")
class JaxSide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import core_v2 as C
        C.init(cpu=True)
        cls.C = C

    def _task(self, name):
        return self.C.Task(name, (AUDIT / f"tasks/{name}.py").read_text(), json.loads((AUDIT / f"tasks/{name}.sizes.json").read_text()))

    def test_variants_change_floats_not_structure(self):
        import numpy as np
        import jax
        before = jax.random.normal, jax.random.key
        t = self._task("matmul_epilogue")
        own, r0 = t.build("small", "own", 11, 0)
        own2, _ = t.build("small", "own", 11, 0)
        sh, r1 = t.build("small", "shifted", 11, 0)
        ed, r2 = t.build("small", "edge", 11, 0)
        self.assertTrue(all(bool((a == b).all()) for a, b in zip(own, own2)))
        self.assertGreater(float(np.abs(np.asarray(sh[0], np.float32)).max()), float(np.abs(np.asarray(own[0], np.float32)).max()))
        self.assertGreater(float((np.asarray(ed[0], np.float32) == 0).mean()), 0.05)
        self.assertEqual([d["fn"] for d in r1["draws"]], ["normal"] * 3)
        self.assertEqual(r2["mode"], "draws")
        self.assertEqual((jax.random.normal, jax.random.key), before)  # interception undone

    def test_fingerprint_same_in_interpret_mode(self):
        t = self._task("rmsnorm")
        cand = self.C.tc.load((AUDIT / "kernels/rmsnorm/correct_padded.py").read_text(), "cand_fp", tempfile.mkdtemp())
        a = self.C.fingerprint(self.C.trace(cand, t.abstract("small")))
        with self.C.interpret_mode():
            b = self.C.fingerprint(self.C.trace(cand, t.abstract("small")))
        self.assertEqual(a, b)
        self.assertNotEqual(a, self.C.fingerprint(self.C.trace(cand, t.abstract("small_awkward"))))

    def test_alias_coverage_and_donation(self):
        t = self._task("row_softmax")
        d = tempfile.mkdtemp()
        skip = self.C.tc.load((AUDIT / "kernels/row_softmax/alias_skip_last_tile.py").read_text(), "cand_skip", d)
        good = self.C.tc.load((AUDIT / "kernels/row_softmax/correct_cdiv_alias.py").read_text(), "cand_good", d)
        for size in ("small", "small_awkward"):
            self.assertEqual(self.C.static_verdict(self.C.static_check(skip, t.abstract(size)))[0], "alias_coverage")
            self.assertEqual(self.C.static_verdict(self.C.static_check(good, t.abstract(size)))[0], "ok")
        donor = self.C.tc.load((AUDIT / "kernels/row_softmax/correct_padded.py").read_text().replace(
            "def workload(x):", "def workload(x):\n    return jax.jit(_inner, donate_argnums=0)(x)\n\n\ndef _inner(x):"), "cand_donor", d)
        self.assertEqual(self.C.static_verdict(self.C.static_check(donor, t.abstract("small")))[0], "donation")

    def test_lowering_stage_rejects_a_known_compile_failure(self):
        """The lowering gate must decide (not abstain) on a kernel whose blocks break the TPU (8, 128) rule. JV2_TEST_PY picks
        the interpreter (e.g. a uv venv's python, the case that made gen-1's gate abstain on everything)."""
        import os
        py = os.environ.get("JV2_TEST_PY", sys.executable)
        p = subprocess.run([sys.executable, str(JUDGE / "judge_v2.py"), "one", "--py", py, "--task", str(AUDIT / "tasks/row_softmax.py"),
                            "--sizes", str(AUDIT / "tasks/row_softmax.sizes.json"), "--kernel", str(JUDGE / "tests/fixtures/lower_fail_softmax.py")],
                           capture_output=True, text=True, timeout=600)
        r = json.loads(p.stdout)
        self.assertNotEqual(r["decision"], "undecided", r.get("msg"))
        self.assertEqual((r["decision"], r["decided_at"], r["verdict"]), ("reject", "lower", "compile"))

    def test_ref_cache_round_trip_and_seeds(self):
        t = self._task("rmsnorm")
        with tempfile.TemporaryDirectory() as d:
            cache = self.C.RefCache(d)
            tk = cache.task_key(t.code, t.raw_sizes)
            seeds = cache.seeds(tk, J.SIZES)
            self.assertEqual(seeds, self.C.RefCache(d).seeds(tk, J.SIZES))  # a second process gets the same seeds
            ref = self.C.reference(t, "small", seeds["small"])
            self.assertIsNone(cache.load_ref(tk, "small", seeds["small"])[0])
            cache.save_ref(tk, "small", seeds["small"], ref)
            got, info = cache.load_ref(tk, "small", seeds["small"])
            self.assertTrue(info["hit"])
            for v in iv.VARIANTS:
                self.assertEqual(got["variants"][v]["err_xla_default"], ref["variants"][v]["err_xla_default"])
                self.assertEqual(self.C.tc.rel_err(ref["variants"][v]["want"], got["variants"][v]["want"]), 0.0)

    def test_ref_cache_cap_evicts_and_misses(self):
        """Stage 2 (c): with room for one entry, writing a second evicts the first; the first then misses, the second hits;
        an entry larger than the cap is not written."""
        t = self._task("rmsnorm")
        with tempfile.TemporaryDirectory() as d:
            cache = self.C.RefCache(d)
            tk = cache.task_key(t.code, t.raw_sizes)
            seeds = cache.seeds(tk, J.SIZES)
            refs = {s: self.C.reference(t, s, seeds[s]) for s in ("small", "small_awkward")}
            first = cache.save_ref(tk, "small", seeds["small"], refs["small"])
            one = sum(f.stat().st_size for f in pathlib.Path(d).rglob("*") if f.is_file())
            cache.max_bytes = one * 1.5
            second = cache.save_ref(tk, "small_awkward", seeds["small_awkward"], refs["small_awkward"])
            self.assertEqual((first.get("evicted"), second.get("evicted")), (None, [first["entry"]]))
            self.assertIsNone(cache.load_ref(tk, "small", seeds["small"])[0])
            self.assertTrue(cache.load_ref(tk, "small_awkward", seeds["small_awkward"])[1]["hit"])
            cache.max_bytes = 10
            self.assertIsNone(cache.save_ref(tk, "small", seeds["small"], refs["small"])["entry"])

    def test_bf16_program_failure_only_affects_jaxbench_column(self):
        """Stage 2 (a), cumulativelinkloss in round 1: a float32 kernel whose bf16 program fails keeps its own-dtype checks at
        that size; only the jaxbench column records the failure."""
        code = (AUDIT / "kernels/cumsum/correct_padded.py").read_text() + (
            "\n\n_f32_only = workload\n\n\ndef workload(x):\n"
            "    if x.dtype == jnp.bfloat16:\n        raise ValueError('planted: no bfloat16 program')\n    return _f32_only(x)\n")
        t = self._task("cumsum")
        cand = self.C.tc.load(code, "cand_bf16fail", tempfile.mkdtemp())
        ref = self.C.reference(t, "small", iv.fresh_seeds(["small"])["small"])
        stage = {"name": ""}
        with self.C.interpret_mode():
            cs, jb = self.C.check_size(t, cand, self.C.compile_candidate(cand, t, "small"), "small", ref, stage)
        self.assertEqual(len([c for c in cs if c["legal"]]), sum(r["legal"] for r in ref["variants"].values()))
        self.assertTrue(all(c["ok"] for c in cs if c["legal"]), cs)
        self.assertFalse(jb["correct"])
        self.assertTrue(jb["reason"].startswith("bf16 program failed: ValueError: planted"), jb["reason"])

    def test_reference_programs_compile_records_a_failing_bf16_reference(self):
        """Stage 2 (b) without a TPU: tpu_compile_refs with the deviceless v6e device replaced by the CPU. A float32 task whose
        reference fails on bfloat16 inputs records jaxbench as failed (decisive) and still compiles xla and key."""
        import jax
        code = (AUDIT / "tasks/cumsum.py").read_text() + (
            "\n\n_ref = workload\n\n\ndef workload(x):\n"
            "    if x.dtype == jnp.bfloat16:\n        raise ValueError('planted: no bfloat16 reference')\n    return _ref(x)\n")
        t = self.C.Task("cumsum_bad", code, json.loads((AUDIT / "tasks/cumsum.sizes.json").read_text()))
        orig = self.C._v6e_args
        self.C._v6e_args = lambda abstract, topology: (jax.devices("cpu")[0], list(abstract))
        try:
            got = self.C.tpu_compile_refs(t, "small")
            good = self.C.tpu_compile_refs(self._task("cumsum"), "small")
            bf16 = self.C.tpu_compile_refs(self._task("rmsnorm"), "small")
        finally:
            self.C._v6e_args = orig
        self.assertEqual(sorted(got), ["jaxbench", "key", "xla"])
        self.assertEqual(got["jaxbench"]["failed"], "ValueError")
        self.assertIn("jaxbench", self.C.REF_DECISIVE)
        self.assertTrue(all("failed" not in got[k] for k in ("xla", "key")), got)
        self.assertTrue(all("failed" not in v for v in good.values()), good)
        self.assertEqual(sorted(bf16), ["key", "xla"])  # a bfloat16 task's jaxbench reference is its xla program

    def test_ref_cost_measures_and_excludes(self):
        """Stage 2 (d), end to end at the CPU sizes: a cheap reference is kept with its measurements; under a cap smaller than
        a JAX process the task is excluded for memory."""
        with tempfile.TemporaryDirectory() as d:
            ip = pathlib.Path(d) / "items.jsonl"
            ip.write_text(json.dumps({"id": "c", "task": "cumsum", "task_path": str(AUDIT / "tasks/cumsum.py"),
                                      "sizes_path": str(AUDIT / "tasks/cumsum.sizes.json"), "code": ""}) + "\n")
            for cap, keep in ((8.0, True), (0.05, False)):
                out = pathlib.Path(d) / f"cost{cap}.json"
                ref_cost.main([str(ip), str(out), "--sizes", "small", "small_awkward", "--max-rss-gb", str(cap), "--timeout", "300"])
                r = json.loads(out.read_text())
                self.assertEqual(r["tasks"]["cumsum"]["keep"], keep, r)
                if keep:
                    self.assertEqual(sorted(r["tasks"]["cumsum"]["sizes"]), ["small", "small_awkward"])
                    self.assertEqual(r["excluded"], {})
                else:
                    self.assertIn("host RSS", r["excluded"]["cumsum"])

    def test_prebuilt_precise_used_only_when_hashes_and_inputs_match(self):
        import build_refs
        t = self._task("cumsum")
        seeds = iv.fresh_seeds(J.SIZES)["small"]
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            files = build_refs.save_precise(root, "tk", "small", seeds, self.C.build_precise(t, "small", seeds), self.C)
            man = {"files": files}
            pre = build_refs.load_precise(root, man, "tk", "small", seeds)
            ref = self.C.reference(t, "small", seeds, precise=pre)
            self.assertEqual({v: x["ref_source"] for v, x in ref["variants"].items()}, {v: "cpu_prebuilt" for v in iv.VARIANTS})
            bad = dict(files)
            bad[next(k for k in files if k.endswith("own-%d.npz" % seeds["own"]))] = "0" * 64
            pre = build_refs.load_precise(root, {"files": bad}, "tk", "small", seeds)
            ref = self.C.reference(t, "small", seeds, precise=pre)
            self.assertEqual(ref["variants"]["own"]["ref_source"], "chip")
            self.assertIn("sha256 differs", ref["variants"]["own"]["ref_source_why"])
            self.assertEqual(ref["variants"]["edge"]["ref_source"], "cpu_prebuilt")

    def _check(self, task_name, kernel_code, size, dims=None):
        sizes = json.loads((AUDIT / f"tasks/{task_name}.sizes.json").read_text())
        if dims:
            sizes[size] = dims
        t = self.C.Task(task_name, (AUDIT / f"tasks/{task_name}.py").read_text(), sizes)
        cand = self.C.tc.load(kernel_code, "cand_" + J.sha256(kernel_code)[:8], tempfile.mkdtemp())
        ref = self.C.reference(t, size, iv.fresh_seeds([size])[size])
        with self.C.interpret_mode():
            cs, _ = self.C.check_size(t, cand, self.C.compile_candidate(cand, t, size), size, ref, {"name": ""})
        return ref, cs

    def test_reordered_cumsum_passes_with_zero_xla_error(self):
        """A correct cumsum that sums in another order (per-128 block, then the block totals) at L = 8192: XLA default's error is
        0 on CPU, so only the reduction floor (sqrt(L) eps32, derived from the jaxpr) keeps it correct."""
        code = ("import jax, jax.numpy as jnp\n"
                "def workload(x):\n"
                "    R, L = x.shape\n"
                "    b = x.reshape(R, L // 128, 128)\n"
                "    inner = jnp.cumsum(b, axis=-1)\n"
                "    carry = jnp.cumsum(inner[..., -1], axis=-1) - inner[..., -1]\n"
                "    return (inner + carry[..., None]).reshape(R, L)\n")
        ref, cs = self._check("cumsum", code, "realistic", {"R": 16, "L": 8192})
        self.assertEqual((ref["error_floor"]["L"], ref["error_floor"]["how"].split()[0]), (8192, "cumsum"))
        self.assertTrue(all(c["ok"] for c in cs), [(c["variant"], c["err_kernel"], c["err_xla_default"], c["error_floor"]) for c in cs])

    def test_floor_keeps_planted_bugs_caught(self):
        for case, size in (("dropped_remainder", "small_awkward"), ("range_shortcut", "small")):
            _, cs = self._check("cumsum", (AUDIT / f"kernels/cumsum/{case}.py").read_text(), size)
            self.assertFalse(all(c["ok"] for c in cs), case)

    def test_outlier_rows_catch_bf16_accumulation_without_false_rejects(self):
        """The edge variant's outlier rows (Dec 10): rmsnorm with a bfloat16-accumulated sum of squares is wrong on them at
        D = 4096 (audit-1c judged a bf16-accumulating reduction correct at realistic); the correct kernel passes."""
        dims = {"R": 32, "D": 4096}
        _, bad = self._check("rmsnorm", (AUDIT / "kernels/rmsnorm/wrong_acc_dtype.py").read_text(), "small", dims)
        _, good = self._check("rmsnorm", (AUDIT / "kernels/rmsnorm/correct_padded.py").read_text(), "small", dims)
        self.assertFalse(next(c for c in bad if c["variant"] == "edge")["ok"])
        self.assertTrue(all(c["ok"] for c in good))

    def test_crashloop_smoke_populates_validation(self):
        """The audit-1c bug: --refs/--validate-refs reached the shard but nothing was validated. Through the same path as a pack
        (make_pack_v2 -> run.sh --cpu-smoke -> crashloop_v2 -> build_refs -> tpu_v2 -> core), on two items."""
        import os
        with tempfile.TemporaryDirectory(dir="/private/tmp" if sys.platform == "darwin" else None) as d:
            rows = [{"id": f"{t}/{c}", "task": t, "task_path": str(AUDIT / f"tasks/{t}.py"), "sizes_path": str(AUDIT / f"tasks/{t}.sizes.json"),
                     "code_path": str(AUDIT / f"kernels/{t}/{c}.py")} for t, c in (("cumsum", "correct_padded"), ("rmsnorm", "correct_padded"))]
            ip = pathlib.Path(d) / "items.jsonl"
            ip.write_text("".join(json.dumps(r) + "\n" for r in rows))
            pack = pathlib.Path(d) / "pack"
            make_pack_v2.build(J.load_items(ip), pack, round_id="t1", pack_id="t1-p000", owner="test", validate_refs=True,
                               build_refs_on_host=True, group_size=1)
            env = {**os.environ, "JV2_REF_CACHE": str(pathlib.Path(d) / "rc"), "PYTHON": sys.executable}
            p = subprocess.run(["bash", str(pack / "run.sh"), "--cpu-smoke"], env=env, capture_output=True, text=True, timeout=1500)
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
            s = json.loads((pack / "summary.json").read_text())
            self.assertTrue(s["valid"])
            self.assertIsNotNone(s["validate_refs"])
            self.assertGreater(s["validate_refs"]["checks"], 0)
            self.assertTrue(s["validate_refs"]["all_verdicts_match"])
            vrows = [json.loads(l) for l in (pack / "verdicts/t1-p000.jsonl").read_text().splitlines()]
            for r in vrows:
                self.assertTrue(any("ok_alt" in c for c in r["checks"]), r["id"])
                self.assertTrue(all("prebuilt" in src for per in r["ref_source"].values() for src in per.values()), r["ref_source"])
                self.assertTrue(all((v or {}).get("round_cache") is not None for v in r["ref_cache"].values()), r.get("ref_cache"))
                self.assertEqual(r["seed_source"], "refs_manifest")

    def test_cascade_end_to_end(self):
        """One planted bug and one correct kernel through the real sandboxed CPU half."""
        out = {}
        for case in ("correct_padded", "dropped_remainder"):
            p = subprocess.run([sys.executable, str(JUDGE / "judge_v2.py"), "one", "--task", str(AUDIT / "tasks/row_softmax.py"),
                                "--sizes", str(AUDIT / "tasks/row_softmax.sizes.json"), "--kernel", str(AUDIT / f"kernels/row_softmax/{case}.py")],
                               capture_output=True, text=True, timeout=600)
            out[case] = json.loads(p.stdout)
        self.assertEqual(out["correct_padded"]["verdict"], "cpu_ok")
        self.assertEqual((out["dropped_remainder"]["verdict"], out["dropped_remainder"]["size"]), ("wrong", "small_awkward"))
        self.assertEqual(len(out["correct_padded"]["checks"]), 6)
        self.assertTrue(out["correct_padded"]["do_not_train"])


if __name__ == "__main__":
    unittest.main()
