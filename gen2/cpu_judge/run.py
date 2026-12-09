"""Run the CPU judge over the labelled sample: screen, then one sandboxed child per (item, mode). Appends one row per item, mode and
stage to results/fidelity_v0.jsonl; resumable (an (item, mode) already present is skipped).

  python3 -I run.py [--modes chip,bf16] [--workers 2] [--timeout 300] [--minutes 90] [--only KEY,...] [--kimi] [--out PATH]

Mode bf16 runs only for items whose chip run was not already bf16 (k-tasks ran float32 on the chip).
"""
import argparse, concurrent.futures as cf, json, pathlib, random, sys, threading, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import labelled, sandbox  # noqa: E402
from screen import screen  # noqa: E402

OUT = HERE / "results/fidelity_v0.jsonl"
# Mode "small": tasks whose inputs exceed the CPU cap, run with smaller leading dimensions through the reference's CONFIG. Model
# dimensions (head_dim, hidden size) are kept; every new value keeps the old one's divisibility by 128 or 8.
RESCALE = {"9p_SwiGLU_MLP": {"batch": 1, "seq_len": 1024, "mlp_dim": 7168}, "10p_Sparse_MoE": {"seq_len": 1024, "mlp_dim": 3584},
           "14p_Ragged_Dot": {"M": 2048, "N": 3584}, "5p_Flex_Attention": {"batch": 1, "seq_len": 2048},
           "13p_Cross_Entropy": {"batch_tokens": 2048, "vocab_size": 64128}, "6p_Paged_Attention": {"num_seqs": 16},
           "7p_Ragged_Paged_Attention": {"max_num_seqs": 16, "max_num_batched_tokens": 1024}, "11p_Megablox_GMM": {"num_experts": 32},
           "3p_MLA_Attention": {"batch_size": 32},
           # added Nov 13 after the resumed run: tasks whose full-size key or interpret run exceeds the 3 GiB compiled estimate or 4 GiB cap
           "12p_RMSNorm": {"batch": 1, "seq_len": 1024}, "15p_RetNet_Retention": {"batch": 1, "seq_len": 1024},
           "17p_Triangle_Multiplication": {"N": 256}, "18k_Conv2D_ReLU_BiasAdd": {"batch_size": 8},
           "1p_Flash_Attention": {"batch": 1, "seq_len": 1024}, "2p_GQA_Attention": {"batch": 1, "seq_len": 1024},
           "31k_Gemm_BatchNorm_GELU_ReLU": {"batch_size": 1024}, "4p_Sparse_Attention": {"batch": 1, "seq_len": 1024},
           "8p_GEMM": {"M": 1024, "N": 3584}, "16p_Mamba2_SSD": {"batch": 1, "seq_len": 1024},
           "22k_Conv2d_InstanceNorm_Divide": {"batch_size": 8}}


def rescale_blocker(item: dict) -> str:
    """'' when the kernel reads its sizes from its inputs as far as text shows: it names no CONFIG and no changed key's original
    value of 16 or more appears as an integer literal. Otherwise why the rescaled run would test a different kernel."""
    import ast, re
    ch = RESCALE[item["task"]]
    orig = {k: int(m.group(1)) for k in ch for m in [re.search(rf"'{k}':\s*(\d+)", item["ref"])] if m}
    tree = ast.parse(item["code"])
    if any(isinstance(n, ast.Name) and n.id == "CONFIG" for n in ast.walk(tree)):
        return "kernel reads its own CONFIG"
    lits = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool)}
    hit = sorted(k for k, v in orig.items() if v in lits and v >= 16)  # ponytail: values under 16 (batch 2) are everywhere in code
    return f"kernel text holds the original {', '.join(hit)}" if hit else ""
STAGES = ("setup", "static", "lower", "vmem", "interpret")


def base(item: dict, mode: str) -> dict:
    return {**{k: item[k] for k in ("key", "run", "id", "task", "chip", "chip_stage", "input_dtype", "level1", "source") if k in item},
            "mode": mode}


def rows_for(item: dict, mode: str, res: dict) -> list:
    """One row per stage. A stage the child never reached gets 'not_reached' (an earlier stage decided), or too_slow / memory_cap /
    crash for the stage that was running when the process ended."""
    b = base(item, mode)
    got = {r["stage"]: r for r in res["rows"]}
    out, stopped = [], False
    for st in STAGES:
        if st in got:
            out.append({**b, **got[st]})
            continue
        if not stopped and res["end"] != "exit":
            out.append({**b, "stage": st, "verdict": "too_slow" if res["end"] == "timeout" else "memory_cap",
                        "s": None, "wall_s": res["wall_s"], "peak_rss_gb": res["peak_rss_gb"]})
            stopped = True
        elif not stopped and res["rc"] != 0:
            out.append({**b, "stage": st, "verdict": "crash", "rc": res["rc"], "stderr_tail": res["stderr_tail"][-600:]})
            stopped = True
        else:
            out.append({**b, "stage": st, "verdict": "not_reached"})
    out[-1].update(wall_s=res["wall_s"], peak_rss_gb=res["peak_rss_gb"])
    return out


def jobs(items: list, modes: list) -> list:
    js = []
    for m in modes:
        for it in items:
            if m == "bf16" and (it.get("input_dtype") or "").find("float32") < 0:
                continue  # the chip already ran bf16 (or no float input): the chip mode is the bf16 run
            if m == "small" and it["task"] not in RESCALE:
                continue
            js.append((it, m))
    return js


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="chip,bf16"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300); ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--only", default=""); ap.add_argument("--kimi", action="store_true"); ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cap", type=float, default=1e9, help="skip interpret when full input bytes exceed this")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    items = labelled.sample(labelled.all_items())
    if a.kimi:  # added to the JAXBench sample, shuffled in with it
        import kimi
        items += kimi.sample()
    random.Random(labelled.SEED).shuffle(items)  # an early stop still covers every verdict class
    if a.only:
        keys = set(a.only.split(","))
        items = [x for x in items if x["key"] in keys]
    done = set()
    if out.exists():
        done = {(r["key"], r["mode"]) for r in map(json.loads, out.read_text().splitlines()) if r.get("stage") in ("screen", "setup")}
    lock, t_end = threading.Lock(), time.time() + 60 * a.minutes

    def write(rows: list) -> None:
        with lock, out.open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))

    def one(job) -> str:
        it, mode = job
        if time.time() > t_end:
            return "time box"
        why = screen(it["code"])
        if why:
            write([{**base(it, mode), "stage": "screen", "verdict": "skipped", "reason": why}])
            return "skipped: " + why
        payload = {"task": it["task"], "ref": it["ref"], "code": it["code"], "mode": "chip" if mode == "small" else mode,
                   "err_xla_chip": it.get("err_xla_chip"), "cpu_input_cap": a.cap}
        if mode == "small":
            why = rescale_blocker(it)
            if why:
                write([{**base(it, mode), "stage": "screen", "verdict": "rescale_blocked", "reason": why}])
                return "rescale blocked: " + why
            payload.update(config=RESCALE[it["task"]], err_xla_chip=None)  # the chip's XLA error was at full size
        res = sandbox.run(payload, a.timeout)
        rows = rows_for(it, mode, res)
        write([{**base(it, mode), "stage": "screen", "verdict": "ok"}] + rows)
        return " ".join(f"{r['stage']}={r['verdict']}" for r in rows) + f" ({res['wall_s']}s)"

    todo = [j for j in jobs(items, a.modes.split(",")) if (j[0]["key"], j[1]) not in done]
    print(f"{len(todo)} jobs, {a.workers} workers, time box {a.minutes} min", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for j, msg in zip(todo, ex.map(one, todo)):
            print(j[1], j[0]["key"], j[0]["chip"], "->", msg, flush=True)


if __name__ == "__main__":
    main()
