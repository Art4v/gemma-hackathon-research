# gen-2 split record (IDs only)

The practice/held-out split and the frozen rule files, from `gen2/ports` @ `4ab68757`. **Task IDs only; no task modules.** The task
content (KernelBook-derived modules, under the June 9 Researcher Reciprocity License, see NOTICE.md on main / PR #12) is
released with the dataset, with its notices.

- `practice.json`: 100 in-distribution and 15 out-of-distribution practice task IDs, plus the split metadata (quotas, shortfall
  reassigned, neighbours removed).
- `training_pool.json`: the 1,655 training-pool task IDs.
- `overlap_rule.json`: the frozen JAXBench/MKB overlap rule (sha256 in `FREEZE.txt`).
- `mkb_LIST.json`: the frozen MultiKernelBench external task list (248).
- `FREEZE.txt`, `SHA256SUMS`.
