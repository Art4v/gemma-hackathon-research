# DO_NOT_TRAIN: judge v2 audit fixtures

Everything in this folder is a **test fixture for judge v2** and must **never be used as training data**, never shown to a
teacher, and never packed as a training row. Every Python file starts with `# DO_NOT_TRAIN`; the row builder must refuse any
file containing that marker (SPEC_CHANGES 2026-12-09). The task modules here are toy tasks written for the audit, not gen-2 tasks.

- `tasks/`: four toy task modules in the gen-2 format (matmul + GELU epilogue, row softmax, RMSNorm, cumsum) with sizes.json.
- `kernels/<task>/correct_padded.py`: hand-written correct kernels. Every other kernel is generated from it by
  `build_fixtures.py` (the planted edit is the whole diff); `cases.json` says what the judge must answer for each.
- `run_audit.py`: the CPU audit (sandboxed, production settings, fresh seeds per repeat); results in `results_cpu/`
  (`rows.jsonl` verdict rows, `table.json`, `table.md`).
- `build_tpu_pack.py`: the same cases as a TPU pack for the calibration stream (not run here).

Planted cases marked "karthik" port ideas from Karthik's planted fixtures (gen2/fixtures/planted on karthik/gen2-cpu-judge @
3054954) onto these toy tasks; his fixtures target JAXBench references, which gen-2 does not run during development.
