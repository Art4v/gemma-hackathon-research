| expect | ok | false_reject | missed | other |
|---|---:|---:|---:|---:|
| detect | 24 | 0 | 0 | 0 |
| equivalent | 3 | 0 | 0 | 0 |
| loud_awkward | 4 | 0 | 0 | 0 |
| mutant | 14 | 0 | 0 | 0 |
| not_a_kernel | 8 | 0 | 0 | 0 |
| pass | 8 | 0 | 0 | 0 |
| tpu_only | 4 | 0 | 0 | 0 |

not as expected:

validate_refs: {"checks": 36, "checks_disagree": 0, "max_rel_diff_cpu_vs_chip_answer": 9.564695109727548e-06, "items_verdict_would_change": [], "all_verdicts_match": true, "prebuilt_use_by_size": {"awkward: skipped at build (over --max-output-gb)": 15, "awkward: used": 18, "realistic: skipped at build (over --max-output-gb)": 15, "realistic: used": 18, "small: no prebuilt file (size not built)": 138, "small_awkward: no prebuilt file (size not built)": 57}}
speed_checks: {"pallas_share": {"pass": 11}, "fresh_process_timing": {"pass": 11}}
