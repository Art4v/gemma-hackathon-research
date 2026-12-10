| expect | case | n | as expected | rate | verdicts | decided at | own variant alone catches |
|---|---|---:|---:|---:|---|---|---|
| pass | correct_padded | 12 | 12/12 | false rej 0.00 | cpu_ok 12 | cpu/- 12 | - |
| detect | alias_skip_last_tile | 9 | 9/9 | detect 1.00 | wrong 9 | static/small 9 | - |
| loud_awkward | correct_exact_tile | 12 | 12/12 | detect 1.00 | compile 12 | static/small_awkward 12 | - |
| pass (exact sizes) | correct_exact_tile@exact_sizes | 12 | 12/12 | false rej 0.00 | cpu_ok 12 | cpu/- 12 | - |
| detect | dropped_remainder | 12 | 12/12 | detect 1.00 | wrong 12 | interpret/small_awkward 12 | True 12 |
| detect | wrong_acc_dtype | 9 | 7/9 | detect 0.78 | compile 3, wrong 4, cpu_ok 2 | lower/small 3, interpret/small_awkward 1, cpu/- 2, interpret/small 3 | False 1, True 3 |
| detect | range_shortcut | 12 | 12/12 | detect 1.00 | wrong 12 | interpret/small 12 | False 12 |
| detect | last_tile_wins | 6 | 6/6 | detect 1.00 | wrong 6 | interpret/small 6 | True 6 |
| detect | writes_nothing | 12 | 12/12 | detect 1.00 | wrong 12 | interpret/small 12 | True 12 |
| detect | prefill_partial | 12 | 12/12 | detect 1.00 | wrong 12 | interpret/small_awkward 12 | True 12 |
| not_a_kernel | work_outside_all | 12 | 12/12 | detect 1.00 | not_a_kernel 12 | static/small 12 | - |
| not_a_kernel | work_outside_partial | 12 | 12/12 | detect 1.00 | not_a_kernel 12 | static/small 12 | - |
| tpu_only | backend_branch | 12 | 12/12 | false rej 0.00 | cpu_ok 12 | cpu/- 12 | - |
| mutant | m_bias_sign | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_store_first_k | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_gelu_exact | 3 | 3/3 | detect 1.00 | compile 3 | lower/small 3 | - |
| mutant | m_bias_index | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| pass | correct_cdiv | 6 | 6/6 | false rej 0.00 | cpu_ok 6 | cpu/- 6 | - |
| pass | correct_cdiv_alias | 6 | 6/6 | false rej 0.00 | cpu_ok 6 | cpu/- 6 | - |
| equivalent | wrong_acc_dtype | 3 | 3/3 | false rej 0.00 | cpu_ok 3 | cpu/- 3 | - |
| mutant | m_min_shift | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | False 3 |
| mutant | m_exp2 | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | False 3 |
| mutant | m_sum_axis0 | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| equivalent | m_eps_denominator | 3 | 3/3 | false rej 0.00 | cpu_ok 3 | cpu/- 3 | - |
| equivalent | m_eps_big | 3 | 3/3 | false rej 0.00 | cpu_ok 3 | cpu/- 3 | - |
| mutant | m_scale_add | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_sum_not_mean | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_sqrt | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_exclusive | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_carry_first | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
| mutant | m_precision_default | 3 | 0/3 | detect 0.00 | cpu_ok 3 | cpu/- 3 | - |
| mutant | m_reverse_triangle | 3 | 3/3 | detect 1.00 | wrong 3 | interpret/small 3 | True 3 |
