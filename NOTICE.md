# NOTICE: KernelBook-derived material

This release contains material derived from **KernelBook** by GPU Mode
(Sahan Paliskara and Mark Saroufim, 2025), https://huggingface.co/datasets/GPUMODE/KernelBook.

KernelBook is licensed under the **June 9 Researcher Reciprocity License, version 1.0**:
https://huggingface.co/datasets/GPUMODE/KernelBook/blob/main/LICENSE

That license applies to the KernelBook-derived parts of this release, in addition to the release's own license
(CC BY 4.0). The rest of the release is unchanged.

## What is derived from KernelBook, and what we changed

- **Dataset (`dataset-final`):** 1,335 of the 2,299 rows in `train.jsonl` (and 1,340 of the 2,304 rows in
  `train_as_trained.jsonl`) have `source` = `kernelbook`. In each of these rows, the user turn contains a JAX program
  that **we created from a KernelBook PyTorch module**. **Changes we made:** we converted the PyTorch code to JAX (with
  an AI-assisted converter), renamed and restructured it into a `create_inputs()` / `workload()` form, and changed the
  input shapes. The assistant turns (Pallas TPU kernels) are our own additions and are not KernelBook material.
  KernelBook's Triton code is not included.
- **Model (`model-final`):** the LoRA adapter was trained on the rows above, so it is a model trained on KernelBook
  material. It is subject to the use restriction below.

## Researcher Reciprocity use restriction (KernelBook license, Attachment A)

The model in `model-final`, and any model derived from it, is subject to Attachment A of the June 9 Researcher
Reciprocity License. You may not make the model, or a model derived from it, available under terms, policies, technical
measures, access rules, account restrictions or other conditions that prohibit, penalize or materially burden Authorized
Researchers (as defined in that license) from:

1. generating outputs from the model;
2. evaluating, auditing, red-teaming or benchmarking it;
3. comparing it to other systems;
4. publishing research, criticism, measurements, benchmark results or analysis about it; or
5. using it to explore, test or develop their own research ideas.

This access must be available on materially equal terms to those offered to ordinary users, subject only to neutral
limits that apply equally to ordinary users. The full text of Attachment A is in the license linked above. Anyone who
redistributes the model or a model derived from it must pass on this notice.

## Citation

```
@software{kernelbook2025,
    title={KernelBook},
    author={Paliskara, Sahan and Saroufim, Mark},
    year={2025},
    month={5},
    url={https://huggingface.co/datasets/GPUMODE/KernelBook},
}
```
