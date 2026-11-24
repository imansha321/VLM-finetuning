# AdaLoRA vs LoRA for a Vision-Language Model (SmolVLM-256M on DocVQA)

EN4554 - Assignment 1, Part 1. Does the main claim of **AdaLoRA** (Zhang et al., ICLR 2023,
[`adaLoRA.pdf`](adaLoRA.pdf)) transfer from text models to a vision-language model?


## Paper claim and tested hypothesis

**Paper claim.** LoRA spreads a fixed parameter budget evenly over all weight matrices, but matrices
differ in importance; AdaLoRA parameterises the update as an SVD (`P diag(E) Q`) and prunes singular
values by an importance score, re-allocating the same *final* budget to the matrices that matter,
and the abstract says it helps "especially in the low budget settings".
The paper's own numbers only partly back that last part: GLUE average (Table 1) gap is +0.71 at ~0.3M
params (88.15 -> 88.86) but +0.97 at ~1.2M (88.34 -> 89.31); SQuADv2 gap is +1.2 F1 at 0.08% (largest
at the smallest budget); XSum gap *grows* with budget (Sec. 4.4). So "the gap grows as the budget
shrinks" is a genuinely open question, which is what Hb tests on a VLM.

**H (tested here).** On DocVQA with SmolVLM-256M, at a *matched final trainable-parameter budget*
AdaLoRA >= LoRA, **and the gap (AdaLoRA - LoRA) grows as the budget shrinks.**

H is two testable statements: (a) gap > 0 at each budget, (b) gap(smallest budget) > gap(largest budget).

## Setup

| | |
|---|---|
| Model | `HuggingFaceTB/SmolVLM-256M-Instruct` (256M params, fp32 weights + bf16/fp16 autocast) |
| Adapted matrices | all `q,k,v,o,gate,up,down` projections of the **text backbone** (`--scope all` also adds the SigLIP tower) |
| LoRA | `peft.LoraConfig`, rank `r`, alpha 32, dropout 0.05 |
| AdaLoRA | `peft.AdaLoraConfig` (`init_r` = {4,6,12}, `target_r` = r, alpha 32, `tinit`/`tfinal`/`deltaT`/`total_step` set explicitly, `orth_reg_weight` 0.1); budget updated each step via `model.base_model.update_and_allocate()` |
| Budgets | `r in {2, 4, 8}` for LoRA = final *average* rank `r_bar` for AdaLoRA; AdaLoRA starts at `{4, 6, 12}` (paper App. C.1) |
| Seeds | 3 per cell -> 3 budgets x 3 seeds x 2 methods = 18 runs + 1 zero-shot |
| Data | DocVQA (`HuggingFaceM4/DocumentVQA`): **2,000 train** (official train), **300 dev** + **500 test** (disjoint slices of the official *validation* split - the official test answers are hidden) |
| Metric | **ANLS** (official DocVQA metric, all reference answers) and exact match; paired bootstrap over the same 500 test questions |
| Baselines | zero-shot SmolVLM-256M, LoRA at every budget |
| Training | 3 epochs, batch 4 (T = 1,500 steps), AdamW lr 3e-4, linear schedule; AdaLoRA: t_i = 10% T, t_f = 40% T, mask every 10 steps; final model is used (no best-val checkpointing, because AdaLoRA's budget changes during training) |

**Budget accounting is reported honestly:** `results/h_results.csv` lists *active* parameters at the end
of training (LoRA `r(d_in+d_out)`, AdaLoRA `rank_k(d_in+d_out+1)`) and AdaLoRA's *stored* parameters
(which are ~1.5-2x larger during training because it starts from a higher rank, exactly as in the paper).

Secondary analyses (not part of H): ANLS by DocVQA's own `question_types` labels
(`results/h_by_question_type.csv`) and a rank heat-map of where AdaLoRA put its rank
(`results/rank_heatmap_r*.png`).

## Known limitations

- 256M model, 2k training questions, image longest-edge 1024 px: absolute ANLS will be below published
  SmolVLM numbers (which use larger inputs); only the *relative* LoRA/AdaLoRA comparison is the target.
- One learning rate (3e-4) for both methods; the paper tunes it per method. If AdaLoRA loses, a small
  LR sweep (`--lr`) is the first thing to check before concluding the claim does not transfer.
- AdaLoRA's gain over LoRA mixes three ingredients (SVD parameterisation, orthogonality regulariser,
  allocation); H tests the full method, not allocation alone (paper Table 5 shows the SVD form alone helps).
- With 3 seeds, seed std is a rough estimate; the bootstrap CI only captures test-set sampling noise.
