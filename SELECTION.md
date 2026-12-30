SLUG: `loro`

# Selection: LORO (ICLR 2025) on a TPU v5e-1 with TorchTPU

- Paper: Mo, Huang, Pan, *Parameter and Memory Efficient Pretraining via Low-rank Riemannian Optimization*, ICLR 2025.
- Code: https://github.com/mzf666/LORO-main @ `4da57b6a58217906f1750f0c8e5e892df66e260d` (commit 1 of this repository).

## Headline claim

LORO pretrains low-rank LLaMA models (every attention and MLP weight is a product `B A` of rank r) from scratch. It reaches the perplexity of full-size pretraining or better, with about half the parameters and memory: abstract, Table 1, Table 2. All pretraining runs use C4, bf16, sequence length 256, global batch 512 and K = 500 (Appendix A.1, Table 7).

## Candidates

| Candidate (paper) | Model / data | Steps, tokens | Est. run time | Fits on v5e-1 (16 GB) | Script in repo |
|---|---|---|---|---|---|
| **Table 1 / Table 5: LORO, LLaMA-60M, r = 128** | LLaMA-60M on C4 | 10K, 1.1B | about 2-4 h on an L4 (6 x 26M FLOPs per token for 1.31B tokens is about 2.4e17 FLOPs; plus 11 evaluations of 10M tokens); TPU unknown | yes: 43M parameters; the largest tensor is the 256 x 256 x 32000 bf16 logits (4.2 GB) | `scripts/loro_c4/llama_60m.sh` |
| Table 1: LORO, LLaMA-130M, r = 256 | LLaMA-130M on C4 | 20K, 2.2B | about 4x the 60M run (2x the steps, about 2x the FLOPs per token): over 8 h | yes, probably | `scripts/loro_c4/llama_130m.sh` |
| Table 1/2: LORO, LLaMA-350M, r = 256 | LLaMA-350M on C4 | 60K, 6.4B | 6.4B / 40,640 tok/s = 44 h on an A100 (Table 2) | yes | `scripts/loro_c4/llama_350m.sh` |
| Table 1/2: LORO, LLaMA-1B, r = 512 | LLaMA-1B on C4 | 100K, 13.1B | 13.1B / 14,351 tok/s = 254 h on an A100 (Table 2) | marginal | `scripts/loro_c4/llama_1b.sh` |
| Table 6: LORO fine-tuning RoBERTa-base on GLUE | RoBERTa-base | per task | under 1 h for small tasks | yes | none for GLUE: only a README example for MRPC, and no hyperparameters per task in the repo (Table 8 only) |

## Choice: LORO pretraining of LLaMA-60M (rank 128) on C4

This run supports the headline claim directly. It is the LLaMA-60M column of Table 1, where LORO reaches 33.96 PPL against 34.06 for full-size, with 43M parameters instead of 58M, and the same row is in Table 5. The repository ships the exact script (`scripts/loro_c4/llama_60m.sh`), and its hyperparameters match Appendix A.1: K = 500, lr 0.01, Xavier initialization, and a 5-step warmup and Adam-state refresh at each exact step.

It is the only pretraining size likely to finish within about 4 hours. The 130M run takes about 4x as long, and Table 2 puts the 350M and 1B runs at 44 h and 254 h on an A100.

The model is small (43M parameters), so it fits on the 16 GB v5e chip, at a per-device batch of 128 with 4 accumulation steps (global batch 512 unchanged; see below).

The fine-tuning experiment (Table 6) is secondary to the claim, which is about pretraining, and the repository has no script for it.

### Exact command (from `scripts/loro_c4/llama_60m.sh`)

`CUDA_VISIBLE_DEVICES` is set per machine.

```
torchrun --standalone --nproc_per_node 1 run_c4.py \
    --single_gpu --model_config configs/llama_60m.json --dtype bfloat16 \
    --batch_size 256 --total_batch_size 512 --num_training_steps 10000 \
    --save_every 1000 --eval_every 1000 --lr 0.01 --scheduler "cosine_restart" \
    --warmup_steps 1000 --min_lr_ratio 0.1 --cosine_restart_freq 500 --lr_adjust_steps -1000 \
    --weight_decay 0 --optimizer loro_adamw --loro_refresh all --loro_refresh_freq 500 \
    --loro_scope all --loro_init xavier --loro_attn_rank 128 --loro_mlp_rank 128 \
    --loro_type loro --loro_freq 500 --loro_lr_scaler -1
```

| Hyperparameter | Value |
|---|---|
| Model | LLaMA-60M (`configs/llama_60m.json`: d = 512, d_ff = 1376, 8 layers, 8 heads, vocab 32000) |
| Low-rank scope, rank | all attention and MLP linears, r = 128 (attn and mlp) |
| dtype | bfloat16 (whole model, `model.to(bfloat16)`) |
| Batch | global 512 sequences of 256 tokens. The script has 256 per device x 2 accumulation steps; **run with 128 per device x 4 accumulation steps on both machines** (see below) |
| Steps | 10,000 update steps |
| Optimizer | LOROAdamW (exact LORO step every 500 steps, approximate steps otherwise), lr 0.01, wd 0, lr scaler r/d (`-1`) |
| Schedule | `cosine_restart`: 1000 warmup steps, restart every 500 steps with a 5-step warmup, min ratio 0.1, `lr_adjust_steps` -1000 |
| Adam-state refresh | all states every 500 steps |
| Evaluation | every 1000 steps and at the end: mean loss on the first ~10M non-padding tokens of the C4 `en` validation split, shuffled with seed 42 |
| Seed | 0 (default `--seed`), data shuffle seed 42 |
| Checkpoints | none: `--save_ckpt` is not given, so `--save_every` has no effect |
| Data loader | 8 workers (default) |

The reported metric is validation perplexity, `exp(eval loss)`. The script logs eval loss in `eval_stats_*.csv` and the training loss of every update step in `train_stats_*.csv`.

### Per-device batch: 128 x 4 accumulation steps instead of 256 x 2 (decision recorded here)

The first GPU smoke run ran out of memory with the original per-device batch of 256 on the 22 GB L4 ([E9] #10). The batch had been sized for a 40 GB A100 (Appendix A.1, Table 7).

As the task prescribes, the **global batch of 512 is kept** through gradient accumulation: `--batch_size 128` on the command line, so that `run_c4.py` derives 4 accumulation steps from `--total_batch_size 512`.

The TPU (16 GB) uses the same per-device batch. Both machines then read the same 512 documents in every update step, because the data loader's batch size decides which documents fall into each step.

One side effect is shared by both runs: the evaluation also uses batches of 128 (`evaluate_model(..., args.batch_size)`).

All other arguments are unchanged.

### Dataset: a local subset of C4 (decision recorded here)

`run_c4.py` calls `datasets.load_dataset("allenai/c4", "en", split="train", streaming=False)`. This downloads and converts the **whole** C4 `en` train split into Arrow: 1024 shards of 319 MB each, 327 GB compressed and roughly 800 GB as Arrow. Neither VM can hold it: the GPU VM has 150 GB of disk (58 GB free) and the TPU VM 97 GB (44 GB free).

The 10K-step run reads only 10,001 x 512 = 5.12M documents, because each document is truncated or padded to 256 tokens. That is 1.4% of the split.

**Decision.** Both machines use the same local dataset folder, `allenai/c4`, in the working directory, as a symlink to `~/loro/c4local/allenai/c4`. `load_dataset` resolves a local folder before the Hub, so **the code is not changed**. The folder holds:

- `README.md` with the Hub's own `configs:` YAML for `en`, with the train glob restricted to train shards 00000-00015 of 01024 (16 x ~356K = ~5.70M documents, so no document is repeated, as in the paper). The files are downloaded from the Hub at revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`.
- the **complete** validation split (8 shards), so the evaluation set is unchanged.

The data is shuffled with seed 42 by the original code, as before.

**Consequence.** The training documents are a uniform sample of 16/1024 of C4 `en` rather than of all of it. Absolute perplexity can therefore differ slightly from Table 1's 33.96. GPU and TPU read exactly the same documents in the same order, so the comparison is unaffected.

**Alternative not taken.** The full split would need about 1 TB of extra disk on each VM and several hours of download and conversion: extra spending and machine changes that this task does not grant.

## Smoke caps

Both the GPU smoke run and the TPU smoke attempts use the full command (with `--batch_size 128`) plus:

```
--num_training_steps 520 --eval_every 500
```

- **Training:** 520 update steps (1,040 micro-batches). This covers the first exact LORO step with QR, triangular solve and SVD at update step 500, the Adam-state refresh at step 500, the 5-step restart warmup, and 20 approximate steps after them. A 50-step cap would miss the exact-step code path entirely.
- **Evaluation:** one in-loop evaluation at step 500 and the final evaluation.
- **Checkpoints:** none, since the full run saves none.
- **Schedule:** with 520 steps the whole run is inside the 1000-step warmup. The cap is identical on both machines.

## Consistency criteria (fixed before the first TPU run)

The reference is one GPU full run of the original code (NVIDIA L4) with the same seed (0) and data as the TPU full run.

Two sources of difference are legitimate:

- **Initial low-rank factors.** The low-rank factors are re-initialized with `nn.init.xavier_normal_` *on the device*, so the CUDA and TPU random generators give different initial factors. This is a seed-like difference.
- **bf16 rounding.** The kernels and reduction orders differ.

The paper reports single runs without variance, so the thresholds come from the differences the paper itself treats as meaningful.

| Id | Metric (full run) | Threshold | Justification |
|---|---|---|---|
| C1 | Final validation perplexity, `exp(final eval loss)` | relative difference \|TPU - GPU\| / GPU <= **2%** | The headline claim is "2% better than the full-size baseline" (abstract; Table 1, 1B: 15.19 vs 15.56). In Table 1 (60M) LORO's nearest worse baselines are GaLore (34.88, +2.7%), LoRA (34.99, +3.0%) and ReLoRA (37.04, +9.1%). A deviation of at most 2% cannot move LORO past them, while it allows for seed-like variation (the 0.3% LORO vs full-size gap at 60M is below seed noise and is not used). |
| C2 | Validation perplexity at each in-loop evaluation (steps 1000, 2000, ..., 10000) | relative difference <= **5%** at every point | Intermediate points are noisier: around exact steps and restarts the curves are spiky (Figure 4, Figures 7-9). 5% is below the gap the paper uses to separate good from failing configurations: K = 500 vs K >= 750 in Figure 4, and rank 128 vs 64 (+16%) in Table 5. |
| C3 | Mean training loss over the last 1000 update steps (9001-10000) | absolute difference <= **0.03 nats** | Both runs read the same batches in the same order, so batch noise cancels. 2% in perplexity (C1) is 0.0198 nats; 0.03 nats leaves room for the training loss being one micro-batch per step rather than a 10M-token average. |
| C4 | Stability | every logged training loss and eval loss finite on the TPU (as on the GPU) | Figure 4 and Figures 5-6: the failure mode the paper guards against is divergence and loss spikes. |

The full migration is consistent when C1-C4 all pass, together with A.1 (exit 0 and the final eval written to `eval_stats_*.csv`) and A.2 (unchanged command).

### Smoke check (looser; TPU smoke attempt vs GPU smoke run, both with the smoke caps)

| Id | Metric (smoke run, 520 steps) | Threshold |
|---|---|---|
| S1 | Run completes (exit 0, final eval written); all logged losses finite | must hold |
| S2 | Training loss at update step 1 | absolute difference <= 0.13 nats (both start near ln 32000 = 10.37; only the initial factors differ). The loss is logged in bf16: between 8 and 16 one bf16 step is 0.0625 nats, so the threshold is two bf16 steps. It was 0.05 nats, which one rounding step would fail; it was corrected on 2026-12-30 before any TPU result existed (attempts 0 and 1 stopped before training) |
| S3 | Mean training loss over update steps 401-520 (includes the exact step at 500) | absolute difference <= 0.10 nats |
| S4 | Validation perplexity at step 500 and at the final evaluation | relative difference <= 10% |

The smoke thresholds are about 3x looser than C1/C3, because after 520 steps the model is still early in training, where small differences in the initial factors have a larger effect.

## Amendment 2 (2026-12-30T23:37:35Z, user decision, before any TPU final result)

Reason: the GPU full reference run of the original code (try 1, started 2026-12-30T21:03Z) diverged at update steps 926-945 (training loss 4.3 -> 11.6, then about 7; eval loss 6.79 / 6.89 / 7.07 at steps 1000 / 2000 / 3000; issue #47). Criteria C1-C3 compare against that run. Decision: rerun the GPU reference; if it also fails, compare the TPU result with the paper.

- **R2:** the GPU full reference is rerun with the identical original command (`trace/gpu_full`). Try 1 is kept as `trace/gpu_full_try1`.
- **R2 fails** if any training loss is non-finite, or if its eval loss at any eval step from 2000 onward is higher than its own eval loss at step 1000 (a healthy run decreases; try 1 fails this test).
- **If R2 does not fail:** C1-C4 as written above, against R2.
- **If R2 fails (fallback):**
  - **C1':** TPU final validation PPL within 3% of the paper's Table 1 value for LORO LLaMA-60M, 33.96 (i.e. 32.94 <= PPL <= 34.98).
  - **C3':** mean TPU training loss over update steps 826-925 within 0.03 nats of GPU try 1 over the same steps (the last 100 steps before its divergence).
  - **C4:** unchanged (all TPU losses finite).
  - C2 is dropped (no GPU eval exists before the divergence).
