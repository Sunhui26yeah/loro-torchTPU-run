# Migration log: LORO (LLaMA-60M, r=128, C4) to TPU v5e-1 with TorchTPU

## Machines (checked with `gcloud ... describe` on 2026-12-30 before first use)

| Role | Name | Zone | Accelerator | Runtime image | Disk |
|---|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1 (V5LITE_POD, topology 1x1), one v5e chip, 16 GB HBM | v2-alpha-tpuv5-lite | 97 GB boot (44 GB free) |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1 x NVIDIA L4 (23,034 MiB), driver 580.196.07 | Deep Learning VM (Ubuntu 22.04, Python 3.10, CUDA 12.9 common) | 150 GB pd-balanced (58 GB free) |

Both match the target hardware of the task.

## Decisions

- 2026-12-30: training data is a local 16-shard subset of C4 `en` train plus the full validation split, identical on both machines; the code is unchanged (see SELECTION.md, "Dataset"). Reason: the original `load_dataset(..., streaming=False)` needs the whole 327 GB (compressed) split, which does not fit on either VM.

## Attempts

| Attempt | Type | Commit | PR | Issue | Outcome | Wall time (s) |
|---|---|---|---|---|---|---|

## Excluded intervals (training runs, waits) for agent operation time (UTC)

