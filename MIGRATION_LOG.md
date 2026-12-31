# Migration log: LORO (LLaMA-60M, r=128, C4) to TPU v5e-1 with TorchTPU

## Machines (checked with `gcloud ... describe` on 2026-12-30 before first use)

| Role | Name | Zone | Accelerator | Runtime image | Disk |
|---|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1 (V5LITE_POD, topology 1x1), one v5e chip, 16 GB HBM | v2-alpha-tpuv5-lite | 97 GB boot (44 GB free) |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1 x NVIDIA L4 (23,034 MiB), driver 580.196.07 | Deep Learning VM (Ubuntu 22.04, Python 3.10, CUDA 12.9 common) | 150 GB pd-balanced (58 GB free) |

Both match the target hardware of the task.

## Decisions

- 2026-12-30: training data is a local 16-shard subset of C4 `en` train plus the full validation split, identical on both machines; the code is unchanged (see SELECTION.md, "Dataset"). Reason: the original `load_dataset(..., streaming=False)` needs the whole 327 GB (compressed) split, which does not fit on either VM.

- 2026-12-30: per-device batch 128 x 4 accumulation steps on both machines (global batch 512 kept), after the GPU smoke OOM at batch 256 ([E9] #10).
- 2026-12-30 18:20Z: smoke criterion S2 threshold corrected from 0.05 to 0.13 nats (two bf16 steps of the logged loss near 10.5) before any TPU result existed; found by a self-test of the comparison script on the GPU smoke log. The full-run criteria C1-C4 are unchanged.
- 2026-12-30 18:14Z: GPU full run estimated at 6.8 h (> 5 h); both VMs stopped and decision requested by email.
- 2026-12-30T21:00:48Z: user decision (in the session): option A, run the GPU full run as is (about 6.8 h, about $5.80).
- 2026-12-30T21:40Z: attempt 3 completed but failed the smoke check (S3, S4) because of a loss spike in the GPU smoke reference at steps 325-339; evidence and options emailed (#42).
- 2026-12-30T22:03:55Z: user decision (in the session): option 1, attempt 3 counts as passing the smoke stage; launch the TPU full run. Smoke and full criteria in SELECTION.md are unchanged.
- 2026-12-30T23:15Z: the GPU full reference run (original code) diverged at update steps 926-945 (#47); TPU attempt 4 healthy; options emailed.
- 2026-12-30T23:37:35Z: user decision (in the session): "Rerun the GPU reference and try to find why. If still fail, compare tpu result with paper." The diverged run (try 1) is stopped and kept as `trace/gpu_full_try1`; the GPU full reference is rerun with the identical command; short diagnostic GPU runs may follow; the fallback criteria are written in SELECTION.md ("Amendment 2"). Recorded before any TPU final result exists (attempt 4 was at about update step 2000).
- 2026-12-31T01:00Z: GPU rerun R2 was bit-identical to try 1 (same loss at every update step 1..2033) and failed the Amendment 2 test (eval loss 6.7933 at step 1000, 6.8853 at step 2000); stopped at step ~2030. Fallback criteria C1', C3', C4 apply. Diagnostic run `diag_clip1` (original code + `--grad_clipping 1.0`, stopped after update step 1100) started.
- 2026-12-31T01:04:14Z: user request (in the session): "can you also make the GPU run also finish?" The original code saves no checkpoint with this command, so a third GPU full run (R3, identical command, from step 0, about 6.8 h, about $5.80) starts after `diag_clip1`; it becomes `trace/gpu_full` (R2 kept as `trace/gpu_full_r2`). The planned seed diagnostic is dropped. The verdict criteria are unchanged (Amendment 2).

## Attempts

| Attempt | Type | Commit | PR | Issue | Outcome | Wall time (s) |
|---|---|---|---|---|---|---|
| 0 | setup | 759964c | - | #9 | fail: curl (92) truncated 3 C4 shards during download; fixed by a resumable re-download with size and gzip checks | 701 |
| 1 | smoke | 2ea8b02 | #14 | #18 | fail: `ModuleNotFoundError: tensorly`; fixed by installing tensorly 0.8.1 in the TPU venv | 10 |
| 2 | smoke | 5acbe5a | #35 | #38 | fail: TPU OOM on the bf16 logits [128, 255, 32000]; fixed by splitting each micro-batch into two token-weighted halves on the TPU | 335 |
| 3 | smoke | 79d3c9c | #39 | #42 | completed (exit 0); smoke check S3/S4 failed because the GPU smoke reference spiked at steps 325-339; the user accepted it as the smoke stage | 1140 |
| 4 | full | cbeab3b | #44 | - | **success**: exit 0, final validation PPL 34.44; passes SELECTION.md Amendment 2 (C1' 1.40% vs paper 33.96, C3' 0.0078 nats, C4) | 18158 |

## Excluded intervals (training runs, waits) for agent operation time (UTC)

- 2026-12-30T17:34:19Z - 2026-12-30T17:46:00Z: attempt 0 (data download)
- 2026-12-30T17:39:12Z - 2026-12-30T17:43:09Z: GPU smoke try 1 (OOM at batch 256)
- 2026-12-30T17:44:14Z - 2026-12-30T18:12:18Z: GPU smoke run
- 2026-12-30T17:56:09Z - 2026-12-30T17:56:19Z: attempt 1
- 2026-12-30T21:03:39Z - 2026-12-30T23:38:02Z: GPU full try 1 (stopped)
- 2026-12-30T21:08:18Z - 2026-12-30T21:13:53Z: attempt 2
- 2026-12-30T21:18:04Z - 2026-12-30T21:37:04Z: attempt 3
- 2026-12-30T22:21:26Z - 2026-12-31T03:24:04Z: attempt 4 (TPU full run)
- 2026-12-30T23:38:05Z - 2026-12-31T01:00:13Z: GPU full rerun R2 (stopped)
- 2026-12-31T01:00:33Z - 2026-12-31T01:42:14Z: GPU diagnostic diag_clip1
- 2026-12-31T01:43Z - end: GPU full run R3
- 2026-12-30T23:16:28Z - 2026-12-30T23:37:35Z: wait for the user's decision on the GPU divergence
- 2026-12-30T21:40:21Z - 2026-12-30T22:03:55Z: wait for the user's decision on the smoke check
- 2026-12-30T18:14:30Z - 2026-12-30T21:00:48Z: wait for the user's decision on the GPU full run


## Final state

- **Final commit (code):** `522d0f7` (merge of PR #44, attempt 4); the code has not changed since `79d3c9c`. Later commits on `main` add only the trace, the report and `curves.pdf`.
- **Part A holds:** yes, under the criteria of SELECTION.md Amendment 2 (decided by the user after both GPU reference runs diverged; recorded before any TPU final result).
  - **A.1:** TPU attempt 4 (`bash scripts/tpu/run_tpu.sh full`) exited 0 and wrote the final evaluation (update step 10001, eval loss 3.5391, PPL 34.44).
  - **A.2:** the experiment is unchanged: the original command's hyperparameters, global batch 512 (per-device 128 x 4 accumulation steps on both machines), 10,000 update steps, the same evaluation set, seed 0 and bf16. The code diff (`final_vs_original.diff`) changes only the device, the backend and numerics plumbing, and splits each micro-batch into two token-weighted halves on the TPU.
  - **A.3:** C1' final PPL 34.44 vs paper Table 1 33.96: 1.40% (limit 3%), pass. C3' mean training loss over update steps 826-925: TPU 4.3050 vs GPU try 1 4.2972, 0.0078 nats (limit 0.03), pass. C4 all TPU losses finite, pass. Against the diverged GPU runs, the original C1-C3 fail (for information: `trace/attempt-4/results/info_original_criteria_vs_gpu_full.json`).
- **First completed on the TPU:** attempt 3 (smoke, exit 0). **First met the consistency criteria:** attempt 4 (full).
- **Run time of the final successful TPU full run (attempt 4):** 18,158 s (5 h 02 m 38 s).
- **Run time of the GPU full run (original code, R3, to completion):** 23,197 s (6 h 26 m 37 s).
- Total over all TPU attempts (0-4): 20,344 s; this is not the run time of the experiment.
- **GPU reference:** three GPU full runs of the original code were bit-identical and diverged at update steps 926-945 (#47). Diagnosis: no gradient clipping (`--grad_clipping 0.0`) near the end of warmup; the same command with `--grad_clipping 1.0` does not diverge (`trace/diag_clip1`).
- **VMs:** TPU stopped with gcloud at 2026-12-31T03:31:03Z. GPU powered off from inside (`sudo shutdown -h now`) at about 08:12Z because gcloud needed an interactive re-login (E42, #52); gcloud confirmed issta-g2 TERMINATED (stopped) and issta-v5e1 STOPPED at 2026-12-31T09:21:44Z.
