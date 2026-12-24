# Retraining on a desktop that can lose power, with optional cloud help

How to run the corrected training (UB-27, UB-29 and UB-30 fixed) on the GTX 1660 Ti
desktop, check it first with a short run, and move part of it to another GPU if time
gets short. Times come from run `2026-07-25_10-55-17`: 186.9 GPU-hours, or about
7.8 days without a pause.

> **Tested:** the short run, the forced stop, the resume and the fold split, on the real
> dataset, on a CPU-only Linux machine. **UNVERIFIED:** everything specific to Bazzite,
> to the GPU, and to the cloud providers.

## 1. Install

Use the Bazzite image for current NVIDIA cards (`-nvidia-open`, which covers the GTX 16
series). Everything below lives in your home folder and does not change the system.

```bash
nvidia-smi                       # must list the GTX 1660 Ti
brew install uv git-lfs          # install uv first: run.sh's own installer step is not needed then
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/bedinotto/UBench.git
cd UBench
git lfs pull --include="requirements/*.zip"    # dataset only, about 470 MB
```

Keep about 40 GB free. The 15 resume checkpoints and best models alone take about 14 GB.

## 2. Short end-to-end run

Eight images per subject, one epoch, all three models, all five folds, then the benchmark:

```bash
SAMPLES_PER_SUBJECT=8 ./run.sh --epochs 1
```

It passes when the last lines report success, `Successfully processed: 8003` appears, and
`outputs/latest/benchmark_comparison.csv` has three rows. The accuracy values mean nothing.

## 3. Power-cut rehearsal

```bash
export UBENCH_RUN_ID=powercut
.venv/bin/python -m codes.main_pipeline --models unet --folds 1 --epochs 4 --skip-benchmark
# after "Checkpoint saved" appears, in another terminal:  pkill -9 -f codes.main_pipeline
.venv/bin/python -m codes.main_pipeline --models unet --folds 1 --epochs 4 --skip-benchmark --resume powercut
unset UBENCH_RUN_ID
```

This uses the full dataset, so it also shows the real speed: U-Net took about 9 minutes per
epoch in the original run. It passes when the second command prints `Resuming from checkpoint`.
`pkill` does not cut the electricity; the saving code flushes to the disk to cover that case.

## 4. The real run

```bash
export UBENCH_BATCH_SIZES=unet=8,transunet=6,swin_unet_plus_plus=6 UBENCH_AMP=0
export UBENCH_RUN_ID=corrected-1
./run.sh --skip-setup --skip-extract
```

After any stop, repeat the first `export` line and run:

```bash
./run.sh --skip-setup --skip-extract --resume corrected-1
```

At most the epoch in progress is lost (about 4 to 9 minutes). Finished folds are skipped.
A resumed fold restarts its shuffling order, so it is valid but not bit-identical to an
uninterrupted one.

Turn off automatic suspend. Bazzite installs updates in the background but applies them at
the next restart. If the BIOS has "Restore on AC power loss", enable it so that the computer
starts by itself; you still have to log in and run the resume command.

## 5. Splitting the work with another GPU

Each of the 15 jobs (3 models, 5 folds) is independent. On the other machine, use the **same
commit**, the **same `UBENCH_RUN_ID`** and the same two pins from section 4. Without the pins,
a bigger GPU picks its own batch sizes and precision and the results are not comparable.

```bash
.venv/bin/python -m codes.main_pipeline --models swin --folds 4 5 --skip-benchmark
```

Then copy that machine's `outputs/corrected-1/models`, `outputs/corrected-1/checkpoints` and
`logs/corrected-1/*_metrics.json` into the same folders on the desktop, and run the resume
command from section 4. It skips the finished jobs and runs the benchmark for all of them.
Do not let two machines train the same job.

Training time from different GPUs cannot be compared, so report it only from the desktop.
Speed and memory are measured by the final benchmark, which should run on the desktop.
