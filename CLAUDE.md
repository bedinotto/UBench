# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. It merges the project orientation guide with the **engineering & remediation program**: §1–§4 describe what the repo is and how it actually behaves today; §5–§12 govern how you work on it.

> **Role you assume:** Senior software engineer & computer scientist specialized in AI/ML systems. You verify empirically, you never assert what you have not executed, and you leave every file better than you found it.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

## Long Tasks section

- For long-running reports (e.g. /insights), work incrementally: save partial output to a file after each major step so progress survives session limits.

## Plugin Management

- When a plugin install fails to reconnect, retry the reconnect once, then report the failure and continue rather than repeatedly retrying.

## 1. What this is

UBench is a computer vision pipeline for **thermal facial region segmentation** (10 classes: background + 9 facial regions, Portuguese labels). It trains and benchmarks three architectures — **U-Net**, **TransUNet**, and **Swin-UNet++** — under a unified training loop on thermal `.tiff` images (K-fold cross-validation, AMP, hardware-aware batch sizing), then produces comparison reports and plots. All Python source lives in `codes/`; the repo root is kept clean (entry points + config only).

## 2. Current state — READ FIRST

**Phase 1 is complete** (T1.1–T1.8 landed): `./run.sh` works end-to-end, honestly, on smoke-level synthetic CPU data — preprocessing runs automatically, all 3 models train, and a 3-row `benchmark_comparison.csv` is produced. Partial-corpus runs reduce the fold count with a warning (leave-subjects-out CV; <2 subjects is an actionable error). Border-adjacent bounding boxes no longer shift masks (UB-08). Training failures are recorded and fatal: the SUCCESS banner requires zero recorded failures, failed runs exit non-zero with tracebacks in `error_log_*.txt`, and `--fail-fast` aborts on the first failure (UB-07). Interrupted runs resume: `--resume <run_id>` reuses `outputs/<run_id>` + `logs/<run_id>` and continues from epoch checkpoints with the metric history intact; `outputs/latest` points at the newest run (UB-06). `--epochs` is honored unconditionally (UB-13), and shell + Python share one `UBENCH_RUN_ID` — one `outputs/<ts>` and one `logs/<ts>` per `./run.sh` invocation (UB-14). Smoke-green ≠ real-data-green: a full real-data run (10 subjects, K=5) is plausible but **unverified** — `docs/phase1_realdata_checklist.md` is the GPU-box protocol that closes it (fresh clone → LFS pull → dry run → full `./run.sh` → resume drill → artifact checks). Phase 2 (make the *numbers trustworthy*) is underway: UB-09 (unsynced per-epoch timing) and UB-11 (inconsistent metric definitions) are **FIXED** — per-epoch inference timing is gone, and benchmark latency now runs through `timed_inference` (warm-up-discarded, CUDA-synced, conditions disclosed in the report); a single hard-metric authority (`codes/metrics.py`, argmax IoU + Dice, macro excl. absent classes, background separate) serves both trainer and benchmark, and the benchmark loss is the training CE+Dice. UB-10 (VRAM at unequal batch sizes) is **FIXED**: a fixed-batch inference probe (`probe_peak_memory`, "VRAM @ batch=4 (fixed)", CPU→"n/a"). Held-out test subjects landed (T2.4/M1): opt-in `test_subjects` (default empty) are excluded from all CV folds and each fold-model is scored on them, so the benchmark report/CSV carry both a CV and a TEST section. **Phase 2 is now complete** — the numbers are trustworthy: synchronized warm-up timing (UB-09), one hard-metric authority (UB-11), fixed-batch inference VRAM (UB-10), held-out test subjects (T2.4), and seeded reproducibility (T2.5: seeded DataLoader `generator` + per-worker init, a single cuDNN owner via the `deterministic` flag, per-run metadata JSON); dead code and scratch scripts are gone (T2.6: UB-15/UB-22, with UB-24 stray-output-dirs and UB-25 checkpoint-slimming folded in). The one outstanding cross-phase item is the **real-data validation on the human GPU box** (`docs/phase1_realdata_checklist.md`), which a citable run must pair with `test_subjects`. **Phase 3 (make the *science* credible) is underway:** T3.1 (UB-12) is **FIXED** — `codes/config.yaml` is now the single authority behind a typed pydantic schema (unknown keys/wrong types raise at startup), the dead root `config.yaml` is deleted, and loss/optimizer/scheduler/`class_weights` are wired from config with defaults equal to the old hardcoded values (verified numbers-unchanged via a deterministic loss-trajectory diff, branch vs main). T3.2 (UB-16/17, M5) is **FIXED** — two library-pretrained encoders (`swin_pretrained` = timm SwinV2-tiny; `transunet_pretrained` = timm R50+ViT-B/16 hybrid), 1-channel stems adapted by summing pretrained RGB kernels; the pretrained-load path is proven against the real HF checkpoints (adapted stem == summed RGB stem) and gated so CI/smoke stay offline; the from-scratch trio is retained for pretrained-vs-scratch comparison. T3.3 (UB-18, M4) is **FIXED** — per-family optimizer/scheduler recipes (`unet`→Adam/plateau; the transformer family→AdamW+warmup→cosine) resolved from the `recipes` config, with a kind-specific scheduler stepping cadence, checkpoint selection by val mIoU (not loss), and a resume recipe-mismatch guard; the CNN path is proven bit-identical (deterministic loss-trajectory diff). T3.4 (UB-19, M7) is **FIXED** — thermal preprocessing is now honest: normalization moved to **load time** (the `.npy` store resized Celsius; `fixed_range [20,40]°C` is the default, preserving absolute temperature), guarded by a `preprocess_manifest.json` schema version (legacy/stale data hard-errors with `--force-preprocess`); augmentation is physical (additive sensor drift + Gaussian noise in Celsius, `A.Affine` for geometry, seeded `A.Compose` for reproducibility); raw→°C is vectorized (≥100×). Also fixed the T3.2 CLI gap (UB-26: `--models` choices derived from the registry). T3.5 (UB-20b, M6) is **FIXED** — dependencies are single-sourced in `pyproject.toml`'s `[project]` table and installed from a generated lock (`requirements/requirements.cpu.lock`, committed for CI/dev; a CUDA lock generated on the GPU box), `codes/setup.py` installs via `uv pip sync` (backend-aware CPU default, refuses system-Python installs, no more `--force-reinstall --no-deps` against an aging `cu121`), and `run_metadata.json` records the active lock's sha256 — closing UB-20 (the CUDA lock is `UNVERIFIED` pending the GPU box; albumentations stays pinned `<2.0`). T3.6 (UB-21) is **FIXED** — imports are uniformly absolute (rooted at `codes.`); the `sys.path` hacks and the `try/except` dual-import fallbacks are gone; every entry point runs as a package (`python -m codes.<module>` — run.sh/run.bat and the test harness included); each model module has an offline `__main__` self-test and `test_all_models_registered` pins the 5-key registry. T3.7 (R9) is **FIXED** — the README is reconciled to the code (uv-lock install + `python -m codes.<module>` execution, per-family recipes + val-mIoU selection, leave-subjects-out CV + held-out `test_subjects`, `fixed_range` normalization, and the preprocessing stage restored to the flow diagram; the quickstart install + smoke were run verbatim in a fresh venv). **Phase 3 is now complete** — the *science is credible*: a single validated config (T3.1), library-pretrained encoders (T3.2), per-family recipes + mIoU selection (T3.3), honest thermal-domain preprocessing (T3.4), reproducible lockfiles (T3.5), and package-clean imports (T3.6). **The one remaining cross-phase item is the real-data validation on the human GPU box** (`docs/phase1_realdata_checklist.md` — CUDA lock, `--force-preprocess`, pretrained/recipes), which no sandbox can close. The frontier is now **Phase 4 (T4.1 Wilcoxon significance + enhancements)**. Every defect is catalogued in the ledger (§5) with verified locations; treat it as ground truth, do not re-litigate it, and do re-verify each item with a test as you fix it. Work proceeds in phases (§9): make it *run* → make the *numbers trustworthy* → make the *science credible* → enhance.

**Prime directive:** *No task is "done" until its acceptance test passes in a real execution.* Reading code is not verification. If you cannot run something, say so explicitly and mark the task blocked.

The safety net exists: `codes/tests/` is a real committed suite (41 tests, CPU-only) with ruff and CI (§3.5, §7.4). The smoke test — not "running the pipeline" — is how changes are validated. (`codes/tests/` still also holds legacy gitignored debug scripts; their removal is T2.6.)

---

## 3. Commands & Environment

### 3.1 Environment setup (always a venv — never system Python)

```bash
uv venv && source .venv/bin/activate     # always a venv — never system Python

# Dev/CI: install the exact pinned CPU environment from the committed lock.
# --torch-backend=cpu pulls torch/torchvision from the PyTorch CPU index; the
# dev extra (ruff, pytest) is compiled into the lock.
uv pip sync requirements/requirements.cpu.lock --torch-backend=cpu
```

Dependencies live in **one** place — the `[project]` table of `pyproject.toml` — and are installed from a **generated lock**, never from loose `>=` floors (UB-20b/T3.5, R5). Two locks cover the two torch wheel indexes: **`requirements/requirements.cpu.lock`** (committed; CI + dev, generated with `uv pip compile pyproject.toml --extra dev --python-version 3.10 --torch-backend=cpu` — pinned to the requires-python **floor** so it installs across 3.10–3.13) and **`requirements/requirements.cuda.lock`** (also **committed**, generated on the GPU box with `uv pip compile … --python-version 3.10 --torch-backend=cu121`). CI never installs the CUDA lock — its wheel index is unreachable from there — but the file is versioned so the reported run's environment is recoverable; `run_metadata.json`'s `lockfile_hash` is its sha256. `codes/setup.py` installs from the lock via `uv pip sync` (CPU by default; an NVIDIA driver or `UBENCH_TORCH_BACKEND=cpu|cu121|cu118` selects the backend), **refuses system-Python installs**, and does **not** create a nested venv (that would orphan `run.sh`'s interpreter — activate a venv first). Python 3.13 runs the CPU path (CPU wheels exist for it); CUDA wheels gate the GPU box to 3.10/3.11. All remediation work happens **CPU-first**; GPU is required only for Phase-3 retraining and real benchmark numbers.

### 3.2 Entry points and flag forwarding

```bash
./run.sh                                  # Linux/Mac
run.bat                                   # Windows
./run.sh --skip-extract --skip-setup --models unet --epochs 10
./run.sh --models transunet swin          # choices derived from the registry (UB-26): unet, transunet, swin(=swin_unet_plus_plus), swin_pretrained, transunet_pretrained
./run.sh --skip-benchmark
```

`run.sh`/`run.bat` handle `--skip-extract` and `--skip-setup` themselves and forward everything else (`--models`, `--epochs`, `--skip-benchmark`, `--fail-fast`, `--resume`) to `codes/main_pipeline.py`. Both scripts export their run id as `UBENCH_RUN_ID` so shell and Python share one run identity (UB-14; run.bat's export is UNVERIFIED — no Windows box). `run.sh` uses an id the caller exported, and a timestamp otherwise (UB-41); `run.bat` always uses a timestamp. When debugging a single stage, call the `codes/*.py` script directly instead of going through `run.sh`.

### 3.3 Running stages directly

```bash
python -m codes.extract_data          # unzip requirements/*.zip -> data/ (needs Git LFS)
python -m codes.setup                 # env validation + CUDA torch install (GPU boxes)
python -m codes.preprocess_data       # writes data/processed/ + metadata.csv; the pipeline runs this
                                      # automatically when metadata.csv is absent (T1.1);
                                      # --force-preprocess on main_pipeline rebuilds unconditionally
python -m codes.main_pipeline --models unet --epochs 10 --skip-benchmark
```

**Correction to previous guidance:** `python -m codes.benchmark_models` does **not** run a standalone benchmark — its `__main__` only prints a readiness message. Benchmarking runs via `main_pipeline` (or by importing `run_benchmark()` yourself).

### 3.4 Fast dev loops (env vars honored by the code)

```bash
SAMPLES_PER_SUBJECT=4 NUM_EPOCHS=1 K_FOLDS=2 NUM_WORKERS=0 \
  python -m codes.main_pipeline --models unet --skip-benchmark
```

`SAMPLES_PER_SUBJECT` keeps the first N rows of every subject; `LIMIT_SAMPLES` truncates metadata rows (on the real corpus a small value keeps only S1, UB-39); `NUM_EPOCHS`, `K_FOLDS`, `NUM_WORKERS` override config/hardware values; `UBENCH_LOG_DIR` redirects child-script logging. Every behavior must be provable in seconds with these — **never** launch a 100-epoch or full-dataset run as part of development or CI.

### 3.5 Gates (exist after Phase 0)

```bash
ruff check codes/                          # lint gate
pytest codes/tests -x -q                   # unit/integration gate
pytest codes/tests/test_pipeline_smoke.py -x -q   # E2E gate — the definition of "the repo works"
```

---

## 4. Architecture

### 4.1 Execution flow

```
run.sh / run.bat
  └─ codes/setup.py             # validate Python/CUDA, install deps from the lock (UB-33: gates on uv, not pip)
  │                             # its own step 7 already extracts; STEP 1 runs BEFORE extraction (UB-31)
  └─ codes/extract_data.py      # unzip requirements/*.zip -> data/, generate annotations (imports pandas)
  └─ codes/main_pipeline.py     # orchestrator (Pipeline class)
       ├─ codes/hardware_detector.py   # GPU probe, min-6GB check, batch-size/worker scaling
       ├─ codes/preprocess_data.py     # invoked automatically when data/processed/metadata.csv absent (T1.1)
       ├─ codes/unified_data.py        # Config, S1..S10 discovery, GroupKFold loaders
       ├─ codes/unified_training.py    # UnifiedTrainer: shared train/val loop, checkpoints
       │    ├─ codes/unet_v2.py                (registry: "unet")
       │    ├─ codes/transunet.py              (registry: "transunet")
       │    └─ codes/swin_unet_plus_plus.py    (registry: "swin_unet_plus_plus")
       └─ codes/benchmark_models.py    # cross-model comparison, plots, reports
```

**Data-flow contract:** `extract_data.py` → `preprocess_data.py` (produces `data/processed/{images/*.npy, masks/*.png, metadata.csv}`) → `create_single_fold_loader` (lazy, one fold at a time; `create_kfold_data_loaders` exists but the pipeline uses the single-fold variant to avoid worker/semaphore leaks) → `UnifiedTrainer` (saves `outputs/<run>/models/best_<key>_fold_<n>_model.pth` + full `checkpoints/`; all paths from `codes/naming.py`) → `run_benchmark` (loads those weights via the same authority, writes `benchmark_comparison.csv`, plots, report).

### 4.2 Configuration — where truth actually lives

`codes/unified_data.py:Config` loads **`codes/config.yaml`** (`Path(__file__).parent / "config.yaml"`) — the **single** config authority (UB-12 fixed, T3.1). It is validated through a typed pydantic schema (`codes/config_schema.py`, `extra="forbid"`) at import time: an **unknown key or wrong-typed value raises a `ValueError` at startup** instead of being silently ignored by the old `.get(key, default)` lookups. The dead root-level `config.yaml` was **deleted**; do not reintroduce a second config file (§11). Every remaining key is consumed — the dead ones are gone (`training.batch_sizes` deleted, `hardware_detector` is the sole batch-size authority; the producerless `CLASS_WEIGHTS` branch removed). **Now wired from config** (defaults reproduce the previous hardcoded values, so numbers are unchanged): `loss` (`ce_weight`/`dice_weight`/`class_weights`), `optimizer` (`name`/`weight_decay`/`betas` — only `adam` is accepted; any other name hard-raises), and `scheduler` (`name`/`patience`/`factor` — only `reduce_on_plateau`). `class_weights` supports `null` (uniform, the default), `"balanced"` (inverse **train-fold** frequency, opt-in, never val/test), or an explicit per-class list. **Augmentation and hardware remain code-owned** (the augmentation pipeline stays hardcoded pending T3.4; device/batch/worker/AMP stay in `hardware_detector`) — they were never in the loaded config and vanished with the root file. `--epochs` on the CLI overrides config via the `NUM_EPOCHS` env var (`apply_epochs_override` in `main_pipeline.py`), exported whenever the flag is given (UB-13 fixed, T1.8); `NUM_EPOCHS`/`K_FOLDS`/`TEST_SUBJECTS`/`UBENCH_DETERMINISTIC` env overrides are preserved.

### 4.3 Hardware auto-scaling

`codes/hardware_detector.py:detect_and_optimize` profiles the GPU at pipeline start and picks per-model batch sizes, worker count, and AMP strategy (GTX-class cards and CPUs get AMP disabled; the 6 GB GTX 1660 Ti is the baseline tier). Batch-size keys are the canonical registry names (`unet`, `transunet`, `swin_unet_plus_plus`) in every tier, consumed via hard `[key]` lookup; per-tier key parity with the model registry is test-enforced (`test_batch_size_keys.py`), so registering a new model forces a batch-size entry (UB-05 fixed, T1.3). Do not disable mixed precision for memory-constrained GPUs.

### 4.4 Multi-dataset discovery and ID namespacing

`codes/unified_data.py:MultiDirectoryDataLoader` scans `data/` for `S1`–`S10` directories and merges them, prefixing sample IDs by source dataset (e.g. `S1/R11104`) to keep them unique. Each dataset's annotations can live in either of two layouts — both are checked automatically: `data/S1_polygonal_masks.json` + `data/S1_bounding_boxes.csv` (root-level, recommended), or `data/S1/polygonal_masks.json` + `data/S1/bounding_boxes.csv` (inside the dataset dir). TIFF resolution goes through `get_tiff_path`, which extracts digits from the sample ID and expects `R{digits}.tiff`.

### 4.5 Splits — what the code actually does

Splitting is `GroupKFold(groups=df['dataset'])`: **whole subject directories are held out per fold** (leave-subjects-out CV). This is the methodologically correct choice for face data (frames of one person are near-duplicates), and it is *not* a stratified per-dataset split. `resolve_fold_count` (in `unified_data.py`, resolved once by the pipeline and by both loader factories) reduces `k_folds` to the subject count with a loud warning and raises an actionable error below 2 subjects (UB-03/04 fixed, T1.4). Held-out **test subjects** landed (T2.4/M1): `config.test_subjects` (default empty; `TEST_SUBJECTS` env override) are removed from the CV pool inside `load_split_metadata` — so the fold-count guard and both loader factories operate on the training pool and no fold can see them — and `create_test_loader` yields exactly those subjects; an unknown id or a holdout leaving <2 CV subjects is a hard error. The benchmark scores each fold-model on the held-out set (CV selects, TEST headlines; never tuned on test).

### 4.6 Shared training loop, model-specific architectures

All models train through the same `UnifiedTrainer` (`codes/unified_training.py`): identical augmentations, combined Cross-Entropy + Dice loss (`CombinedLoss`), gradient clipping, NaN protection, per-epoch checkpointing. This shared loop is what makes cross-model numbers comparable — **when adding a new model architecture**: implement it as an `nn.Module` decorated with `@register_model("<key>")` in a new `codes/<model>.py`, import the module in `main_pipeline.py` so registration runs, add its batch-size key to `hardware_detector.py`, assign it to a family in `codes/config.yaml`'s `recipes.model_families`, and integrate through `UnifiedTrainer` rather than writing a parallel training loop.

**Per-family recipes (T3.3/UB-18/M4).** Identical hyperparameters are *not* fair across architecture families. The optimizer/scheduler recipe is resolved per model key via `config_schema.resolve_recipe` from the `recipes` config section: `unet` → **cnn** family = Adam + `ReduceLROnPlateau` (unchanged; proven bit-identical); the transformer family (`transunet`, `swin_unet_plus_plus`, `swin_pretrained`, `transunet_pretrained`) = **AdamW** (wd 0.05) + **linear-warmup→cosine**, grad-clip 1.0. A model not in `recipes.model_families` inherits the global `optimizer`/`scheduler`; an unknown family name is a hard error (R4). **Scheduler stepping cadence is kind-specific and load-bearing:** plateau steps once per epoch **with** the val metric; `warmup_cosine` steps once per optimizer step **without** an argument (a positional arg is read by stdlib schedulers as an epoch index — silent LR corruption). The checkpoint's recipe is recorded, and `--resume` **hard-errors** on a recipe mismatch (never loads an AdamW state into Adam). **Checkpoint selection is by val mIoU** (the headline metric, M4), not val loss (which is still logged); `benchmark_models` loads each fold's `best_*.pth` by filename, unchanged. The from-scratch/pretrained split means the fair comparison is pretrained-vs-scratch, not "same hyperparameters".

**Registered models (T3.2):** five keys — `unet`, `transunet`, `swin_unet_plus_plus` (the from-scratch trio) plus the pretrained encoders `swin_pretrained` (timm SwinV2-tiny + conv decoder, ~35M) and `transunet_pretrained` (timm R50+ViT-B/16 hybrid + upsampling decoder, ~99M, the heaviest model). The pretrained pair adopts library encoders via `timm` (M5) rather than repairing hand-rolled attention; 1-channel thermal input uses timm's `in_chans=1` stem adaptation, which **sums the pretrained RGB kernels** (`codes/pretrained_stem.py:sum_rgb_kernels`). Weight download is gated by `pretrained` / `UBENCH_PRETRAINED` (default on for real runs; tests and the CPU smoke build the identical architecture with random weights and never touch the network). The from-scratch variants are retained deliberately as an explicitly-scoped small-data baseline so the benchmark can compare pretrained vs scratch; `codes/swin_unet_plus_plus.py` in particular is kept **only** as a historical baseline — its attention is known-defective (UB-17) and is superseded by `swin_pretrained`.

### 4.7 Run identity & resume

Every `main_pipeline.py` invocation writes all artifacts under `outputs/<run_id>/` (models, plots, checkpoints) and `logs/<run_id>/` (per-stage logs, metrics JSON, benchmark report). The run id is resolved in `Pipeline.__init__` with precedence **`--resume` > `UBENCH_RUN_ID` > fresh timestamp**: `run.sh` resolves the id in the same order and `run.bat` always mints a timestamp; both export it as `UBENCH_RUN_ID`, so one `./run.sh` invocation produces exactly one run dir pair (UB-14); `--resume <run_id>` reuses an existing run's dirs so `UnifiedTrainer._find_latest_checkpoint()` picks up its epoch checkpoints and the metric history continues rather than restarting (UB-06). A missing `--resume` run dir is an actionable `FileNotFoundError` listing available run IDs. `outputs/latest` is a symlink to the newest run dir, replaced atomically; nothing from a previous run is overwritten unless you `--resume` it. In `run.sh`, Python's TeeLogger is the sole writer of `logs/<ts>/pipeline.log`; the shell's own capture goes to `console.log`.

### 4.8 Dev/debug scripts

`codes/tests/` is the committed test suite (Phase 0). The former ad-hoc debugging scripts (NaN-in-AMP diagnostics `test_unet_nan*.py`, `test_suite.py`) and one-off inspection utilities (`inspect_ids.py`, `verify_regex.py`, `print_all_missing.py`, `test_edge_cases.py`) were **deleted** in T2.6 (UB-22), along with `inference_comparison.py` (orphaned) and both `collect_ignore_glob` hooks — there is no scratch code left outside the pipeline's execution path.

**Imports & execution (T3.6/UB-21).** All modules use absolute imports rooted at `codes.` — no relative imports, no `sys.path` hacks, no `try/except` dual-import fallbacks. Run any module as a **package**: `python -m codes.<module>` (not `python codes/<module>.py`, which breaks without the removed path hacks) — this is exactly what `run.sh`/`run.bat` and the test harness invoke (the harness puts the repo root on `PYTHONPATH` since its subprocess CWD is the fixture dir). Each model module has an offline `__main__` self-test: `python -m codes.transunet` builds it with random weights and prints the forward-pass shape.

### 4.9 Thermal preprocessing & augmentation (T3.4/M7)

Preprocessing (`preprocess_data.py`) converts raw TIFF → °C (`raw_to_celsius`, array-native — no `np.vectorize` per-pixel loop), crops, and stores **resized Celsius** `.npy` (absolute temperature, *not* normalized). It writes `data/processed/preprocess_manifest.json` (`preprocess_version`); `ThermalFaceDataset` verifies it in `_read_all_metadata` and **hard-errors** on a missing/stale manifest (legacy [0,1] data), naming `--force-preprocess`. **Normalization is applied at load time** via the single authority `codes/utils.apply_normalization` (`preprocessing.normalization`: `fixed_range` default maps `[20,40]°C`→[0,1] preserving absolute temperature; `per_image_minmax` legacy). Because normalization moved after resize, per-image min-max numbers shift slightly (min-max doesn't commute with resize; `fixed_range` does) — a disclosed, tested change. **Augmentation** (`codes/augmentation.build_thermal_transform`, single authority) acts on the Celsius array *before* normalization: flip + `A.Affine` (migrated from deprecated `ShiftScaleRotate`, pinned albumentations `<2.0`) + `ThermalSensorNoise` (additive drift ±°C + Gaussian noise — physical, not multiplicative). Reproducibility comes from `A.Compose(seed=RANDOM_SEED)` (albumentations owns its RNG; the global `np.random` seed does not control it). The normalization mode+range is recorded in `run_metadata.json` (M9 — it changes what the pretrained stems see).

---

## 5. Known-Defect Ledger (verified — single source of truth)

Update the **Status** column as work lands (`OPEN → IN-PROGRESS → FIXED@<sha>`). Never delete rows; history matters.

| ID | Sev | Location | Defect (verified behavior) | Status |
|----|-----|----------|----------------------------|--------|
| UB-01 | Blocker | `run.sh`, `main_pipeline.py` | `preprocess_data.py` is never invoked by any entry point; loaders require `data/processed/metadata.csv` → fresh clone fails 15/15 train attempts. README omits the step. | FIXED@03e6dbb |
| UB-02 | Blocker | `benchmark_models.py:~443-452` vs `main_pipeline.py:train_model` | Filename contract mismatch: training saves `best_unet_fold_N_model.pth`, `best_swin_unet_plus_plus_fold_N_model.pth` (registry names); benchmark searches `best_u_net_…`/`best_swin_unetplusplus_…` (display names via `_safe_filename`). Only TransUNet matches → comparison silently contains 1 of 3 models. | FIXED@dd5fa8d |
| UB-03 | Blocker | `unified_data.py:~427,~540` | `GroupKFold(n_splits=K_FOLDS)` with `groups=df['dataset']` raises `ValueError` whenever #datasets < K (default 5). | FIXED@73967c8 |
| UB-04 | Blocker/Docs | `unified_data.py`, `README` | Split semantics contradict docs: leave-subjects-out in code vs stratified-per-dataset in README, whose example fold counts GroupKFold cannot produce. Fix the docs, not the split. | FIXED@73967c8 |
| UB-05 | Blocker | `main_pipeline.py:121` + `hardware_detector.py` | Batch-size keys `{unet, transunet, swin}` vs lookup `swin_unet_plus_plus` → `.get(key, 8)` silently returns 8. OOM risk at the advertised 6 GB minimum; waste on large GPUs. | FIXED@cd3afa4 |
| UB-06 | Major | `main_pipeline.py`, `unified_training.py` | Auto-resume dead across restarts: checkpoints under `outputs/<timestamp>/checkpoints`, new timestamp per invocation → `_find_latest_checkpoint()` scans empty dir. *Also found during fix: numpy scalars in the checkpoint's metric history were rejected by `torch.load(weights_only=True)`.* | FIXED@01244fa |
| UB-07 | Major | `main_pipeline.py` | Failures swallowed: per-model/fold `try/except` prints one line, continues; SUCCESS banner + exit 0 possible with zero trained models; `main()`'s error-log writer unreachable. | FIXED@74e1b43 |
| UB-08 | Major | `preprocess_data.py:66-67` vs `crop_to_bbox` | Polygon offset `bbox.min − 10` unclamped while crop origin is `max(0, …)` → masks shifted up to 10 px for border-adjacent faces. Silent label corruption. | FIXED@cc890de |
| UB-09 | Major | `unified_training.py:validate` | Per-epoch "inference time" without `torch.cuda.synchronize()` (measures launch, includes loss). Benchmark syncs correctly but discards no warm-up batches. | FIXED@bc01d07 |
| UB-10 | Major | `benchmark_models.py` | Peak-VRAM compared across models at different batch sizes (worsened by UB-05). | FIXED@3bbe8df |
| UB-11 | Major | `unified_training.py`, `benchmark_models.py` | Metric inconsistency: hard IoU vs *soft* Dice (softmax, incl. background, unweighted ragged batches); benchmark `avg_loss` CE-only vs training CE+Dice. | FIXED@3260638 |
| UB-12 | Major | root `config.yaml`, `codes/config.yaml`, `unified_training.py:176` | Config drift: root YAML loaded by nothing; `training.batch_sizes` unconsumed; `CLASS_WEIGHTS` has no producer; scheduler/optimizer hardcoded. | FIXED@72c59f4 |
| UB-13 | Minor | `main_pipeline.py:373` | `--epochs 100` explicitly passed is ignored (`if args.epochs != 100`). Use `default=None`. | FIXED@add5229 |
| UB-14 | Minor | `run.sh` + `main_pipeline.py` | Two timestamps per run → duplicate `logs/<ts>` dirs; run.sh's final message points at the wrong one. | FIXED@add5229 |
| UB-15 | Minor | various | Dead code: `train_iou_metric` never updated; `calculate_iou` unused; no-op `load_shared_data`; 11-panels-in-10-axes grid; `normalize_thermal` returns un-normalized image when min==max. | FIXED@5991f60 |
| UB-16 | Method | `transunet.py` | ViT-B scale (~100M params) trained from scratch on ~1.8k images, plain Adam, no warmup/wd/dropout — guarantees transformer underperformance; invalidates fairness claims. | FIXED@faa9a2d (new `transunet_pretrained`: timm R50+ViT-B/16, ImageNet-pretrained; from-scratch `transunet` retained as scoped baseline) |
| UB-17 | Method | `swin_unet_plus_plus.py` | Shifted windows **without attention mask**; **no relative position bias & no positional embedding** (window attention permutation-invariant; deepest-stage shift a no-op); CNN decoder; no deep supervision; redundant third nested column; final 4× bilinear jump from H/4. | FIXED@faa9a2d (superseded) — new `swin_pretrained` (timm SwinV2); legacy module kept as a defective historical baseline, not repaired |
| UB-18 | Method | `unified_training.py` | Identical hyperparameters ≠ fair across families; best checkpoint by val *loss* vs headline mIoU; selection and reporting on same folds (no held-out test set). | FIXED@b74ef7d — all three sub-claims closed: per-family recipes (CNN Adam/plateau vs transformer AdamW+warmup→cosine, `recipes` config); best checkpoint now by val **mIoU**; held-out test set landed in T2.4/M1 (selection on CV folds, headline on held-out `test_subjects`) |
| UB-19 | Method | `utils.py`, `unified_data.py` | Per-image min–max destroys absolute temperature; `RandomBrightnessContrast` physically dubious on thermal; `np.vectorize` raw→°C is a per-pixel Python loop. | FIXED@5f8e15b — design (i): `.npy` store Celsius, normalization applied at load (`fixed_range` default preserves absolute temp; `per_image_minmax` legacy); manifest guards the schema version (missing/stale → hard error). Physical augmentation (additive drift+noise in Celsius, `A.Affine`) @4a0d65c; vectorized raw→°C (≥100×) @df517ee. |
| UB-20 | Method/Env | `unified_data.py`, `setup.py`, requirements | No DataLoader `generator`/`worker_init_fn`; `cudnn.benchmark` contradiction; unpinned `>=` deps (albumentations 2.x breaks `ShiftScaleRotate(value=…)`); `--force-reinstall --no-deps` torch against aging `cu121` index; system-Python installs. *Note: albumentations 2.0.8 rejects `ShiftScaleRotate(value=…)` (Phase 0/D2); pinned `<2.0` in Session 1; API migration lands with T3.4.* | **20a FIXED@c85a5c5** (seeded `generator`+`worker_init_fn`, single cuDNN owner via `deterministic` flag, per-run metadata — T2.5); **20b FIXED@0cc7724** (T3.5: deps single-sourced in `pyproject.toml` `[project]`; generated `requirements.cpu.lock` (committed, CI installs via `uv pip sync --torch-backend=cpu`); `setup.py` installs from the lock — no system-Python `--break-system-packages`, no `--force-reinstall --no-deps`, backend-aware index; `run_metadata.json` records the lock sha256. The CUDA lock was generated on the GPU box and **is committed** (`requirements/requirements.cuda.lock`) — CI never installs it, its wheel index being unreachable from there, but versioning it is what makes the reported run's environment recoverable; albumentations pin stays `<2.0` (2.x migration out of scope). `run.bat` unchanged/`UNVERIFIED: Windows` — it installs by invoking `setup.py`.) UB-20 fully closed. |
| UB-21 | Hygiene | `codes/*.py` | Three import styles; no `__init__.py`; model files crash if run directly (relative imports). | FIXED@1800abf — absolute imports rooted at `codes.` everywhere; `sys.path.insert` (main_pipeline/preprocess_data/setup) and all `try/except` bare dual-import fallbacks removed (incl. unified_data + the nested arms in extract_data/setup, beyond the initial inventory; genuine optional guards like `_start_log=None` kept); entry points run `python -m codes.<module>` (run.sh/run.bat/test-harness, latter via PYTHONPATH); 5 model `__main__` self-tests + `test_all_models_registered` pin the 5-key registry. Pure refactor — suite+smoke green. |
| UB-22 | Hygiene | repo root, `.gitignore` | Scratch scripts committed; `inference_comparison.py` orphaned (wire or delete); `codes/tests/*` gitignored while `pytest` is required; `CLAUDE.md` gitignored. | FIXED@d81b7a3 |
| UB-23 | Blocker | `codes/hardware_detector.py` | `detect()` calls `sys.exit(1)` when CUDA is unavailable; contradicts §3.1 CPU-first doctrine; blocks CI E2E. Phase 0 worked around it with a test-only runner that patches detection (removed by the fix: CPU profile behind explicit `UBENCH_ALLOW_CPU=1` opt-in). | FIXED@af14b13 |
| UB-24 | Hygiene | `preprocess_data.py:22`, `unified_data.py:Config.__init__` | `preprocess_all_data()` builds a default `Config()`, whose constructor mkdirs **top-level** `outputs/{models,plots,predictions}` — clutter beside the real `outputs/<run_id>/` dirs on every fresh clone's first run. Found during T1.8's run-dir accounting. Fold into T2.6 or T3.1. | FIXED@3b5d69e |
| UB-25 | Hygiene | `codes/tests/*` subprocess runs | Full-suite runs persist ~10–15 GB of full-state checkpoints across retained pytest temp dirs (3-run default retention); near-full disks turn this into spurious ENOSPC reds. Mitigated by `tmp_path_retention_policy = "failed"` (Session 6); root-cause slimming (e.g., skip per-epoch resume checkpoints under smoke configs) decided in T2.6. | FIXED@0d12ca1 (retain only latest resume checkpoint; UB-06 re-verified) |
| UB-26 | Blocker/Docs | `main_pipeline.py:596` | `--models` argparse `choices=['unet','transunet','swin']` was a hand-maintained second authority (UB-02/UB-05 class): it rejected the registered T3.2 keys `swin_pretrained`/`transunet_pretrained` that the README and `docs/phase1_realdata_checklist.md` advertise, blocking the human GPU-box validation run. Found in T3.3; pulled into T3.4. | FIXED@dc3fe29 — choices derived from `get_registered_models()` + an explicit `swin` alias table; alias resolved once in the training loop. `test_cli.py` proves every registered key parses and unknown errors. |
| UB-27 | Method/Blocker | `generate_boxes_polygons.py:76` (scheme selection) vs `:48-58` (`LANDMARK_MAPPINGS_43`) | The landmark scheme was chosen per **file**, from the count of `x{i}` columns in the CSV header. Every `data/S{n}.csv` declares all 146 x/y columns for every row (profile frames just leave indices 43..72 empty), so `num_points` was always 73, **`LANDMARK_MAPPINGS_43` was dead code that never executed**, and profile rows (~50% of the corpus: 4038/8074) were rasterized through the 73-point mapping. Measured: `Boca`/`Labios`/`Testa` (indices 48-72) got no points → class **absent** from the reference (presence 0.5%/0.0%/0.0% in profile frames vs 100% frontal); `Olho direito` (42-47) got a single point → degenerate polygon (20 px/img vs 416); `Olho esquerdo` (36-41) got six points belonging to `Labios`/`Testa` → displaced blob (6092 px/img vs 433). Silent label corruption, UB-08 class. **This — not a shared-index overwrite — is the true cause of the lateral IoU asymmetry** reported in the dissertation's §6.5.1, whose retrospective audit had inferred the wrong mechanism from reading `LANDMARK_MAPPINGS_43` without checking that it was reachable. | FIXED@9712d2c — scheme resolved from the landmarks each **row** fills (`_count_filled_landmarks` + `_resolve_landmark_mapping`); unknown counts raise instead of falling back to 73 (R4). `test_landmark_mapping.py` drives a raw CSV with a 73-column header and a 43-filled row. Data **deliberately not regenerated**: `_generate_annotations` skips existing JSONs and the ten `S*_polygonal_masks.json` of run `2026-07-25_10-55-17` are verified byte-identical after the change. |
| UB-29 | Method/Blocker | `generate_boxes_polygons.py:LANDMARK_MAPPINGS_43` | Latent until UB-27 was fixed, then live: the 43-point mapping double-books indices **12-15 for both eyebrows** and **22-26 for both eyes**. `create_segmentation_mask` paints in `REGION_NAMES` order, so the right side would erase the left and one class would be absent from every profile frame — the exact corruption UB-27 produced, merely relocated. All 43 indices are consumed with no gaps, so the profile scheme annotates only the **visible** side, and which side that is is not stated in any CSV column. | FIXED@9376336 — the side is **derived from the landmark geometry** and the derivation validated on the real corpus (`data/scripts/a13_landmark_side_evidence.py`): the dataset's naming is image-side (`Olho esquerdo` holds the smaller x in **99.9%** of 4225 frontal rows), and two independent, orthogonal signals agree monotonically that the eye surviving into profile is the one **opposite** the nose's displacement — relative eye width (0.813/0.920/1.021/1.123/1.292) and eye-to-nose distance (0.140 vs 0.269 at far-left; 0.275 vs 0.144 at far-right). `_resolve_visible_side` applies it, `_drop_occluded_side` omits the unannotated side (never duplicates it), and the ±0.15 ambiguous band raises (23/4170 rows = 0.55%). Full corpus: 8252 images written, **4105 profiles now carry exactly one lateral side** (1957 right / 2148 left), 4147 frontals unchanged with both; 82 rows skipped-and-counted, with a >5% skip rate raising as systemic (R4). Rule is **derived and validated, not the dataset's published specification** — a published per-side convention supersedes it. |
| UB-28 | Major | `benchmark_models.py:probe_peak_memory` vs `run_benchmark` + `main_pipeline.py:488` | UB-10 fixed the *batch size* but not the *isolation*: `max_memory_allocated()` is a device-wide counter and `reset_peak_memory_stats()` re-seeds the peak to the currently-allocated total, not zero. `main_pipeline` builds every model into `models_dict` and `load_model` moves each onto the GPU without ever moving it off, so each probe was charged for every model benchmarked before it. Inflation grew monotonically with probe order (measured +30.9 / +325.5 / +636.5 MB) and **inverted the VRAM ordering**: the run reports U-Net < TransUNet < Swin-UNet++, the truth is Swin-UNet++ < U-Net < TransUNet. Found in the post-run analysis of the dissertation's §6.7. | FIXED@da23a47 — probe now reports `own parameters + working-set delta` (baseline via `memory_allocated()` before the input is allocated) plus a discarded warm-up forward (first CUDA forward allocates cuDNN handles/workspaces, worth ~7.8 MB). `test_memory.py` sweeps a resident baseline of 0/400/1024 MB and demands a constant answer; `data/scripts/a10_vram_isolated_probe.py` proves it on the real GPU — isolated ×3 bit-identical (555.86 / 591.65 / 300.61 MB), isolated↔cumulative drift ≤0.12 MB (was 325.5), 300 MB ballast ≤0.88 MB. Numbers of the reported run are **not** retroactively corrected; the dissertation reports the re-measured figures and discloses both. |
| UB-30 | Method/Blocker | `augmentation.py:build_thermal_transform` (`A.HorizontalFlip`) vs `config.yaml:regions` | The horizontal flip was applied identically to image and mask — correct for side-agnostic classes, wrong for the four **lateralised** ones (`Sombrancelha esquerda/direita` = 2/3, `Olho esquerdo/direito` = 5/6). The dataset's naming is **image-side**, not anatomical (UB-29: "Olho esquerdo" holds the smaller x in 99.9% of 4225 frontal rows), so a flip moves the structure across the midline while the label stays put. With `flip_prob=0.5` the training set therefore contained **both** "eye on the image-left = class 5" and "eye on the image-right = class 5": the label stops being a function of the image, capping those four classes near chance and depressing every reported mIoU. No exception, no warning — the canonical left/right failure mode of medical segmentation. Compounds with UB-27/UB-29 (which corrupt the same classes in *profile* frames) and acts additionally on frontals, which those defects leave untouched. It also **invalidates the §5.5.1(b) argument** that flip augmentation rules out a model-side lateral bias: flip was a *cause* of lateral confusion, not a control against it. Measured on real frontal S1/R11104 (facial midline x=122.5): all four lateral classes cross the midline (eye-left 37.9→217.1, eye-right 141.4→113.6), the "class 5 = smaller x" convention holds before and fails after, and the label histogram is identical before/after — i.e. no remap existed. | FIXED@831c04d — `LateralAwareHorizontalFlip` overrides `apply_to_mask` to mirror **and** permute the pairs, so flip and relabel are **atomic** (albumentations calls it only when the transform fires; an independently-sampled second transform would desynchronise half the time). Pairs come from `lateral_index_pairs(region_names)`, derived from the ordered `config.regions` (R5) by the same tokens `generate_boxes_polygons._LATERAL_PAIRS` uses, with the two pinned to agree by test; an unpaired lateral class raises (R4). `region_names` is a **required** argument — a "no pairs" default would silently reinstate the defect. Six tests in `test_augmentation.py`; the headline one proven red against plain `A.HorizontalFlip` and green after. Reported run **deliberately not retrained**; disclosed, not retroactively corrected. |
| UB-31 | Blocker | `run.sh:main()` (STEP 0 before STEP 1), `run.bat:132-160` | **Bootstrap ordering inverted.** The entry points ran data extraction *before* environment setup, but `codes.extract_data._generate_annotations()` imports `codes.generate_boxes_polygons`, which does `import pandas` at module level (`generate_boxes_polygons.py:4`), while pandas is installed only by `codes.setup` (STEP 1). Any environment not already provisioned therefore died with `ModuleNotFoundError: No module named 'pandas'` before setup ever ran — a fresh clone could never bootstrap itself. `SetupManager.run()` already ordered this correctly (install at its step 4, extract at its step 7), and the README's own flow diagram documented setup-first, so the shell scripts contradicted both. Reported from a real `./run.sh` transcript. | FIXED (working tree) — setup block moved ahead of extraction in `run.sh`/`run.bat`, banners renumbered STEP 1 setup → STEP 2 extraction → STEP 3 pipeline; extraction stays (idempotent: it confirms the pass setup itself made). `test_entrypoint_bootstrap.py` pins the order in both scripts, comment-stripped so prose cannot satisfy it. |
| UB-32 | Blocker | `run.sh:29` (`uv venv`), `run.sh:48` (`python -m venv`) | **venv lifecycle destroyed the environment.** `uv venv --python 3.11 .venv` ran unconditionally against an existing `.venv`: with a terminal attached uv **prompts and replaces** it (observed — the user answered yes and every installed dependency, pandas included, was deleted); with no terminal it **hard-errors**, which `set -e` turns into an aborted run. Either way `./run.sh` could not be run twice. Line 48 then built a *second* venv over the top with stdlib `python -m venv` — proven by the resulting `pyvenv.cfg` (`command = .../.venv/bin/python3.11 -m venv .../.venv`) — which contradicted the uv-only flow of §3.1 and, by re-adding pip each run, silently masked UB-33. | FIXED (working tree) — `uv venv --python 3.11 --allow-existing .venv` (verified: exit 0, no prompt, marker package survives), the stdlib `-m venv` line deleted, and `PYTHON_CMD` pinned to `.venv/bin/python` so no stage can run against system Python. `test_entrypoint_bootstrap.py` executes run.sh's real venv line twice against a marker and demands survival. |
| UB-33 | Blocker | `codes/setup.py:check_pip()`, `upgrade_pip()` | **Setup gated on a tool its own installer deletes.** Since T3.5/UB-20b the installer is `uv pip sync`, which enforces the lockfile *exactly* and therefore uninstalls `pip` and `setuptools` (neither is in the lock — observed: `Uninstalled 2 packages: pip==26.2.1, setuptools==79.0.1`). `check_pip()` was a hard gate, so the **second** `./run.sh` invocation always failed with `❌ ERROR: pip is not available` on the very venv the first had just provisioned correctly. Latent while UB-32's stdlib `python -m venv` re-added pip every run; fixing UB-32 unmasked it immediately. `upgrade_pip()` compounded it by downloading a pip that `uv pip sync` deleted seconds later, every run. | FIXED (working tree) — `check_pip` → `check_installer`, a hard gate (R4) on `uv`, the tool actually required; pip reported as optional environment detail. Dead `upgrade_pip()` and its call removed. Two tests force pip-absent/uv-absent and pin pass/fail; proven by three consecutive green `./run.sh` runs on a pip-less venv. |
| UB-34 | Major | `run.sh` (run-id block) vs `main_pipeline.py` `--resume` | **`--resume` did not own the shell's run id.** `run.sh` minted `RUN_TIMESTAMP=$(date …)` unconditionally and exported it as `UBENCH_RUN_ID`, but Python's precedence is `--resume > UBENCH_RUN_ID > fresh`. So `./run.sh --resume <id>` split the run across two directories: the shell wrote `console.log`/`setup.log`/`extract.log` into a **fresh orphan** `logs/<new-ts>`, while Python wrote `pipeline.log`, metrics and `run_metadata.json` into `logs/<id>` — and the closing banner pointed at the orphan (`Full console log: logs/<new-ts>/pipeline.log`, a file that never exists there). Observed directly: `logs/2026-09-03_20-49-35/` and `logs/2026-09-03_21-21-05/` each contain only the three shell logs, from two `--resume` invocations of run `2026-08-30_00-07-15`. UB-14 fixed one-run-one-identity only for the non-resume case. | FIXED (working tree) — `resolve_run_id()` parses `--resume <id>` and `--resume=<id>` out of the script's own argv and reuses it as `RUN_TIMESTAMP`, so shell and Python agree on one identity in resumed runs too. Four tests execute the extracted shell function and pin both flag forms, precedence among other flags, and the fresh-timestamp default. |
| UB-35 | Major | `codes/logger.py:_TeeStream._write_timestamped`, `run.sh` (`tee`) | **Progress bars are written to the log files, one line per refresh.** `_write_timestamped` buffers until a `\n`, then unconditionally flushes any residual partial line and clears the buffer. tqdm renders in place with `\r` and never emits `\n` until the bar closes, so *every refresh* is appended to the log. Measured on run `2026-08-30_00-07-15`: `pipeline.log` = **227 MB** and `console.log` = **227 MB** (the latter via run.sh's own `tee`, outside Python's control) for a single run; `logs/` totals 1.2 GB. This is not cosmetic — it materially contributed to the disk reaching 98–100% (see UB-25), and it made post-mortem diagnosis require `dd` into a 227 MB file to find the last progress line. | OPEN — a fix must keep *some* progress trace (the last logged iteration is what identified where the segfault hit) rather than dropping `\r` writes entirely, and must cover run.sh's `tee` as well as the Python tee. Suggest throttling in-place updates to one log write per N seconds. |
| UB-36 | Major | `unified_training.py:save_checkpoint` + best-model save | **Checkpoints were not crash-safe.** `torch.save` wrote straight to the final name and nothing was flushed before older epochs were pruned, so a power cut mid-write left a truncated newest file, which `_find_latest_checkpoint` then chose and `--resume` failed on. | FIXED (T5.6) — `utils.atomic_torch_save`: temp file, fsync, `os.replace`, directory fsync, all before the prune. `test_crash_safety.py` kills a save halfway and resumes from the previous epoch. |
| UB-37 | Major | `unified_training.py:train`, `save_metrics` | **Training duration restarted at every resume.** An interrupted fold reported only its last session, and resuming a run overwrote every finished fold's `training_duration_minutes` with about 0. | FIXED (T5.6) — `elapsed_seconds` is accumulated in the checkpoint; older checkpoints without it report `null`, not a partial figure (R10). |
| UB-38 | Method | `hardware_detector.py`, `unified_training.py:_build_scaler`, `main_pipeline.py` | **One experiment could not be split across machines fairly.** Batch size and AMP followed the GPU found (6 GB: 8/6/6; 24 GB: 32/24/20 with AMP), and folds could not be selected. | FIXED (T5.6) — `UBENCH_BATCH_SIZES`, `UBENCH_AMP=0` and `--folds` (requires `--skip-benchmark`); all recorded in `run_metadata.json`. Protocol: `docs/retraining_guide.md`. |
| UB-39 | Minor | `unified_data.py:_read_all_metadata` | **The documented quick probe failed on the real corpus.** Rows are grouped by subject and S1 has 724, so `LIMIT_SAMPLES=20` kept one subject and leave-subjects-out CV raised. Invisible on the 4-frames-per-subject fixture. | FIXED (T5.6) — `SAMPLES_PER_SUBJECT=N` keeps N rows of every subject; `LIMIT_SAMPLES` is unchanged. |
| UB-40 | Blocker | `hardware_detector.py:get_cuda_env_vars` | **A forced allocator option crashed training.** `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64` (128 from 8 GB up) was written on every GPU run, over any value the user exported. On the GTX 1660 Ti (driver 620.85.02, torch 2.5.1+cu121) the process died with SIGSEGV in `DeviceCachingAllocator::malloc` during the first backward pass, with no traceback. Replaying one short epoch of fold 1: U-Net crashed 2/2 at 64 and 1/1 at 128, TransUNet 1/1 at 64, Swin-UNet++ 0/1. With PyTorch's default allocator all three passed (U-Net 2/2, the others 1/1; training peaks 3737/3496/1985 MB). Why run `2026-07-25_10-55-17` did not hit it is unknown. | FIXED — the pipeline no longer sets the option, and an exported value is left alone. Two tests in `test_hardware_cpu.py` pin that on CPU; the crash itself needs a GPU to reproduce. Confirmed on the 1660 Ti by `SAMPLES_PER_SUBJECT=8 ./run.sh --epochs 1` (run `2026-12-24_23-13-54`): 15/15 trainings, benchmark with 3 rows, exit 0. The fixed-batch VRAM probe reads the same with and without the option. |
| UB-41 | Major | `run.sh:resolve_run_id` | **`run.sh` ignored an exported `UBENCH_RUN_ID`** and replaced it with a timestamp, although Python's precedence is `--resume > UBENCH_RUN_ID > fresh` (UB-34 fixed only the first step). `export UBENCH_RUN_ID=corrected-1; ./run.sh`, as `docs/retraining_guide.md` §4 instructs, therefore created a timestamped run that `--resume corrected-1` could not find. | FIXED for `run.sh` — three tests in `test_entrypoint_bootstrap.py` execute the shell function. `run.bat` still always uses a timestamp, and also ignores `--resume` for its own log folder: OPEN, no Windows box. |
| UB-42 | Method | `unified_data.py:create_segmentation_mask` | **The forehead erased eye and eyebrow labels.** Regions were painted in class order, so `Testa` (class 9) went last and won every overlap. In some frames the dataset's own forehead points reach down to eye level: of the 8003 masks, 503 lost more than 10% of their eye and eyebrow area (100 lost more than half, 90 of them in S3), 247 lost at least one annotated eye or eyebrow completely and 31 had none left. | FIXED — jaw outline and forehead are painted first; class indices are unchanged. Regenerated masks: 721 changed, every changed pixel went from forehead to eyebrow, eye, nose, lips or mouth, all 24054 annotated eyes and eyebrows are present, and the images are byte-identical. `PREPROCESS_VERSION` is now 3, so data with the old masks is refused until `--force-preprocess`. `test_mask_paint_order.py`. The forehead polygon itself is still too large in those frames (it comes from the dataset). |

---

## 6. Non-Negotiable Engineering Rules

**R1 — Verify empirically.** Every "X works / X is fixed" claim must be backed by a command you ran in this session and its observed output. If execution is impossible, prefix the claim with `UNVERIFIED:`.

**R2 — Test first.** For every ledger item: failing test (red) → minimal fix (green) → refactor → keep the test. A fix without a regression test is not accepted.

**R3 — Minimal, surgical diffs.** Fix the defect; do not reformat files, rename unrelated symbols, or "improve while you're there." Most P0 fixes are < 15 lines.

**R4 — No silent failure paths.** Never widen a `try/except`, add a `.get(key, default)`, or insert a fallback to make an error disappear. Prefer hard lookups that raise, explicit boundary validation, and non-zero exit codes. This codebase is a case study in how defaults and swallowed exceptions convert bugs into lies.

**R5 — One source of truth per contract.** Filenames, config keys, model identifiers: define once, import everywhere. The registry name (`unet`, `transunet`, `swin_unet_plus_plus`) is the canonical `model_key` for **all** file I/O and dict keys; display names ("Swin-UNet++") are for plots and prose only.

**R6 — Conventional commits, one ledger item per commit/PR.** `fix(benchmark): unify checkpoint filename contract (UB-02)`. Update the ledger Status in the same commit.

**R7 — Style & typing.** Python ≥3.10; type hints on all new/modified signatures; `ruff check` clean (config in `pyproject.toml`); Google-style docstrings describing *actual* behavior; absolute imports rooted at `codes.` (after UB-21); no relative imports; no `sys.path` hacks in new code.

**R8 — Security & safety defaults.** `torch.load(..., weights_only=True)` for all weight/checkpoint loading. Validate archive member names in `extract_data.py` before extraction (defense-in-depth). Never execute code from data files.

**R9 — Documentation follows code.** Any behavior change updates README/docstrings/this file in the same PR. Docs must never describe behavior the code does not implement — that is precisely how this repo got here.

**R10 — Honest AI collaboration.** Do not fabricate benchmark numbers, invent training runs, or extrapolate metrics. Truncated runs (`NUM_EPOCHS=1`) produce smoke artifacts, never "results."

---

## 7. Testing Doctrine

### 7.1 Layout & conventions

```
conftest.py                     # root: collect_ignore_glob for legacy ad-hoc debug scripts (removal in T2.6)
codes/tests/
├── __init__.py
├── conftest.py                 # synthetic_dataset fixture (§7.2), collect_ignore_glob, seeding
├── test_pipeline_smoke.py      # E2E gate — THE definition of "the repo works"
├── test_hardware_cpu.py        # UB-23: CPU profile behind UBENCH_ALLOW_CPU=1 opt-in; UB-40: allocator left alone
├── test_filenames.py           # UB-02: train↔benchmark path round-trip
├── test_splits.py              # UB-03/04: fold-count guard, subject exclusivity
├── test_preprocess_offsets.py  # UB-08: border-bbox mask alignment
├── test_mask_paint_order.py    # UB-42: forehead painted before the features it can cover
├── test_failure_honesty.py     # UB-07: injected failure → exit 1, error log, --fail-fast
├── test_resume.py              # UB-06: two-phase --resume, history continues, outputs/latest
├── test_run_identity.py        # UB-13/14: --epochs honored, UBENCH_RUN_ID reuse, precedence
├── test_batch_size_keys.py     # UB-05: hard lookup, per-tier values
├── test_config.py              # UB-12: schema-validated single config; wired-key behavior (T3.1)
├── test_timing.py              # UB-09: warm-up arithmetic, CUDA-sync gating, validate() drops timing
├── test_metrics.py             # UB-11: hard IoU/Dice == hand-computed, absent-class exclusion, one shared authority
└── test_models_forward.py      # T3.2: every model (2,1,256,256)→(2,10,256,256); stem-sum; train-step; gated pretrained-load proof
```

Pytest runner; all tests CPU-only and green in < ~5 min total; `NUM_WORKERS=0` inside tests; seeds fixed in `conftest.py`. Tests are committed (`.gitignore` fix in T0.2). The smoke test runs `codes/main_pipeline.py` as a subprocess with `UBENCH_ALLOW_CPU=1` so hardware detection succeeds on CPU-only machines (UB-23).

### 7.2 Synthetic-dataset fixture (build exactly this)

Session-scoped fixture fabricating a miniature but *structurally faithful* dataset in `tmp_path`, so the full pipeline runs in seconds without the real LFS data:

- **Subjects:** `S1…S5`, 4 frames each → 20 samples (5 groups ⇒ `K_FOLDS=2` splits cleanly; enables subject-exclusivity assertions).
- **Frames:** `data/S{n}/R{n}00{i}.tiff`, 64×64 `uint16`, values in `[29315, 31315]` (→ 20–40 °C via `(raw/100) − 273.15`); filenames must satisfy `get_tiff_path`'s digit extraction (`R{digits}.tiff`).
- **Polygons:** `data/S{n}_polygonal_masks.json` keyed by bare sample id (`"R10001"`; loader prefixes to `S1/R10001`). Region keys must match `Config.REGION_NAMES[1:]` **exactly** (Portuguese: e.g. `"Nariz"`, `"Olho esquerdo"`, `"Testa"`). Two or three small rectangles per frame suffice.
- **BBoxes:** `data/S{n}_bounding_boxes.csv` with `ID,min_x,min_y,max_x,max_y`. **At least one bbox with `min_x = 3`** (closer to the border than the 10 px padding) — the UB-08 tripwire.
- Fixture yields the dataset root; tests `monkeypatch.chdir` there and point `Config` paths at it.

### 7.3 The smoke test (the merge gate)

```python
def test_full_pipeline_smoke(synthetic_dataset, monkeypatch):
    monkeypatch.setenv("LIMIT_SAMPLES", "20")
    monkeypatch.setenv("NUM_EPOCHS", "1")
    monkeypatch.setenv("K_FOLDS", "2")
    monkeypatch.setenv("NUM_WORKERS", "0")
    rc = run_pipeline_subprocess(models=["unet", "transunet", "swin"])
    assert rc == 0
    df = read_latest("outputs/*/benchmark_comparison.csv")
    assert set(df["Model"]) == {"U-Net", "TransUNet", "Swin-UNet++"}   # guards UB-01/02/03/05/07
```

Write it **before** Phase 1, watch it fail for the right reason (UB-01's FileNotFoundError), and let it go green only as the P0 fixes land. It runs in CI forever after.

### 7.4 CI (GitHub Actions, CPU-only)

```yaml
# .github/workflows/ci.yml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install uv
      - run: uv pip sync requirements/requirements.cpu.lock --torch-backend=cpu --system
      - run: ruff check codes/
      - run: pytest codes/tests -x -q
```

---

## 8. ML & Benchmark Methodology Standards

A benchmark that is *reproducible but methodologically unfair* is worse than none — it launders noise into conclusions.

**M1 — Splits.** Subject-level grouping is mandatory (frames of one person are near-duplicates). Keep `GroupKFold(groups=dataset)`; guard `n_splits = min(K_FOLDS, n_groups)` with a loud warning; error if `n_groups < 2`; rename the concept in docs to *leave-subjects-out CV*. **Shipped (T2.4):** `config.test_subjects` (default empty, opt-in; `TEST_SUBJECTS` env override) are excluded from all CV folds via `load_split_metadata` and evaluated separately; each of the K fold-models is scored on the held-out set and reported as mean ± std (no model is *selected* on test — nothing to select on). Fold metrics select, test metrics headline; never tune on test subjects. An absent test-subject id, or a holdout leaving <2 CV subjects, is a hard error.

**M2 — Metrics.** One definition per metric, shared by trainer and benchmark, via `torchmetrics` on **argmax**: `JaccardIndex(average='none')` + hard `Dice/F1`, macro-averaged excluding absent classes; background reported separately. "Loss" everywhere = the training criterion (CE+Dice). Persist per-class values; aggregate across folds as mean ± std.

**M3 — Timing.** GPU latency = `torch.cuda.synchronize()` before and after; discard ≥5 warm-up batches; report mean ± std per image with batch size, dtype, GPU, torch version attached. Never compare peak VRAM across models at different batch sizes — fixed probe batch size or bytes/sample.

**M4 — Fairness.** Per-family recipes, fully disclosed — CNN: Adam/AdamW 1e-4 + plateau; Transformers: **AdamW** (wd ≈ 0.05) + linear warmup (~5% steps) + cosine, grad-clip 1.0. Select best checkpoint by **val mIoU** (the headline metric). Equal epoch/step budget per model, disclosed.

**M5 — Pretraining policy.** ViT-B from scratch on ~1.8k images is known-degenerate. Prefer pretrained encoders — TransUNet via `timm` R50+ViT-B/16; Swin via `timm`/MONAI (`SwinUNETR`) — adapting 1-channel input by **summing pretrained RGB stem kernels**. Do not re-implement attention that timm/MONAI already provide correctly (UB-17 shows why). From-scratch variants stay only if the study is explicitly scoped as small-data-from-scratch.

**M6 — Reproducibility.** Single `seed_everything` owner; DataLoaders get `generator=torch.Generator().manual_seed(seed)` + `worker_init_fn` seeding numpy/random per worker; one owner for `cudnn.benchmark` (hardware profile), documented determinism trade-off. Lockfile (`uv lock` / `pip-compile`): CPU lock for CI, CUDA lock for training. Each run dir logs git SHA + dirty flag, lockfile hash, torch/CUDA versions, GPU name, effective config dump.

**M7 — Thermal-domain preprocessing.** Config switch `normalization: {per_image_minmax | fixed_range}` with `fixed_range: [20.0, 40.0] °C` recommended (preserves absolute temperature — the modality's core signal, which `get_stats_info` itself reports). Replace `np.vectorize` with `(raw.astype(np.float32) / 100.0) - 273.15`. Replace `RandomBrightnessContrast` with physically plausible additive offset (±0.5 °C sensor drift) + Gaussian noise; keep flip/affine (migrate deprecated `ShiftScaleRotate` → `A.Affine` per pinned version).

**M8 — Statistical claims.** "Outperforms" requires mean ± std across folds on held-out test subjects **and** a paired Wilcoxon signed-rank across folds (report p). Otherwise: "comparable within noise." The report generator computes this, not prose.

**M9 — Honest reporting.** Every table/plot states dataset+split protocol, #params, pretraining status, budget, batch size, hardware, torch version. Smoke artifacts are labeled and never mixed into `benchmark_comparison.csv` history.

---

## 9. Phased Task Plan (execution order, acceptance criteria)

Strict order inside each phase; 0→1→2 sequential, 3 may interleave after 1. One ledger item per PR (R6). **AC = acceptance criterion demonstrated by a run.**

### Phase 0 — Safety net (before touching any bug)

- [x] **T0.1** `codes/tests/` skeleton + synthetic fixture (§7.2) + smoke test (§7.3) as a *failing* test. AC met: smoke test fails with UB-01's FileNotFoundError, tracked as `xfail(strict=True)` so the suite stays green.
- [x] **T0.2** Un-ignore `codes/tests/*` and `CLAUDE.md`; add `codes/__init__.py`, `codes/tests/__init__.py`; CI workflow (§7.4) + `pyproject.toml` with ruff config. AC: suite green; smoke test `xfail(strict=True)` enforcing the current frontier defect.

### Phase 1 — Make `./run.sh` work (P0)

- [x] **T1.1 (UB-01)** Pipeline invokes `preprocess_all_data()` when `metadata.csv` absent; `--force-preprocess`; README gains the step. AC met: smoke trains all 3 models × 2 folds to epoch 1 on the synthetic fixture; frontier advanced to UB-02.
- [x] **T1.2 (UB-02)** `codes/naming.py` → `checkpoint_path(output_dir, model_key, fold, kind)`; trainer and benchmark import it; benchmark receives `model_key` alongside display name. AC met: `test_filenames.py` green; smoke passes with all 3 models in the CSV; xfail marker removed.
- [x] **T1.3 (UB-05)** Canonical registry keys in `hardware_detector`; replace `.get(k, 8)` with `[k]`. AC met: `test_batch_size_keys.py` green — simulated 6 GB tier yields `swin_unet_plus_plus=6`, <5.5 GB tier 3, per-tier key parity with the model registry enforced; smoke exercises the hard lookup on the CPU profile.
- [x] **T1.4 (UB-03/04)** `effective_k = min(K, n_groups)` + warning; error if `<2`; README rewritten to leave-subjects-out; impossible example output deleted (verified already absent). AC met: `test_splits.py` green — 2–3 subjects → runs with reduced K + warning; 1 subject → clear actionable error; no subject in both train and val of any fold; end-to-end 3-subject pipeline run completes at effective K=3.
- [x] **T1.5 (UB-08)** Clamped origin computed once; `crop_to_bbox` returns `(img, origin)`; mask offset uses it. AC met: `test_preprocess_offsets.py` — red on unfixed code (border-bbox centroid 28 px off: (89.5, 89.0) vs (61.5, 89.0)), green after; control bbox (min_x=10) aligned before and after.
- [x] **T1.6 (UB-07)** Failure registry + end-of-run summary; non-zero exit on any failure; `--fail-fast`; `Pipeline()` moved inside `main()`'s try. AC met: `test_failure_honesty.py` — injected failure → exit 1 + failure summary naming model+fold + `error_log_*.txt`; `--fail-fast` aborts before fold 2; constructor crash reaches the error-log writer; smoke asserts rc==0 and no failure summary.
- [x] **T1.7 (UB-06)** `--resume <run_id>` reuses dirs/checkpoints; `outputs/latest` symlink. AC met: `test_resume.py` — epoch-1 run + `--resume` at `NUM_EPOCHS=2` continues to metric history length 2 in both folds' metrics JSON, no second run dir, `outputs/latest` resolves to the run; unknown run id fails actionably (deterministic epoch-boundary variant satisfies the kill-after-epoch-1 AC). En route: `validate()` now returns plain floats — numpy scalars broke the checkpoint's `weights_only=True` load.
- [x] **T1.8 (UB-13/14)** `--epochs default=None`; `run.sh` exports `UBENCH_RUN_ID`, Python reuses it. AC met: `test_run_identity.py` — `UBENCH_RUN_ID=fixed-test-id` names the run dirs with no timestamped dir minted, `--resume` precedence over the env id verified, `--epochs 2` honored e2e with `NUM_EPOCHS` unset, `apply_epochs_override(100)` exports the exact value the old guard dropped; real `./run.sh` invocation produced a single `logs/<ts>` (Session 5 transcript).

### Phase 2 — Trustworthy numbers (P1)

- [x] **T2.1 (UB-09)** Remove per-epoch timing from `validate()`; benchmark adds warm-up discard. AC met: `test_timing.py` — warm-up arithmetic at n_batches∈{1,3,20} via the `timed_inference` helper, `synchronize()` called exactly twice on a CUDA device and zero on CPU (lightweight fakes, no GPU), `validate()` returns a 3-tuple with no `inference_times`; benchmark report/console disclose warm-up count + batch/dtype/device (M9); full suite 52 green, smoke green.
- [x] **T2.2 (UB-11)** Shared `codes/metrics.py` (M2) used by both; benchmark loss = `CombinedLoss`. AC met: `test_metrics.py` — hard IoU/Dice equal hand-computed values on a crafted logits/target pair, class absent from the target excluded from the macro, background reported separately, trainer and benchmark resolve the same `SegmentationMetrics`, accumulation batch-invariant. Derived from `torchmetrics.ConfusionMatrix` (pinned 1.9.0 has no Dice class). Numbers move soft→hard by design; smoke asserts structure and stays green.
- [x] **T2.3 (UB-10)** Separate memory probe at fixed batch size. AC met: `probe_peak_memory` runs one inference forward on a synthetic `(4,1,H,W)` batch shared by all models (`reset_peak_memory_stats`→forward→`max_memory_allocated`); `test_memory.py` — fixed batch regardless of the model's training batch, correct synthetic shape, CPU→`None`/"n/a (CPU)" (no fabricated 0, R10), monkeypatched CUDA calls stats once each; report/CSV column "VRAM @ batch=4 (fixed, inference)"; report/plots guard the all-NaN CPU case.
- [x] **T2.4 (M1)** `test_subjects` excluded from CV; benchmark evaluates test set; per-fold-on-test reporting documented. AC met: `test_test_subjects.py` — two-directional exclusivity (no fold sees a test subject; held-out loader is exactly the test subjects), <2-CV-subject holdout raises, absent id raises, empty default unchanged; smoke reserves S5 and asserts CV+TEST columns; report has CV and TEST sections. Default empty (opt-in); `TEST_SUBJECTS` env override; each fold-model scored on the held-out set, mean ± std, none selected on test.
- [x] **T2.5 (UB-20a/M6)** Seeded `generator` + `worker_init_fn`; cudnn ownership; run-metadata JSON per run. AC met: `test_determinism.py` — direct unit test of `seed_worker` (deterministic per worker id, distinct across ids — the guarantee a 0-worker test can't give), a `NUM_WORKERS=2` spawn test showing the stream is reproducible with an explicit seeded generator and fragile without, the real loader factory wires `generator`+`seed_worker`, and `collect_run_metadata` records provenance. Single cuDNN owner via a `deterministic` config flag (default true; `hardware_detector` no longer touches cuDNN). `run_metadata.json` per run (git SHA/dirty, torch/CUDA, GPU, seed, deterministic, effective config; lockfile hash TODO@T3.5). Modern torch already auto-seeds a worker's numpy from the base seed, so the *seeded generator* — not merely `seed_worker` — is what pins the stream independent of global RNG.
- [x] **T2.6 (UB-15/22, +UB-24/UB-25)** Delete dead code & scratch scripts; wire-or-delete `inference_comparison.py`; fix grid; min==max → zeros. AC met across four atomic commits: UB-22 (delete `inference_comparison.py` + 5 inspection/scratch scripts + 7 gitignored NaN-debug tests + both `collect_ignore_glob`), UB-15 (`calculate_iou`/`train_iou_metric`/`load_shared_data` removed; `normalize_thermal(min==max)→zeros` with `test_utils.py`; `visualize_predictions` grid sized to fit all panels), UB-24 (`_create_output_dirs` no top-level subdirs; smoke asserts none), UB-25 (`_CHECKPOINT_KEEP_LAST=1`; `test_resume` re-verified). ruff + grep prove no dangling references; `verify_regex` deleted (its regex is covered by the pipeline/smoke).

### Phase 3 — Credible science (P2)

- [x] **T3.1 (UB-12)** One config: delete root `config.yaml`; pydantic schema over `codes/config.yaml` (fail on unknown keys); wire scheduler/optimizer/`class_weights` or delete keys. AC met: `test_config.py` — unknown key & wrong type raise, shipped file validates, `batch_sizes` now rejected; each wired key changes the constructed trainer (scheduler patience/factor, optimizer betas/wd, loss ce/dice); `class_weights` `null`→None / `"balanced"`→inverse train-fold freq / list; unsupported optimizer/scheduler name hard-raises (R4). Numbers-unchanged proven by a deterministic loss-trajectory diff (branch == main, 12 decimals). Augmentation deferred to T3.4 (not wired); `hardware_detector` stays the batch/device owner. `pydantic>=2` added.
- [x] **T3.2 (UB-16/17, M5)** Pretrained encoders via timm; 1-channel stem adaptation; register `swin_pretrained` (SwinV2-tiny) + `transunet_pretrained` (R50+ViT-B/16). AC met: `test_models_forward.py` — every registered key `(2,1,256,256)→(2,10,256,256)` offline; param counts logged (unet ≪ swin_pretrained ≪ transunet_pretrained ≈ 99M); stem-sum unit test; single optimizer step per new key through `UnifiedTrainer`; batch-size parity forces the new keys in every tier. Network-gated proof (run locally, `UBENCH_ALLOW_DOWNLOADS=1`) verifies the adapted 1-ch stem == the hub's RGB stem summed for both models. MONAI `SwinUNETR` dropped (its pretrained checkpoints are 3D-medical — a 2D instance would be random-init, defeating M5); timm-only. From-scratch trio retained; canonical trio smoke unchanged (new keys opt-in via `--models`).
- [x] **T3.3 (UB-18, M4)** Per-family optimizer/scheduler recipes from config; selection by val mIoU. AC met: `test_recipes.py` — `resolve_recipe` (unmapped→global, unknown family raises), shipped config assigns unet→adam/plateau & transformers→adamw/warmup_cosine, warmup arithmetic {2,3,1000} with the degenerate guard, AdamW+SequentialLR constructible, the **scheduler-cadence contract** (plateau gets the metric per-epoch; warmup_cosine steps per-batch with no arg — the silent-LR-corruption guard), selection picks the mIoU-best epoch when loss disagrees, resume recipe-mismatch hard-errors. CNN/unet proven bit-identical (deterministic mini-trajectory, branch == main); grad-clip is recipe-declared; effective recipe recorded in `run_metadata.json` (M9). Note: `--models` argparse `choices` still lists only the 3 base keys (T3.2 gap — pretrained keys are trainable programmatically but CLI-rejected).
- [x] **T3.4 (UB-19, M7)** Normalization switch + physical augmentation + vectorized conversion. AC met: `test_preprocessing.py`/`test_augmentation.py` — both normalization modes (fixed_range preserves absolute temp, per_image_minmax doesn't); **design (i)** load-time normalization (`.npy` store Celsius) with a `preprocess_manifest.json` version guard (missing/stale → hard error, R4); the honest replacement for the impossible bit-identical proof — per-image min-max does **not** commute with resize (~0.02, the disclosed change) while fixed_range does; physical additive augmentation (drift+noise in Celsius, mask untouched by intensity, same-seed reproducible via `A.Compose(seed=)`, no `RandomBrightnessContrast`); vectorized raw→°C ≥100× on 640×480. Single normalization/augmentation authorities (R5); mode+range recorded in `run_metadata` (M9). Includes UB-26 (registry-derived `--models`).
- [x] **T3.5 (UB-20b)** Lockfiles (`uv`); `setup.py` installs from the lock (drops `--no-deps`/system-Python), backend-aware CUDA index; `run_metadata.json` records the lock hash. AC met: deps single-sourced in `pyproject.toml` `[project]`; committed `requirements.cpu.lock` (`uv pip compile --python-version 3.10 --torch-backend=cpu`, pinned to the requires-python floor so it installs across 3.10–3.13); fresh `uv venv` + `uv pip sync … --torch-backend=cpu` → **smoke green** on Python 3.13, and the full suite green in a lock-synced **3.11** venv mirroring CI (both pasted); `setup.py` CPU install proven end-to-end (backend auto-detect → cu121 correctly blocked on 3.13; `UBENCH_TORCH_BACKEND=cpu` → real `uv pip sync`); `lockfile_hash` == `sha256sum` of the lock. CUDA lock generated on the GPU box and committed; albumentations pin `<2.0` retained.
- [x] **T3.6 (UB-21)** Absolute imports + `__init__.py`; models runnable as `python -m codes.<model>` self-test. AC met: all 5 `python -m codes.<model>` print `(2,10,256,256)` offline with no ImportError; `sys.path` hacks + `try/except` dual-import fallbacks removed; entry points (run.sh/run.bat/test-harness) run `-m codes.<module>`; `test_all_models_registered` pins the 5-key set; full suite + smoke green (pure refactor).
- [x] **T3.7 (R9)** README reconciled to code (protocol, config table, quickstart incl. preprocessing, hardware notes). AC met: the stale top-half (Python-version, lock install, quickstart `uv` step, result trees, expected output, exec-flow preprocessing stage, troubleshooting) reconciled; the already-correct model/config tables left untouched (R3). Fresh-venv `uv pip sync requirements/requirements.cpu.lock --torch-backend=cpu` + `pytest test_pipeline_smoke` + `python -m codes.transunet` all run green this session; grep proves no `python codes/*.py` bare invocations or deleted-module refs remain. **Closes Phase 3.**

### Phase 4 — Enhancements (post-green only)

- [ ] **T4.1 (M8)** Wilcoxon paired test in report generator. — [ ] **T4.2** TensorBoard logging. — [ ] **T4.3** `pyproject.toml` packaging + `ubench train|benchmark` entry points. — [ ] **T4.4** Modern AMP (`torch.amp.GradScaler('cuda')`, bf16 on Ampere+). — [ ] **T4.5** ONNX export + deployment-latency table. — [ ] **T4.6** mypy in CI.

### Phase 5 — Post-run corrections (defects found by analysing the results, not the code)

Opened after the reported run `2026-07-25_10-55-17`. These defects were invisible to the 26-item audit
because none is detectable by reading a file in isolation — UB-27 needed the *data*'s column layout,
UB-28 needed a *second* measurement to compare against, and UB-30 needed the **interaction** between an
augmentation and a labelling convention established in a different module. The run's artifacts are
**frozen**: nothing here regenerates masks or retrains (186.9 h), so the dissertation reports the
defects rather than hiding them behind a corrected re-run.

UB-27, UB-29 and UB-30 all corrupt the **same four lateral classes**, by different mechanisms and on
different halves of the corpus (the first two in profile frames, the third in every frame it augments).
Any explanation of the lateral asymmetry in Chapter 5 must name all three, and must not use flip
augmentation as evidence *against* a lateral artifact.

- [x] **T5.1 (UB-27)** Resolve the landmark scheme per image. AC met: `test_landmark_mapping.py` — a raw CSV with a real 73-column header and a 43-filled row resolves to the 43-point scheme (was: header-derived, always 73), an unknown count raises instead of falling back to 73 (R4), and a frontal-only file is unchanged. Ten `S*_polygonal_masks.json` verified byte-identical to the pre-change baseline — the reported run stays reproducible.
- [x] **T5.4 (UB-29)** Resolve the *visible facial side* of a profile frame from geometry, so the lateral pair never shares an index range. AC met: `data/scripts/a13_landmark_side_evidence.py` establishes the dataset's image-side naming (99.9% of 4225 frontal rows) and validates the rule with two orthogonal, monotonic, mutually-agreeing signals; `test_landmark_mapping.py` pins both facing directions, the never-share-coordinates invariant, the skipped-and-counted contract and the systemic-rate guard. Full corpus: 4105 profiles now carry exactly one lateral side (1957/2148), 4147 frontals unchanged, 82 rows skipped with reasons. Frozen JSONs untouched (generation ran in a tempdir; mtime unchanged).
- [x] **T5.2 (UB-28)** Isolate the VRAM probe from other resident models. AC met: `test_memory.py` sweeps a resident baseline of 0/400/1024 MB and demands a constant answer; on the real GPU `data/scripts/a10_vram_isolated_probe.py` shows isolated ×3 bit-identical (555.86 / 591.65 / 300.61 MB), isolated↔cumulative drift ≤0.12 MB (was 325.5) and ≤0.88 MB under 300 MB of unrelated ballast. Corrected ordering **inverts** the run's: Swin-UNet++ < U-Net < TransUNet.
- [x] **T5.5 (UB-30)** Permute the lateral class pair on every horizontal flip, so the label follows the pixels across the midline. AC met: verified on real frontal `S1/R11104` (midline x=122.5) that all four lateral classes cross it while the label histogram stays identical — no remap existed; `LateralAwareHorizontalFlip` makes mirror+permute **atomic** in `apply_to_mask`; six tests in `test_augmentation.py`, the headline one proven red against plain `A.HorizontalFlip` (eye-left x=53.5, eye-right x=9.5, midline 32.0) and green after; pairs derived from `config.regions` and pinned to agree with `generate_boxes_polygons._LATERAL_PAIRS`; unpaired lateral class raises (R4). Reported run not retrained — disclosed in the dissertation.
- [x] **T5.6 (UB-36/37/38/39)** Make a long run survive power cuts and allow splitting it across machines. AC met: `test_crash_safety.py` and `test_split_run.py` red before, green after; on the real corpus (CPU, 6 images per subject) a `kill -9` during training resumed from the last checkpoint. Not verified on a GPU.
- [ ] **T5.3** Re-measurement scripts feeding the dissertation (`data/scripts/a09`–`a12`): per-subject metrics on the epoch-99 (final-epoch) checkpoints for n=10 statistics, full-corpus mask-defect census, isolated VRAM, and the Chapter-5 figures. AC: each writes a CSV/JSON under `data/outputs/` that the dissertation cites by name.

---

## 10. Verification Gates & Definition of Done

**Session Entry Protocol:** every session begins by verifying the predecessor's claimed end-state from the working tree — run the tests it claims green, check the ledger rows it claims flipped, confirm the key files it claims exist — before any new work. A failed check halts the session: report the gap, do not build on the unverified base, and do not "quickly fix" it in passing. This exists because trusting reports over trees is how drift starts.

**Per task:** its new test passes; full `pytest codes/tests -x -q` green; `ruff check codes/` clean; ledger row → `FIXED@<sha>`; docs updated if behavior changed; diff reviewed for scope creep (R3).

**Per phase:** smoke test green; phase-specific integration criteria demonstrated with a pasted run transcript (commands + output tail) in the PR description.

**Project DoD:** fresh clone → `./run.sh` → 3-model `benchmark_comparison.csv` with zero manual steps; CI green; every README claim executable; benchmark reports test-subject metrics with cross-fold variance and disclosed budgets (M9).

---

## 11. Anti-Patterns — Forbidden Actions

Do **not**: mark tasks done without an executed passing test (R1); weaken or delete a failing test to go green; widen exception handling or add dict-defaults to silence errors (R4); derive storage filenames from display strings (UB-02's root cause); edit the dead root `config.yaml` expecting behavior change, or re-introduce a second config file (UB-12); run full-scale training in dev/CI; commit `data/`, `outputs/`, `logs/`, weights, or lockfile-violating deps; reformat files wholesale; fabricate, extrapolate, or embellish metrics/runs (R10); leave README describing unimplemented behavior (R9); hand-roll attention mechanisms timm/MONAI already provide (M5); compare VRAM/latency across unequal batch sizes or without synchronize+warm-up (M3); tune anything on test subjects (M1).

---

## 12. Quick Command Reference

```bash
# Dev loop
source .venv/bin/activate
ruff check codes/ && pytest codes/tests -x -q                    # gate
SAMPLES_PER_SUBJECT=4 NUM_EPOCHS=1 K_FOLDS=2 NUM_WORKERS=0 \
  python -m codes.main_pipeline --models unet --skip-benchmark   # fast pipeline probe
pytest codes/tests/test_pipeline_smoke.py -x -q                  # E2E gate

# Focused verifications
python - <<'PY'                                                  # filename contract (UB-02, post-T1.2)
from pathlib import Path
from codes.naming import checkpoint_path
print(checkpoint_path(Path("outputs/run"), "swin_unet_plus_plus", fold=1, kind="best"))
PY
python -m codes.transunet                                        # import sanity (UB-21, post-T3.6)

# Hygiene
git status --porcelain | grep -E 'data/|outputs/|logs/|\.pth' && echo "DO NOT COMMIT" || echo "clean"
```

*This is a living document (R9): when reality and this file disagree, fix the code or fix the file — in the same PR.*
