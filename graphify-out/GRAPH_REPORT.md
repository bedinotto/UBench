# Graph Report - UBench  (2026-08-29)

## Corpus Check
- 127 files · ~198,234 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1781 nodes · 2840 edges · 135 communities (114 shown, 21 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 94 edges (avg confidence: 0.65)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9ab0a7a4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Thermal Augmentation & Lateral Flip
- Landmark Mask Derivation
- Checkpoint Naming Authority
- Phase 5 Post-Run Defects
- Model Registry & Pretrained Stems
- CI & Reproducibility Commits
- Fixed-Batch VRAM Probe
- Environment Setup & CUDA Install
- Swin-UNet++ Architecture
- Pipeline Orchestrator Entry
- Segmentation Metric Authority
- Hardware Detection & Scaling
- Pipeline Class Lifecycle
- Benchmark & Data Loading
- Optimizer & Scheduler Schema
- Preprocess Manifest Guard
- TransUNet Encoder & Attention
- Console Tee Logger
- Model Benchmark Runner
- Reported Run Results
- Synchronized Inference Timing
- Combined Loss Configuration
- Crop Origin & Multi-Dataset Loading
- Phase 2 Trustworthy Numbers
- Held-Out Test Subjects
- Run Provenance & Commits
- Config Loading & Validation
- Normalization & Determinism Tests
- Data Extraction & Annotations
- Mask Offset Regression Tests
- Landmark Scheme Census Script
- Metric Consistency Fix
- Typed Config Schema
- Leave-Subjects-Out Split Tests
- Phase 3 Credible Science
- Training Config Keys & Env
- Run Identity & Epochs Tests
- Synthetic Fixture & Validate
- Phase 0-1 Safety Net
- Failure Honesty Tests
- Engineering Rules & Batch Keys
- Dice & Combined Loss
- Thermal Stats & Visualization
- Per-Subject Wilcoxon Script
- Qualitative Figures Script
- Fold-Count Guard
- Run Identity Defects
- U-Net Decoder Blocks
- Batch-Size Key Tests
- Pretrained Decoder Blocks
- Latency Measurement Script
- Config Drift Consolidation
- Mask Alignment Defect
- Per-Family Recipe Resolution
- Thermal Dataset Loading
- CLAUDE.md Governance Sections
- Filename Contract Defect
- Hardware Profile Sizing
- Offline Preprocessing Script
- Virtualenv & uv Detection
- Normalization Commutativity Tests
- Resume Tests
- Mask Defect Census Script
- Thermal Preprocessing Standard
- Load-Time Normalization
- Pytest Fixtures
- Distance Stratification Script
- U-Net Architecture
- Shell Entry Point
- Pretraining Policy Defects
- End-to-End Smoke Gate
- Pareto Frontier Script
- Warmup-Cosine Split Tests
- Output Directory Validation
- Landmark Side Evidence Script
- Model CLI Choices
- LIMIT_SAMPLES Override
- Convergence Figures Script
- Epochs Override Helper
- Analysis Scripts README
- Hardware Detect Entry
- Error Log Artifact
- Fail-Fast Flag
- Hardware Profile Artifact
- Thermal Normalization Helper
- Latest Run Symlink
- Legacy Min-Max Normalization
- Pipeline Log Artifact
- UBench Project Root
- Model Registration Decorator
- Legacy Requirements File
- Running SHA Record
- Real-data validation checklist (GPU box)
- Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener
- Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener
- Session 13 — T3.5 (UB-20b): lockfiles + reproducible install
- ModelBenchmark
- write_preprocess_manifest
- Session 2 — T1.2 (UB-02): unify the checkpoint filename contract — the smoke-goes-green session
- Session 10 — T3.2 (UB-16/17, M5): pretrained encoders via timm/MONAI
- Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU
- Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing
- Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing
- Session 15 — T3.7 (R9): README end-to-end reconciliation — closes Phase 3
- graphify reference: extra exports and benchmark
- Session 1 — Ledger reconciliation + CPU/dependency enablers + T1.1 (UB-01)
- Session 3 — T1.3 (UB-05) + T1.4 (UB-03/04): batch-size contract & fold-count guard
- Session 4 — T1.5 (UB-08) + T1.6 (UB-07): mask-offset clamp & failure honesty
- Session 5 — T1.7 (UB-06) + T1.8 (UB-13/14): resume & run-identity — Phase-1 closeout
- Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects
- Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects
- Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep
- Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep
- Session 10 — T3.2 (UB-16/17, M5): pretrained encoders — timm route
- Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU
- Session 13 — T3.5 (UB-20b): lockfiles + reproducible install
- Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener)
- .__init__
- Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener)
- SegmentationMetrics
- Session 0 — Build the safety net (Phase 0 of CLAUDE.md)
- graphify reference: query, path, explain
- .__init__
- Scripts de análise da dissertação
- _NoisyDataset
- graphify reference: add a URL and watch a folder
- graphify reference: commit hook and native CLAUDE.md integration
- graphify reference: incremental update and cluster-only
- graphify reference: GitHub clone and cross-repo merge
- graphify reference: transcribe video and audio
- graphify
- extraction-spec.md

## God Nodes (most connected - your core abstractions)
1. `Config` - 34 edges
2. `UnifiedTrainer` - 33 edges
3. `OptimizerConfig` - 28 edges
4. `SchedulerConfig` - 28 edges
5. `RecipesConfig` - 23 edges
6. `SetupManager` - 22 edges
7. `SegmentationMetrics` - 21 edges
8. `Pipeline` - 19 edges
9. `checkpoint_path()` - 18 edges
10. `MultiDirectoryDataLoader` - 18 edges

## Surprising Connections (you probably didn't know these)
- `benchmark_report.txt (reported run)` ----> `M9 — Honest reporting`  [EXTRACTED]
  logs/2026-07-25_10-55-17/benchmark_report.txt → CLAUDE.md
- `Phase 5 — Post-run corrections` ----> `frozen run artifacts`  [EXTRACTED]
  CLAUDE.md → data/scripts/README.md
- `data/scripts/_common.py` ----> `UB-02 — checkpoint filename contract mismatch`  [EXTRACTED]
  data/scripts/README.md → CLAUDE.md
- `recipes.model_families` ----> `resolve_recipe`  [EXTRACTED]
  codes/config.yaml → CLAUDE.md
- `probe_vram()` --calls--> `probe_peak_memory()`  [EXTRACTED]
  data/scripts/a07_fig_pareto_frontier.py → codes/benchmark_models.py

## Import Cycles
- None detected.

## Communities (135 total, 21 thin omitted)

### Community 0 - "Thermal Augmentation & Lateral Flip"
Cohesion: 0.07
Nodes (44): build_thermal_transform(), lateral_index_pairs(), LateralAwareHorizontalFlip, ndarray, Physically-plausible thermal augmentation (T3.4/M7).  Applied in **Celsius**, be, Build the training augmentation pipeline from an ``AugmentationConfig``.      Si, Additive per-image sensor drift + per-pixel Gaussian noise, in °C.      Sensor d, Class-index pairs whose semantics swap under a horizontal flip.      Derived fro (+36 more)

### Community 1 - "Landmark Mask Derivation"
Cohesion: 0.08
Nodes (47): _count_filled_landmarks(), _declared_landmark_columns(), _drop_occluded_side(), generate_all(), generate_bounding_boxes(), generate_polygonal_masks(), Return *mapping* without the lateral regions on the occluded side.      The occl, Count the ``x{i}`` landmark columns a CSV *declares* in its header. (+39 more)

### Community 2 - "Checkpoint Naming Authority"
Cohesion: 0.07
Nodes (33): checkpoint_path(), epoch_checkpoint_glob(), Path, Single authority for checkpoint file naming (UB-02, R5).  Registry keys (``unet`, Reject anything that is not a lowercase snake_case registry key.      Display na, Return the canonical checkpoint path for (model_key, fold, kind).      Args:, Glob pattern matching every epoch checkpoint of one (key, fold) series.      Use, _validate_model_key() (+25 more)

### Community 3 - "Phase 5 Post-Run Defects"
Cohesion: 0.06
Nodes (47): commit 831c04d, commit 9376336, commit 9712d2c, LANDMARK_MAPPINGS_43, LateralAwareHorizontalFlip, M8 — Statistical claims, Phase 4 — Enhancements, Phase 5 — Post-run corrections (+39 more)

### Community 4 - "Model Registry & Pretrained Stems"
Cohesion: 0.12
Nodes (24): create_model(), Module, Instantiate a model by name, Tensor, Shared 1-channel stem adaptation for pretrained (RGB) encoders (M5).  Pretrained, Resolve the pretrained flag shared by the pretrained encoders (M5).      An expl, Sum a pretrained conv's 3 RGB input-channel kernels into 1 channel.      Args:, resolve_pretrained() (+16 more)

### Community 5 - "CI & Reproducibility Commits"
Cohesion: 0.12
Nodes (17): commit 0d12ca1, commit 1800abf, commit 3b5d69e, commit 5991f60, R2 — Test first, T2.6 — dead code and scratch sweep, T3.6 — absolute imports, UB-15 — dead code (+9 more)

### Community 6 - "Fixed-Batch VRAM Probe"
Cohesion: 0.12
Nodes (26): probe_peak_memory(), Inference VRAM (MB) for one forward on a FIXED synthetic batch.      Two compara, _patch_cuda(), MonkeyPatch, Fixed-batch, isolation-safe VRAM probe tests (UB-10 T2.3; UB-28 T5.2).  Two dist, On CPU there is nothing to measure: return None, render 'n/a (CPU)'., The forward sees a synthetic (FIXED_BATCH, 1, H, W) tensor., The probe batch comes from its own argument, not the model's training batch. (+18 more)

### Community 7 - "Environment Setup & CUDA Install"
Cohesion: 0.10
Nodes (15): Verify Git LFS is installed and large files are downloaded, Detect the CUDA driver version using nvidia-smi.         Returns a version tuple, Manages cross-platform setup and dependency installation, Return True if the ``uv`` resolver is available on PATH., Resolve the torch wheel backend: 'cpu' (default) or a CUDA tag.          Honors, Check CUDA availability using a subprocess.          Using a subprocess (rather, Confirm torch imports in the target interpreter (CPU path).          The CPU ins, Create required directory structure (+7 more)

### Community 8 - "Swin-UNet++ Architecture"
Cohesion: 0.09
Nodes (17): NestedConvBlock, PatchEmbed, PatchMerging, Thermal Facial Region Detection System - Swin-UNet++ ===========================, Patch Merging Layer for downsampling, Image to Patch Embedding, Nested convolution block for dense skip connections, Swin-UNet++ architecture with nested dense skip connections (+9 more)

### Community 9 - "Pipeline Orchestrator Entry"
Cohesion: 0.12
Nodes (24): _git(), main(), _model_choices(), Path, Main Training Pipeline Orchestrator =================================== Manages, Persist *text* to a timestamped error log and return its path.      Single autho, Map a CLI --models value (registry key or short alias) to a registry key., All valid --models values: every registered model key + short aliases. (+16 more)

### Community 10 - "Segmentation Metric Authority"
Cohesion: 0.13
Nodes (19): compute_segmentation_metrics(), Tensor, Segmentation metric authority (UB-11, T2.2).  One definition per metric, shared, One-shot metrics for a single ``(logits, target)`` pair.      Convenience wrappe, Accumulate one batch.          Args:             logits_or_preds: either raw log, _logits_from_argmax(), Tensor, Metric authority tests (UB-11, T2.2).  One definition of IoU and Dice, shared by (+11 more)

### Community 11 - "Hardware Detection & Scaling"
Cohesion: 0.08
Nodes (24): detect_and_optimize(), HardwareDetector, HardwareProfile, Hardware Detection and Optimization Module =====================================, Convert to dictionary, Detect and validate hardware capabilities, Detect hardware and create profile, Build a CPU-only profile (explicit opt-in via UBENCH_ALLOW_CPU=1).          For (+16 more)

### Community 12 - "Pipeline Class Lifecycle"
Cohesion: 0.16
Nodes (10): Pipeline, Main training pipeline orchestrator, Run offline preprocessing when its outputs are missing (UB-01, T1.1).          T, Create DataLoaders for a single model + fold (lazy, on-demand).          Uses ``, Shut down DataLoader workers and free GPU memory between runs., Train a dynamic model from the registry on a specific fold, Train all selected models sequentially over all folds, Execute the complete pipeline (+2 more)

### Community 13 - "Benchmark & Data Loading"
Cohesion: 0.18
Nodes (12): Config, load_test_metadata(), DataFrame, Initialize and validate paths                  Args:             output_dir: Ove, Validate required data paths exist, Create the run's output/log roots only.          The ``models``/``plots``/``pred, Read every processed metadata row (test subjects included).      Applies the ``L, Return the configured held-out test subjects, validated against the data.      H (+4 more)

### Community 14 - "Optimizer & Scheduler Schema"
Cohesion: 0.19
Nodes (20): OptimizerConfig, LR scheduler recipe (``scheduler:`` section or a per-family override).      ``na, Optimizer recipe (``optimizer:`` section or a per-family override).      ``name`, SchedulerConfig, _cfg(), Per-family recipes + scheduler cadence (T3.3, UB-18, M4).  Covers recipe resolut, Records every step() call and its args; stands in for the real scheduler., Build a trainer, swap in a spy scheduler, run one epoch, return the spy. (+12 more)

### Community 15 - "Preprocess Manifest Guard"
Cohesion: 0.18
Nodes (14): Thermal normalization + processed-data manifest guard (T3.4, UB-19, M7).  Design, test_apply_normalization_unknown_mode_raises(), test_fixed_range_commutes_with_resize(), test_fixed_range_linear_mapping_and_clip(), test_fixed_range_preserves_absolute_temperature(), test_raw_to_celsius_at_least_100x_faster_than_vectorize(), test_raw_to_celsius_matches_scalar(), Convert a single raw thermal sensor value to degrees Celsius.      Defined at mo (+6 more)

### Community 16 - "TransUNet Encoder & Attention"
Cohesion: 0.11
Nodes (13): CNNEncoder, MLP, MultiHeadAttention, Thermal Facial Region Detection System - TransUNet =============================, CNN encoder for feature extraction (ResNet-50 style), Multi-head self-attention mechanism, TransUNet: Transformer-CNN Hybrid Architecture, MLP block for transformer (+5 more)

### Community 17 - "Console Tee Logger"
Cohesion: 0.13
Nodes (11): Console Logger (Tee) ==================== Redirects sys.stdout and sys.stderr so, Intercepts sys.stdout and sys.stderr and mirrors them to a log file.      Parame, Start a TeeLogger by reading the log directory from the     ``UBENCH_LOG_DIR`` e, A file-like object that writes to two streams simultaneously.     One stream is, Prefix every complete line with a timestamp., start_from_env(), TeeLogger, _TeeStream (+3 more)

### Community 18 - "Model Benchmark Runner"
Cohesion: 0.17
Nodes (16): evaluate_accuracy(), _format_vram(), DataLoader, Module, Path, Comprehensive Model Benchmarking Suite ====================================== Co, Render a VRAM figure, or 'n/a (CPU)' when it was not measured., Accuracy of one model on one loader via the shared authority (UB-11/R5).      Re (+8 more)

### Community 19 - "Reported Run Results"
Cohesion: 0.15
Nodes (20): UBENCH_PRETRAINED, Swin-UNet++ reported results, TransUNet reported results, U-Net reported results, recipes.model_families, config recipes section, codes/pretrained_stem.py, codes/swin_pretrained.py (+12 more)

### Community 20 - "Synchronized Inference Timing"
Cohesion: 0.14
Nodes (13): _fake_loader(), _FakeImages, _FakeModel, MonkeyPatch, Timing honesty tests (UB-09, T2.1).  Two guarantees:  * ``benchmark_models.timed, CPU device → synchronize() is never called (nothing to synchronize)., Stands in for a batch tensor; ``.to(cuda)`` is a no-op (no GPU needed)., Callable model that counts forward passes; ``eval()`` returns self. (+5 more)

### Community 21 - "Combined Loss Configuration"
Cohesion: 0.22
Nodes (9): LossConfig, Combined Cross-Entropy + Dice loss (``loss:`` section).      ``class_weights`` c, _make_trainer(), Build a UnifiedTrainer on CPU with a lightweight stand-in config.      Exercises, test_loss_weights_wired(), test_optimizer_keys_wired(), test_scheduler_keys_wired(), test_unsupported_optimizer_raises() (+1 more)

### Community 22 - "Crop Origin & Multi-Dataset Loading"
Cohesion: 0.12
Nodes (13): crop_to_bbox reports the origin it actually used — clamped, never     negative —, test_crop_to_bbox_returns_clamped_origin(), MultiDirectoryDataLoader, ndarray, Data loader that automatically discovers and loads from multiple dataset directo, Discover all Sx directories in data folder                  Returns:, Load annotations for a specific dataset directory                  Args:, Load annotations from all discovered dataset directories (+5 more)

### Community 23 - "Phase 2 Trustworthy Numbers"
Cohesion: 0.12
Nodes (22): commit 3bbe8df, M1 — Splits, M3 — Timing, R10 — Honest AI collaboration, T2.1 — honest timing, T2.3 — fixed-batch VRAM probe, T2.4 — held-out test subjects, UB-09 — unsynced per-epoch inference timing (+14 more)

### Community 24 - "Held-Out Test Subjects"
Cohesion: 0.17
Nodes (19): _cfg(), Held-out test-subject tests (M1, T2.4).  Subjects listed in ``config.test_subjec, A test subject not present in the data is a hard error, not a silent no-op., With no test subjects: full CV pool, empty test set, no test loader., Fabricate data/processed/metadata.csv for the given subjects., No fold's train or val split may contain a held-out test subject., The test loader contains exactly the configured test subjects, nothing else., Reserving subjects that leave <2 in the CV pool raises the >=2 guard. (+11 more)

### Community 25 - "Run Provenance & Commits"
Cohesion: 0.23
Nodes (12): commit 01244fa, commit 11b64d5, commit 5a5b4b8, tree 885fc55 (codes/), UB-06 — auto-resume dead across restarts, docs/phase1_realdata_checklist.md, frozen run artifacts, held-out test subjects (+4 more)

### Community 26 - "Config Loading & Validation"
Cohesion: 0.11
Nodes (30): load_config(), Top-level config document (the whole of ``codes/config.yaml``)., Load and validate ``codes/config.yaml`` into a :class:`RootConfig`.      Args:, RootConfig, Path, UB-12 (T3.1): the single validated config authority.  ``codes/config.yaml`` is l, A non-'balanced' string for class_weights fails schema validation., Write ``data`` as a config.yaml under ``tmp_path`` and return its path. (+22 more)

### Community 27 - "Normalization & Determinism Tests"
Cohesion: 0.19
Nodes (14): _cfg_with_metadata(), Reproducibility tests (UB-20a, M6, T2.5).  Two seeded runs must produce identica, create_single_fold_loader sets a seeded generator and seed_worker (no iteration), seed_worker gives the same seed for a given worker id, different across ids., A per-loader seeded generator makes the 2-worker stream reproducible     regardl, _stream(), test_explicit_generator_makes_stream_global_rng_independent(), test_real_loaders_carry_generator_and_worker_init() (+6 more)

### Community 28 - "Data Extraction & Annotations"
Cohesion: 0.18
Nodes (18): check_data_status(), _discover_zip_files(), extract_all_data(), _extract_zip(), _generate_annotations(), _is_data_already_extracted(), _is_lfs_pointer(), _process_extracted_contents() (+10 more)

### Community 29 - "Mask Offset Regression Tests"
Cohesion: 0.17
Nodes (18): _assert_aligned(), _centroid(), _expected_mask(), offset_dataset(), MonkeyPatch, ndarray, Path, UB-08: polygon/mask offsets must use the *clamped* crop origin.  ``crop_to_bbox` (+10 more)

### Community 30 - "Landmark Scheme Census Script"
Cohesion: 0.15
Nodes (19): main(), A1 — Conta imagens no caminho de 43 vs 73 marcos faciais (landmarks).  Bug do ra, build_model(), classify_landmarks(), _ensure_models_registered(), landmark_files(), landmark_xy_columns(), load_fold_model() (+11 more)

### Community 31 - "Metric Consistency Fix"
Cohesion: 0.15
Nodes (17): commit 3260638, CombinedLoss, M2 — Metrics, SegmentationMetrics, T2.2 — one metric authority, UB-11 — inconsistent metric definitions, UnifiedTrainer, benchmark_comparison.csv (+9 more)

### Community 32 - "Typed Config Schema"
Cohesion: 0.17
Nodes (14): BaseModel, FamilyRecipe, ModelConfig, PathsConfig, PreprocessingConfig, Typed schema for the single UBench config (``codes/config.yaml``).  UB-12 (T3.1), Per-family optimizer/scheduler override (``recipes.families.<name>``).      A ``, Thermal-domain preprocessing (``preprocessing:`` section, T3.4/M7).      ``norma (+6 more)

### Community 33 - "Leave-Subjects-Out Split Tests"
Cohesion: 0.15
Nodes (19): _metadata_frame(), DataFrame, UB-03/UB-04: fold-count guard with leave-subjects-out semantics.  ``GroupKFold(g, Tiny stand-in for metadata.csv: sample_id + dataset columns only., 3 subjects, K=5 → effective_k == 3, loud warning naming both., 2 subjects, K=5 → effective_k == 2 (the minimum viable CV)., 1 subject → clear leave-subjects-out error, not sklearn's., K <= n_groups → requested K unchanged, no warning emitted. (+11 more)

### Community 34 - "Phase 3 Credible Science"
Cohesion: 0.14
Nodes (15): M4 — Fairness, R3 — Minimal, surgical diffs, R9 — Documentation follows code, T3.1 — one validated config, T3.3 — per-family recipes, T3.7 — README reconciliation, UB-18 — unfair identical hyperparameters, commit b74ef7d (+7 more)

### Community 35 - "Training Config Keys & Env"
Cohesion: 0.20
Nodes (10): NUM_EPOCHS, TEST_SUBJECTS, UBENCH_DETERMINISTIC, training.deterministic, training.num_epochs, training.random_seed, training.test_subjects, config training section (+2 more)

### Community 36 - "Run Identity & Epochs Tests"
Cohesion: 0.06
Nodes (46): apply_epochs_override(), Export ``--epochs`` to the ``NUM_EPOCHS`` env var Config reads (UB-13).      Exp, _error_logs_in_run_dir(), Path, UB-07: training failures must be recorded, reported, and fatal.  Before T1.6, th, error_log_*.txt inside the run's own log dir, parsed from the banner     so erro, Injected per-model failure → exit 1 + named summary + error log.      Without ``, --fail-fast: the first failure aborts the run — no later folds. (+38 more)

### Community 37 - "Synthetic Fixture & Validate"
Cohesion: 0.15
Nodes (10): test_single_train_step(), Dataset, 4 tiny (1, 8, 8) frames with integer masks in ``[0, num_classes)``., validate() returns exactly (loss, mIoU, dice) and holds no timing state., test_validate_emits_no_timing(), _TinyDataset, Unified training pipeline for all models     Ensures consistent training, valida, Advance a per-batch scheduler (warmup_cosine) after an optimizer step. (+2 more)

### Community 38 - "Phase 0-1 Safety Net"
Cohesion: 0.22
Nodes (9): Phase 0 — Safety net, Phase 1 — Make ./run.sh work (P0), T0.1 — tests skeleton + synthetic fixture + smoke test, T0.2 — un-ignore tests, add __init__, CI + ruff, T1.5 — clamped crop origin, T1.7 — resume, UB-08 — unclamped polygon offset shifts masks, commit cc890de (+1 more)

### Community 39 - "Failure Honesty Tests"
Cohesion: 0.05
Nodes (37): 1. Data Verification Checklist, 1. Major Updates Implemented, 1. What Happens Automatically, 2. Code changes details, 2. Common Issues & Troubleshooting, 2. Execution Flow Diagram, 3. Benefits, 3. Multi-Dataset Combination Details (+29 more)

### Community 40 - "Engineering Rules & Batch Keys"
Cohesion: 0.11
Nodes (20): commit 74e1b43, CLAUDE.md §6 Non-Negotiable Engineering Rules, R4 — No silent failure paths, T1.3 — canonical batch-size keys, T1.6 — failure honesty, UB-05 — batch-size key mismatch, UB-07 — failures swallowed, UB-23 — hardware detector exits on CPU (+12 more)

### Community 41 - "Dice & Combined Loss"
Cohesion: 0.16
Nodes (9): _balanced_weights_from_loader(), CombinedLoss, DiceLoss, Module, Tensor, Unified Training Module ======================= Consistent training loops, loss, Inverse-frequency class weights counted from the training masks.      ``weight[c, Dice Loss for segmentation.      NOTE: softmax on fp16 logits overflows (exp of (+1 more)

### Community 42 - "Thermal Stats & Visualization"
Cohesion: 0.21
Nodes (8): ndarray, Visualize predicted regions, Print a formatted report of thermal statistics for all regions, Inference class for detecting facial regions in thermal images, Normalize via the single shared authority (R5/T3.4).          Routes to :func:`c, Predict facial regions in a thermal image          Args:             thermal_ima, Calculate statistics information for each region using original thermal data in, ThermalFaceDetector

### Community 43 - "Per-Subject Wilcoxon Script"
Cohesion: 0.19
Nodes (12): main(), A2 — Reinstrumenta latência de inferência com lote fixo (batch=4).  Bugs do rasc, evaluate_subject(), main(), DataFrame, A3 — Avaliação por sujeito (n=10) + teste pareado de Wilcoxon.  Bugs do rascunho, Score one subject's images with one fold-model.      Returns the subject-level a, main() (+4 more)

### Community 44 - "Qualitative Figures Script"
Cohesion: 0.24
Nodes (12): auto_select(), build_candidate_table(), lateral_anomaly_figure(), load_sample(), main(), DataFrame, ndarray, Tensor (+4 more)

### Community 45 - "Fold-Count Guard"
Cohesion: 0.21
Nodes (12): commit 73967c8, MultiDirectoryDataLoader, T1.4 — fold-count guard, UB-03 — GroupKFold raises when subjects < K, UB-04 — split semantics contradict docs, codes/unified_data.py, create_single_fold_loader, create_test_loader (+4 more)

### Community 46 - "Run Identity Defects"
Cohesion: 0.10
Nodes (25): commit 03e6dbb, R8 — Security & safety defaults, T1.1 — auto preprocessing, T1.8 — run identity and --epochs, ThermalFaceDataset, UB-01 — preprocessing never invoked, UB-13 — --epochs 100 ignored, UB-14 — two timestamps per run (+17 more)

### Community 47 - "U-Net Decoder Blocks"
Cohesion: 0.24
Nodes (6): _DoubleConv, Tensor, Bilinear-upsample ×2, concatenate the encoder skip, then DoubleConv., ImageNet-pretrained SwinV2-tiny encoder + U-Net-style conv decoder., SwinV2UNet, _Up

### Community 48 - "Batch-Size Key Tests"
Cohesion: 0.23
Nodes (11): _profile(), UB-05: batch-size dicts keyed by canonical registry names, hard lookup.  The har, Simulate a hardware tier without any GPU present (pure Python)., Ledger reference value: the 6 GB (GTX 1660 Ti) tier gives Swin 6., Ledger reference value: the <5.5 GB tier gives Swin 3., Every tier's keys == the registered model keys (parity invariant)., The retired short key must raise, never silently default (R4)., test_batch_size_keys_match_registry() (+3 more)

### Community 49 - "Pretrained Decoder Blocks"
Cohesion: 0.23
Nodes (6): _DoubleConv, Tensor, Bilinear-upsample ×2 then DoubleConv (no skip — option (a))., ImageNet-pretrained R50+ViT-B/16 hybrid encoder + upsampling decoder., TransUNetPretrained, _UpConv

### Community 50 - "Latency Measurement Script"
Cohesion: 0.06
Nodes (32): 10. Verification Gates & Definition of Done, 11. Anti-Patterns — Forbidden Actions, 12. Quick Command Reference, 1. What this is, 2. Current state — READ FIRST, 3.1 Environment setup (always a venv — never system Python), 3.2 Entry points and flag forwarding, 3.3 Running stages directly (+24 more)

### Community 51 - "Config Drift Consolidation"
Cohesion: 0.25
Nodes (8): Config, config model section, config optimizer section, config paths section, config scheduler section, codes/config.yaml, codes/config_schema.py, resolve_recipe

### Community 52 - "Mask Alignment Defect"
Cohesion: 0.08
Nodes (24): For /graphify add and --watch, For /graphify query, For the commit hook and native CLAUDE.md integration, For --update and --cluster-only, /graphify, Honesty Rules, Interpreter guard for subcommands, Part A - Structural extraction for code files (+16 more)

### Community 53 - "Per-Family Recipe Resolution"
Cohesion: 0.21
Nodes (13): Per-family recipe assignments (``recipes:`` section, T3.3/UB-18/M4).      ``mode, Resolve the effective (optimizer, scheduler) recipe for a model (M4).      An un, RecipesConfig, resolve_recipe(), collect_run_metadata(), Collect per-run provenance (M6): git state, env, seed, and effective config., collect_run_metadata records git/env/seed/config provenance (M6)., test_run_metadata_has_provenance_keys() (+5 more)

### Community 54 - "Thermal Dataset Loading"
Cohesion: 0.22
Nodes (9): main(), A6 — Painéis de convergência (uma figura por arquitetura, 5 curvas de fold).  Nã, evaluate_subject_boundary(), main(), Tensor, A8 — HD95 e NSD (métricas de fronteira) — CORTÁVEL.  Não havia rascunho para est, to_onehot(), Resolve which outputs/<run_id> directory to analyze.      Defaults to outputs/la (+1 more)

### Community 55 - "CLAUDE.md Governance Sections"
Cohesion: 0.13
Nodes (13): CLAUDE.md §10 Verification Gates & Definition of Done, CLAUDE.md §11 Anti-Patterns, CLAUDE.md §3 Commands & Environment, CLAUDE.md §5 Known-Defect Ledger, CLAUDE.md §7 Testing Doctrine, CLAUDE.md §9 Phased Task Plan, R1 — Verify empirically, R6 — Conventional commits, one ledger item per commit/PR (+5 more)

### Community 56 - "Filename Contract Defect"
Cohesion: 0.16
Nodes (17): _code_only(), _patch_tools(), _positions(), UB-31: the shell entry points must bootstrap before they import.  Two defects, b, Force the presence/absence of pip and uv for the preflight gate., R4: the tool that *is* required must still be a hard gate., Strip comment lines so prose about a defect cannot satisfy a test., Return the offset of the first match of each pattern (-1 if absent). (+9 more)

### Community 57 - "Hardware Profile Sizing"
Cohesion: 0.15
Nodes (16): .github/workflows/ci.yml, commit 0cc7724, M6 — Reproducibility, R7 — Style & typing, T2.5 — determinism and run metadata, T3.5 — lockfiles, UB-20 — reproducibility and environment defects, UB-20a — determinism sub-item (+8 more)

### Community 58 - "Offline Preprocessing Script"
Cohesion: 0.31
Nodes (8): preprocess_all_data(), Offline Data Preprocessing Script ================================= Pre-computes, preprocess_mask(), preprocess_thermal_image(), ndarray, Utilities for Data Processing ============================= Shared functions for, Resize a thermal image to ``target_size`` (bilinear).      T3.4/design (i): norm, Resize mask image using nearest neighbor interpolation.

### Community 59 - "Virtualenv & uv Detection"
Cohesion: 0.25
Nodes (4): True when running inside a virtual environment (not system Python).          set, Return the lockfile Path for *backend*, generating the CUDA lock if         abse, Install the full environment from the generated lockfile via uv.          Reprod, CUDA torch wheels are published only for Python 3.8–3.12.          With 3.13+, p

### Community 60 - "Normalization Commutativity Tests"
Cohesion: 0.24
Nodes (9): Why design (i) moves per_image_minmax numbers: min/max change under resize., test_per_image_minmax_does_not_commute_with_resize(), Thermal utility tests (UB-15, T2.6)., A flat image (min == max) normalizes to zeros, not the raw values (UB-15)., A varying image is min-max scaled into [0, 1]., test_normalize_thermal_flat_image_returns_zeros(), test_normalize_thermal_scales_to_unit_range(), normalize_thermal() (+1 more)

### Community 61 - "Resume Tests"
Cohesion: 0.27
Nodes (11): confere_areas(), main(), media(), q4(), A14 — Exclusão das classes lateralizadas e correlação área--IoU.  Produz os dois, Confere AREA_CORPUS contra o artefato do pipeline, se ele existir.      Transcre, Média macro entre classes, na convenção da §4.7.1 (fundo sempre fora).      Em `, Arredonda a 4 casas, meio para cima, sem depender de binário. (+3 more)

### Community 62 - "Mask Defect Census Script"
Cohesion: 0.33
Nodes (9): build_bucket_index(), census_masks(), census_polygons(), main(), DataFrame, A11 — Censo completo do defeito de derivação de máscaras (UB-27).  A análise que, sample_id → bucket (43/73), deduplicado, para as imagens processadas.      Os CS, (a) pontos por região no JSON de polígonos, por grupo. (+1 more)

### Community 63 - "Thermal Preprocessing Standard"
Cohesion: 0.11
Nodes (20): commit 4a0d65c, commit 5f8e15b, commit 72c59f4, CLAUDE.md §8 ML & Benchmark Methodology Standards, M7 — Thermal-domain preprocessing, R5 — One source of truth per contract, T1.2 — naming.py checkpoint contract, T3.4 — thermal preprocessing and augmentation (+12 more)

### Community 64 - "Load-Time Normalization"
Cohesion: 0.13
Nodes (16): CLAUDE.md §4 Architecture, M9 — Honest reporting, apply_normalization, preprocessing.fixed_range_celsius, training.k_folds, preprocessing.normalization, config preprocessing section, codes/utils.py (+8 more)

### Community 65 - "Pytest Fixtures"
Cohesion: 0.28
Nodes (8): _build_subject(), Shared pytest fixtures for UBench test suite.  Key fixture: ``synthetic_dataset`, Session-scoped synthetic dataset root (see CLAUDE.md §7.2).      Layout::, Return 4-corner polygon [[x,y], ...] for a rectangle., Create all synthetic files for one subject S{subject_n}., _rect_polygon(), synthetic_dataset(), TempPathFactory

### Community 66 - "Distance Stratification Script"
Cohesion: 0.48
Nodes (6): main(), part_a_distance_stratification(), part_b_pixels_per_class(), part_c_spearman_bonus(), ndarray, A5 — Estratificação por distância + pixels por classe (+ bônus Spearman).  Não h

### Community 67 - "U-Net Architecture"
Cohesion: 0.20
Nodes (7): Decorator to register a model class, register_model(), DoubleConv, Thermal Facial Region Detection System - U-Net Model ===========================, Double convolution block for U-Net, U-Net architecture for semantic segmentation, UNet

### Community 68 - "Shell Entry Point"
Cohesion: 0.39
Nodes (7): main(), NO_ALBUMENTATIONS_UPDATE, run_extract(), run_pipeline(), run_setup(), run.sh script, UBENCH_RUN_ID

### Community 69 - "Pretraining Policy Defects"
Cohesion: 0.53
Nodes (6): M5 — Pretraining policy, T3.2 — pretrained encoders, UB-16 — ViT-B trained from scratch, UB-17 — defective Swin attention, commit faa9a2d, test_models_forward.py

### Community 70 - "End-to-End Smoke Gate"
Cohesion: 0.17
Nodes (11): ▲A — Reconcile "absolute imports" with "runnable via `-m`" BEFORE coding, ▲B — Model modules need a `__main__` self-test to satisfy the AC (they may not have one), ▲C — The try/except fallbacks: delete, don't "improve", ▲D — Registration-drop guard (the self-draft's audit, sharpened into a test), Docs, End-of-session report — same format, plus:, Session 14 — T3.6 (UB-21): package-clean imports, Standing guardrails (+3 more)

### Community 71 - "Pareto Frontier Script"
Cohesion: 0.33
Nodes (8): gpu_name(), load_final_miou(), load_latency(), main(), probe_vram(), A7 — Fronteira de compromisso (velocidade x mIoU x VRAM).  Não havia rascunho pa, Nome da GPU em que esta medição está sendo feita.      Lido do dispositivo, não, Peak VRAM per architecture at the fixed probe batch (UB-10, M3).      Uses fresh

### Community 72 - "Warmup-Cosine Split Tests"
Cohesion: 0.33
Nodes (5): test_warmup_cosine_split(), test_warmup_cosine_split_needs_two_steps(), Split total optimizer steps into ``(warmup_steps, cosine_steps)`` (M4).      Gua, Construct the LR scheduler from a resolved recipe.          Returns ``(scheduler, warmup_cosine_split()

### Community 73 - "Output Directory Validation"
Cohesion: 0.20
Nodes (9): Run comprehensive benchmark on all trained models, aggregating across all folds, create_test_loader(), DataLoader, Dataset, Unified PyTorch Dataset reading from offline preprocessed arrays, Create a DataLoader over exactly the held-out test subjects (M1).      Returns `, Explicitly shut down DataLoader worker processes and free OS resources.      On, shutdown_data_loaders() (+1 more)

### Community 74 - "Landmark Side Evidence Script"
Cohesion: 0.40
Nodes (5): _carregar(), main(), DataFrame, A13 — Evidência reproduzível da regra de lado visível do esquema de 43 marcos (U, Retorna (frontais, perfis) com centróides x já normalizados pela face.

### Community 95 - "Real-data validation checklist (GPU box)"
Cohesion: 0.18
Nodes (10): 0. Preconditions, 1. Fresh clone + data, 2. Environment (GPU path, §3.1), 3. Dry run (single model, 2 epochs), 4. Full run, 5. Resume drill (UB-06) — still open, 6. Expected artifacts, 7. Capture protocol (+2 more)

### Community 96 - "Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener"
Cohesion: 0.18
Nodes (10): End-of-session report — same format, plus:, Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10) + one-time phase-boundary digest, Step 1 — Commit 1 (chore): test-suite disk retention + UB-25, Step 2 — Commit 2: T2.1 / UB-09 — honest timing, Step 3 — Commit 3: T2.2 / UB-11 — one metric authority, Step 4 — Deliverable for the human: `docs/phase1_realdata_checklist.md` (+2 more)

### Community 97 - "Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener"
Cohesion: 0.18
Nodes (10): End-of-session report — same format, plus:, Session 6 (final) — T2.1 (UB-09) + T2.2 (UB-11): honest timing & one metric authority — Phase-2 opener, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10) + one-time phase-boundary digest, Step 1 — Commit 1 (chore): test-suite disk retention + UB-25, Step 2 — Commit 2: T2.1 / UB-09 — honest timing, Step 3 — Commit 3: T2.2 / UB-11 — one metric authority, Step 4 — Deliverable for the human: `docs/phase1_realdata_checklist.md` (+2 more)

### Community 98 - "Session 13 — T3.5 (UB-20b): lockfiles + reproducible install"
Cohesion: 0.18
Nodes (10): ▲A — Decide the dependency source of truth FIRST (this shapes every commit), ▲B/▲C — The torch dual-index reality (the draft under-specifies this), Docs, End-of-session report — same format, plus:, ▲ Resolve the albumentations pin decision (inherited from T3.4) — explicitly, in the lock, Session 13 — T3.5 (UB-20b): lockfiles + reproducible install, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10) (+2 more)

### Community 99 - "ModelBenchmark"
Cohesion: 0.29
Nodes (6): ModelBenchmark, DataFrame, Comprehensive benchmark for model comparison, Generate comparison visualizations and reports, Create comprehensive comparison plots, Generate detailed text report

### Community 100 - "write_preprocess_manifest"
Cohesion: 0.24
Nodes (9): Path, Processed-data schema manifest (T3.4/M7).  A standalone module (no dependency on, Load and validate the manifest next to ``metadata.csv`` (R4/M7).      Raises:, Write the schema manifest recording version + provenance.      ``normalization``, verify_preprocess_manifest(), write_preprocess_manifest(), test_manifest_current_version_ok(), test_manifest_missing_raises() (+1 more)

### Community 101 - "Session 2 — T1.2 (UB-02): unify the checkpoint filename contract — the smoke-goes-green session"
Cohesion: 0.20
Nodes (9): End-of-session report — same format, plus:, Session 2 — T1.2 (UB-02): unify the checkpoint filename contract — the smoke-goes-green session, Standing guardrails (new + repeated), Step 0 — Environment & gates baseline, Step 1 — RED: `codes/tests/test_filenames.py`, Step 2 — GREEN: `codes/naming.py` + wiring both sides, Step 3 — Marker removal is atomic with the fix, Step 4 — Docs & ledger (same commit or trailing docs commit) (+1 more)

### Community 102 - "Session 10 — T3.2 (UB-16/17, M5): pretrained encoders via timm/MONAI"
Cohesion: 0.20
Nodes (9): Context you must carry from Session 9, End-of-session report, Session 10 — T3.2 (UB-16/17, M5): pretrained encoders via timm/MONAI, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — the work (M5). Keep commits per-concern (R6)., Step 2 — the network/dependency reality (decide + encode) ▲, Step 3 — tests (red-first where practical) (+1 more)

### Community 103 - "Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU"
Cohesion: 0.20
Nodes (9): Docs, End-of-session report — same format, plus:, Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Suite budget + push & CI, Tests (red-first), The defect (UB-18) (+1 more)

### Community 104 - "Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing"
Cohesion: 0.20
Nodes (9): Docs — ledger UB-19 → `FIXED@<sha>`. §4.x + §8 M7 reconciled (normalization modes, physical augmentation, vectorized conversion). §2 frontier → T3.5 (UB-20b: lockfiles + `setup.py` venv/CUDA index). README preprocessing note + config table gains the normalization keys. Save this prompt (R9)., End-of-session report — same format, plus:, Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Suite budget + push & CI — measure (was 4:44). Push via the working method this session: `git checkout main && git merge --ff-only <branch> && git -c credential.helper='!gh auth git-credential' push https://github.com/bedinotto/UBench.git main` (gh token has repo scope; SSH remote does NOT work in the sandbox). Paste the `gh run list` conclusion., Tests (red-first) — both normalization modes; physical-augmentation properties; conversion equivalence + the ≥100× timing bound; smoke stays green (trio unchanged structurally, but now normalizes via the configured mode — assert the mode is recorded)., The defects (UB-19, verified in `utils.py`/`unified_data.py`) (+1 more)

### Community 105 - "Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing"
Cohesion: 0.20
Nodes (9): Commit 0 ▲ — `fix(cli)`: registry-derived model choices (UB-26), Commit 1 — normalization: pick the architecture first ▲A, Commit 2 — physical augmentation (units follow ▲A), Commit 3 — vectorized raw→°C (as drafted), End-of-session report — same format, plus:, Session 12 — T3.4 (UB-19, M7): thermal-domain preprocessing, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10) (+1 more)

### Community 106 - "Session 15 — T3.7 (R9): README end-to-end reconciliation — closes Phase 3"
Cohesion: 0.20
Nodes (9): AC — the real proof (R9), Already-correct — DO NOT rewrite (R3):, Docs / ledger / close-out, End-of-session report — same format, plus:, One meta-note for the human (not a task), Session 15 — T3.7 (R9): README end-to-end reconciliation — closes Phase 3, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10) (+1 more)

### Community 107 - "graphify reference: extra exports and benchmark"
Cohesion: 0.22
Nodes (8): graphify reference: extra exports and benchmark, Step 6b - Wiki (only if --wiki flag), Step 7 - Neo4j export (only if --neo4j or --neo4j-push flag), Step 7a - FalkorDB export (only if --falkordb or --falkordb-push flag), Step 7b - SVG export (only if --svg flag), Step 7c - GraphML export (only if --graphml flag), Step 7d - MCP server (only if --mcp flag), Step 8 - Token reduction benchmark (only if total_words > 5000)

### Community 108 - "Session 1 — Ledger reconciliation + CPU/dependency enablers + T1.1 (UB-01)"
Cohesion: 0.22
Nodes (8): End-of-session report — same format as Phase 0, plus:, Hard scope exclusions this session, Session 1 — Ledger reconciliation + CPU/dependency enablers + T1.1 (UB-01), Step 0 — Environment & branch, Step 1 — Commit 1 (docs only): make CLAUDE.md true again, Step 2 — Commit 2: UB-23 — real CPU mode; delete the test-only bypass, Step 3 — Commit 3: UB-20 (partial) — pin albumentations, Step 4 — Commit 4: T1.1 / UB-01 — wire preprocessing into the pipeline

### Community 109 - "Session 3 — T1.3 (UB-05) + T1.4 (UB-03/04): batch-size contract & fold-count guard"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 3 — T1.3 (UB-05) + T1.4 (UB-03/04): batch-size contract & fold-count guard, Standing guardrails, Step 0 — PREDECESSOR VERIFICATION GATE (mandatory, before any work), Step 1 — Commit 1: T1.3 / UB-05 — canonical batch-size keys, hard lookup, Step 2 — Commit 2: T1.4 / UB-03+UB-04 — fold-count guard & split-semantics docs, Step 3 — Docs commit (or fold into Step 2's): ledger flips, Session Entry Protocol added to §10, §2 "Current state" updated (partial-corpus crash resolved; remaining Phase-1 items: UB-08, UB-07, UB-06, UB-13/14)., Step 4 — Push & remote CI

### Community 110 - "Session 4 — T1.5 (UB-08) + T1.6 (UB-07): mask-offset clamp & failure honesty"
Cohesion: 0.22
Nodes (8): End-of-session report — same format:, Session 4 — T1.5 (UB-08) + T1.6 (UB-07): mask-offset clamp & failure honesty, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (mandatory, per CLAUDE.md §10), Step 1 — Commit 1: T1.5 / UB-08 — clamped crop origin, aligned mask offsets, Step 2 — Commit 2: T1.6 / UB-07 — failure registry, honest exit codes, Step 3 — Docs commit: ledger flips (UB-08, UB-07 → FIXED@<sha>); §2 current-state rewrite (remaining Phase-1: UB-06, UB-13/14); §3.2 run.sh warning note removed; commit this session's prompt file., Step 4 — Push & remote CI

### Community 111 - "Session 5 — T1.7 (UB-06) + T1.8 (UB-13/14): resume & run-identity — Phase-1 closeout"
Cohesion: 0.22
Nodes (8): End-of-session report — same format:, Session 5 — T1.7 (UB-06) + T1.8 (UB-13/14): resume & run-identity — Phase-1 closeout, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (mandatory, per CLAUDE.md §10), Step 1 — Commit 1: T1.7 / UB-06 — `--resume <run_id>` and `outputs/latest`, Step 2 — Commit 2: T1.8 / UB-13+UB-14 — epochs flag honored, one run id per run, Step 3 — Docs commit: ledger flips (UB-06, UB-13, UB-14); §2 rewritten to **Phase-1 complete** (all §9 Phase-1 boxes checked; remaining risk shifts to Phase-2 number-trust items UB-09/10/11); §3.2 "--epochs 100 ignored" note removed; §4.7 consequences paragraph updated (auto-resume works via --resume; single timestamp per run); commit this session's prompt file., Step 4 — Push & remote CI

### Community 112 - "Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — Commit 1: T2.3 / UB-10 — fixed-batch-size VRAM probe, Step 2 — Commit 2: T2.4 / M1 — held-out test subjects, CV vs TEST report, Step 3 — Docs, Step 4 — Suite budget + push & CI

### Community 113 - "Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 7 — T2.3 (UB-10) + T2.4 (M1): fixed-batch VRAM probe & held-out test subjects, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — Commit 1: T2.3 / UB-10 — fixed-batch-size VRAM probe, Step 2 — Commit 2: T2.4 / M1 — held-out test subjects, CV vs TEST report, Step 3 — Docs, Step 4 — Suite budget + push & CI

### Community 114 - "Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — Commit 1: T2.5 / UB-20a + M6 — seeded determinism + per-run metadata, Step 2 — T2.6 / UB-15, UB-22, UB-24, UB-25 — dead-code & scratch sweep, Step 3 — Docs & Phase-2 close-out, Step 4 — Suite budget + push & CI

### Community 115 - "Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 8 — T2.5 (UB-20a/M6) + T2.6 (UB-15/22, UB-24/UB-25): determinism & dead-code sweep, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — Commit 1: T2.5 / UB-20a + M6 — seeded determinism + per-run metadata, Step 2 — T2.6 / UB-15, UB-22, UB-24, UB-25 — dead-code & scratch sweep, Step 3 — Docs & Phase-2 close-out, Step 4 — Suite budget + push & CI

### Community 116 - "Session 10 — T3.2 (UB-16/17, M5): pretrained encoders — timm route"
Cohesion: 0.22
Nodes (8): Docs, End-of-session report — same format, plus:, Session 10 — T3.2 (UB-16/17, M5): pretrained encoders — timm route, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Suite budget + push & CI, Tests (red-first where practical) — ▲ smoke is NOT extended, The work (M5) — per-concern commits (R6)

### Community 117 - "Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU"
Cohesion: 0.22
Nodes (8): Docs — ledger UB-18 → `FIXED@<sha>` (all three sub-claims now closed: per-family recipes, selection by headline metric, and the held-out test set landed in T2.4 — say so in the row). §4.6 + §8 M4 reconciled; §2 frontier → T3.4 (UB-19/M7). README config table gains the family overrides. Save this prompt (R9)., End-of-session report — same format, plus:, Session 11 — T3.3 (UB-18, M4): per-family recipes + selection by val mIoU, Standing guardrails — excluded: thermal preprocessing/augmentation (T3.4), lockfiles/CUDA index (T3.5/UB-20b), import restructure (T3.6), Wilcoxon (T4.1). No fabricated comparisons (R10) — the per-family + pretrained-vs-scratch numbers come from the human GPU box. Tool edits → `chore(tooling):`. Blocked/contradicted → stop, report, propose, wait., Step 0 — SESSION ENTRY PROTOCOL (§10) + first timm-era CI check ▲, Suite budget + push & CI — measure (was 4:44 local; the runner is slower — Step 0.4 may already have split CI). Push; paste Actions conclusion or `UNVERIFIED` + the FF/push one-liner., Tests (red-first) — draft's list + the cadence-contract test, warmup arithmetic, and updated `test_resume`. No new subprocess runs; smoke trio unchanged (transformers inside it now run AdamW+warmup — structure-asserting, stays green, and the degenerate-warmup guard is what keeps it so)., The work — adopt the draft's three commits, with these amendments

### Community 118 - "Session 13 — T3.5 (UB-20b): lockfiles + reproducible install"
Cohesion: 0.22
Nodes (8): Docs, End-of-session report — same format, plus:, Session 13 — T3.5 (UB-20b): lockfiles + reproducible install, Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Tests / CI / budget, The defect (UB-20b, verified), The work (M6) — per-concern commits (R6)

### Community 119 - "Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener)"
Cohesion: 0.22
Nodes (8): End-of-session report — same format, plus:, Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener), Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — the work (schema + wire/delete). Keep commits per-concern (R6); suggested split below., Step 2 — Docs, Step 3 — Suite budget + push & CI, The exact current behavior T3.1 must preserve (do not move these numbers)

### Community 120 - ".__init__"
Cohesion: 0.25
Nodes (5): DataLoader, Initialize trainer          Args:             model: PyTorch model to train, Return a GradScaler when the active GPU can benefit from AMP, else None., Construct the optimizer from a resolved recipe (adam | adamw)., GradScaler

### Community 121 - "Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener)"
Cohesion: 0.25
Nodes (7): End-of-session report — same format, plus:, Session 9 — T3.1 (UB-12): one validated config authority (Phase-3 opener), Standing guardrails, Step 0 — SESSION ENTRY PROTOCOL (§10), Step 1 — Commit 1: T3.1 / UB-12 — single validated config, Step 2 — Docs, Step 3 — Suite budget + push & CI

### Community 122 - "SegmentationMetrics"
Cohesion: 0.29
Nodes (4): Accumulate a confusion matrix and derive hard IoU / Dice from it.      Usage mir, Clear all accumulated state., Return hard IoU/Dice with macro (excl. absent) and background split.          Re, SegmentationMetrics

### Community 123 - "Session 0 — Build the safety net (Phase 0 of CLAUDE.md)"
Cohesion: 0.29
Nodes (6): End-of-session report (required format), Scope lock — Phase 0 only (T0.1 + T0.2), Session 0 — Build the safety net (Phase 0 of CLAUDE.md), Step 0 — Environment & reconnaissance, Step 1 — T0.1: synthetic fixture + smoke test, Step 2 — T0.2: repo plumbing + CI

### Community 124 - "graphify reference: query, path, explain"
Cohesion: 0.33
Nodes (5): For /graphify explain, For /graphify path, graphify reference: query, path, explain, Step 0 — Constrained query expansion (REQUIRED before traversal), Step 1 — Traversal

### Community 125 - ".__init__"
Cohesion: 0.33
Nodes (4): Initialize pipeline          Args:             models_to_train: List of model na, Point ``outputs/latest`` at this run's output dir (UB-06).          The replacem, Set global seeds and own the cuDNN determinism decision (M6).      This is the *, seed_everything()

### Community 126 - "Scripts de análise da dissertação"
Cohesion: 0.33
Nodes (5): Como rodar, Dependências entre eles, O que cada um faz, Regras, Scripts de análise da dissertação

### Community 127 - "_NoisyDataset"
Cohesion: 0.40
Nodes (3): _NoisyDataset, Dataset, Each item draws from numpy — i.e. depends on the worker's numpy RNG.

### Community 128 - "graphify reference: add a URL and watch a folder"
Cohesion: 0.50
Nodes (3): For /graphify add, For --watch, graphify reference: add a URL and watch a folder

### Community 129 - "graphify reference: commit hook and native CLAUDE.md integration"
Cohesion: 0.50
Nodes (3): For git commit hook, For native CLAUDE.md integration, graphify reference: commit hook and native CLAUDE.md integration

### Community 130 - "graphify reference: incremental update and cluster-only"
Cohesion: 0.50
Nodes (3): For --cluster-only, For --update (incremental re-extraction), graphify reference: incremental update and cluster-only

## Knowledge Gaps
- **420 isolated node(s):** `ubench`, `NO_ALBUMENTATIONS_UPDATE`, `UBENCH_RUN_ID`, `graphify`, `Usage` (+415 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **21 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `timm` connect `Model Registry & Pretrained Stems` to `Reported Run Results`?**
  _High betweenness centrality (0.201) - this node is a cross-community bridge._
- **Why does `swin_pretrained` connect `Reported Run Results` to `Model Registry & Pretrained Stems`?**
  _High betweenness centrality (0.117) - this node is a cross-community bridge._
- **Why does `model registry` connect `Reported Run Results` to `Engineering Rules & Batch Keys`?**
  _High betweenness centrality (0.091) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `Config` (e.g. with `ModelBenchmark` and `Pipeline`) actually correct?**
  _`Config` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `UnifiedTrainer` (e.g. with `Pipeline` and `_SpyScheduler`) actually correct?**
  _`UnifiedTrainer` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `OptimizerConfig` (e.g. with `_NoisyDataset` and `_SpyScheduler`) actually correct?**
  _`OptimizerConfig` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `SchedulerConfig` (e.g. with `_NoisyDataset` and `_SpyScheduler`) actually correct?**
  _`SchedulerConfig` has 5 INFERRED edges - model-reasoned connections that need verification._