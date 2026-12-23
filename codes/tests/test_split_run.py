"""
UB-38 / UB-39: one experiment split across machines, and a short real-data run.

* UB-38 — batch size and precision followed the GPU found, and folds could not
  be selected, so jobs sent to another GPU trained under a different recipe.
* UB-39 — ``LIMIT_SAMPLES`` keeps the first rows, which on the real corpus are
  all from S1, so the documented quick probe could not build two folds.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from codes import main_pipeline
from codes.tests.test_batch_size_keys import _profile
from codes.tests.test_determinism import _cfg_with_metadata
from codes.unified_data import load_split_metadata
from codes.unified_training import UnifiedTrainer

_PIN = "unet=8,transunet=6,swin_unet_plus_plus=6"


@pytest.mark.parametrize("vram", [6.0, 16.0, 24.0])
def test_pinned_batch_sizes_do_not_follow_the_gpu(monkeypatch, vram):
    monkeypatch.setenv("UBENCH_BATCH_SIZES", _PIN)
    sizes = _profile(vram).batch_sizes
    assert (sizes["unet"], sizes["transunet"], sizes["swin_unet_plus_plus"]) == (8, 6, 6)


@pytest.mark.parametrize("bad", ["swin=6", "unet=0", "unet", "unet=x"])
def test_bad_batch_size_pin_raises(monkeypatch, bad):
    monkeypatch.setenv("UBENCH_BATCH_SIZES", bad)
    with pytest.raises(ValueError, match="UBENCH_BATCH_SIZES"):
        _profile(16.0)


def _fake_rtx(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "NVIDIA RTX 3090")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (8, 6))
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: "scaler")


def test_amp_can_be_pinned_off(monkeypatch):
    _fake_rtx(monkeypatch)
    cfg = SimpleNamespace(DEVICE="cuda")
    assert UnifiedTrainer._build_scaler(cfg) == "scaler"
    monkeypatch.setenv("UBENCH_AMP", "0")
    assert UnifiedTrainer._build_scaler(cfg) is None
    monkeypatch.setenv("UBENCH_AMP", "off")
    with pytest.raises(ValueError, match="UBENCH_AMP"):
        UnifiedTrainer._build_scaler(cfg)


def _pipeline(folds, k=5):
    p = main_pipeline.Pipeline.__new__(main_pipeline.Pipeline)
    p.config = SimpleNamespace(K_FOLDS=k)
    p.models_to_train, p.folds = ["unet"], folds
    p.failures, p.fail_fast = [], False
    p.trained = []
    p.train_model = lambda model, fold_idx: p.trained.append(fold_idx + 1)
    return p


@pytest.mark.parametrize("folds,expected", [(None, [1, 2, 3, 4, 5]), ([2, 4], [2, 4])])
def test_fold_selection(folds, expected):
    p = _pipeline(folds)
    p.train_all_models()
    assert p.trained == expected


def test_out_of_range_fold_raises():
    with pytest.raises(ValueError, match="out of range"):
        _pipeline([6]).train_all_models()


def test_fold_subset_refuses_to_benchmark():
    with pytest.raises(ValueError, match="--skip-benchmark"):
        main_pipeline.Pipeline(models_to_train=["unet"], folds=[1])


def test_samples_per_subject_keeps_every_subject(tmp_path, monkeypatch):
    cfg = _cfg_with_metadata(tmp_path)          # S1, S2, S3 with 3 rows each
    monkeypatch.setenv("SAMPLES_PER_SUBJECT", "2")
    df: pd.DataFrame = load_split_metadata(cfg)
    assert df["dataset"].value_counts().to_dict() == {"S1": 2, "S2": 2, "S3": 2}
