"""
UB-36 / UB-37: an interrupted run must stay resumable and keep its true cost.

* UB-36 — checkpoints were written straight to their final name, so a power cut
  during the write left a truncated newest file that ``--resume`` then picked.
* UB-37 — the training duration restarted at every resume, so an interrupted
  fold reported only its last session (about 0 for an already finished one).
"""

from __future__ import annotations

import json

import pytest
import torch

import codes.utils as utils
from codes.config_schema import OptimizerConfig, SchedulerConfig
from codes.tests.test_recipes import _trainer as _recipe_trainer


def _trainer(tmp_path, num_epochs=2):
    return _recipe_trainer(tmp_path, OptimizerConfig(name="adam"),
                           SchedulerConfig(name="reduce_on_plateau"),
                           num_epochs=num_epochs)


def test_interrupted_save_keeps_previous_checkpoint(tmp_path, monkeypatch):
    """A save that dies halfway leaves the previous epoch as the one to resume."""
    t = _trainer(tmp_path)
    good = t.save_checkpoint(epoch=0, train_loss=1.0, val_loss=1.0)

    def die_halfway(obj, f, *args, **kwargs):
        target = open(f, "wb") if not hasattr(f, "write") else f
        target.write(b"half a checkpoint")
        target.flush()
        raise OSError("power cut")

    monkeypatch.setattr(torch, "save", die_halfway)
    with pytest.raises(OSError, match="power cut"):
        t.save_checkpoint(epoch=1, train_loss=0.5, val_loss=0.5)
    monkeypatch.undo()

    assert t._find_latest_checkpoint() == good
    fresh = _trainer(tmp_path)
    assert fresh.load_checkpoint(good) == 0


def test_save_is_flushed_before_the_rename(tmp_path, monkeypatch):
    """fsync precedes the rename: otherwise the new name can hold no data."""
    calls = []
    real_fsync, real_replace = utils.os.fsync, utils.os.replace
    monkeypatch.setattr(utils.os, "fsync",
                        lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(utils.os, "replace",
                        lambda a, b: (calls.append("replace"), real_replace(a, b))[1])

    target = tmp_path / "x.pth"
    utils.atomic_torch_save({"a": torch.ones(2)}, target)

    assert calls[:2] == ["fsync", "replace"]
    assert torch.load(target, weights_only=True)["a"].tolist() == [1.0, 1.0]
    assert [p.name for p in tmp_path.iterdir()] == ["x.pth"]


def _stub_epochs(monkeypatch, trainer):
    monkeypatch.setattr(trainer, "train_epoch", lambda: 1.0)
    monkeypatch.setattr(trainer, "validate", lambda: (1.0, 0.5, 0.5))


def test_duration_survives_resume(tmp_path, monkeypatch):
    """Resuming a finished fold reports its real training time, not ~0."""
    first = _trainer(tmp_path, num_epochs=1)
    _stub_epochs(monkeypatch, first)
    first._prior_elapsed_seconds = 600.0   # an earlier 10-minute session
    first.train()

    resumed = _trainer(tmp_path, num_epochs=1)
    resumed.train()
    saved = resumed.save_metrics(tmp_path / "logs")
    assert saved["training_duration_minutes"] == pytest.approx(10.0, abs=0.5)


def test_duration_unknown_for_older_checkpoints(tmp_path, monkeypatch):
    """A checkpoint without the total yields null, never a partial figure."""
    first = _trainer(tmp_path, num_epochs=1)
    _stub_epochs(monkeypatch, first)
    first.train()
    path = first._find_latest_checkpoint()
    state = torch.load(path, weights_only=True)
    state.pop("elapsed_seconds", None)
    torch.save(state, path)

    resumed = _trainer(tmp_path, num_epochs=1)
    resumed.train()
    resumed.save_metrics(tmp_path / "logs")
    files = list((tmp_path / "logs").glob("*_metrics.json"))
    assert json.loads(files[0].read_text())["training_duration_minutes"] is None
