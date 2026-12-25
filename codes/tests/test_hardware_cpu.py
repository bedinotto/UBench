"""
UB-23: CPU execution profile behind the explicit UBENCH_ALLOW_CPU=1 opt-in.

Without the opt-in, hardware detection must keep its current behavior
(hard exit when CUDA is unavailable) — the CPU profile is never a hidden
fallback (R4).
"""

from __future__ import annotations

import os

import pytest

from codes.hardware_detector import (
    HardwareDetector,
    HardwareProfile,
    detect_and_optimize,
)


def _force_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make torch report no CUDA regardless of the host machine."""
    monkeypatch.setattr(
        "codes.hardware_detector.torch.cuda.is_available", lambda: False
    )


def test_detect_returns_cpu_profile_when_opted_in(monkeypatch):
    """UBENCH_ALLOW_CPU=1 + no CUDA → complete CPU profile, no exit."""
    monkeypatch.setenv("UBENCH_ALLOW_CPU", "1")
    _force_no_cuda(monkeypatch)

    profile = HardwareDetector().detect()

    assert profile.device == "cpu"
    assert profile.num_workers == 0
    # Registry-named keys (UB-05, T1.3); parity with the model registry
    # is enforced tier-by-tier in test_batch_size_keys.py. Includes the two
    # pretrained encoders added in T3.2.
    assert set(profile.batch_sizes) == {
        "unet", "transunet", "swin_unet_plus_plus",
        "swin_pretrained", "transunet_pretrained",
    }
    assert all(v >= 1 for v in profile.batch_sizes.values())
    # Fields read elsewhere in the pipeline must all be populated.
    assert profile.gpu_name
    assert profile.cpu_count >= 1
    assert profile.ram_gb > 0
    # to_dict feeds hardware_profile.json — must not raise.
    assert profile.to_dict()["device"] == "cpu"


def test_detect_exits_without_optin(monkeypatch):
    """No opt-in + no CUDA → current behavior stands: sys.exit(1)."""
    monkeypatch.delenv("UBENCH_ALLOW_CPU", raising=False)
    _force_no_cuda(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        HardwareDetector().detect()
    assert excinfo.value.code == 1


# --------------------------------------------------------------------------
# UB-40: the pipeline must not configure PyTorch's CUDA allocator
# --------------------------------------------------------------------------
# `max_split_size_mb` (64 below 8 GB, 128 above) was forced on every GPU run.
# With torch 2.5.1+cu121 on a GTX 1660 Ti it segfaulted inside
# DeviceCachingAllocator::malloc on the first backward pass of U-Net and
# TransUNet; the default allocator trains all three models. The crash needs a
# GPU, so these CPU tests pin the contract that prevents it.

@pytest.mark.parametrize("gpu_memory_gb", [6.0, 12.0, 24.0])
def test_no_tier_configures_the_cuda_allocator(gpu_memory_gb):
    detector = HardwareDetector()
    detector.profile = HardwareProfile("Simulated GPU", gpu_memory_gb, 8, 16.0,
                                       os_type="Linux")
    assert "PYTORCH_CUDA_ALLOC_CONF" not in detector.get_cuda_env_vars()


@pytest.mark.parametrize("exported", [None, "expandable_segments:True"])
def test_detection_leaves_the_users_allocator_setting_alone(
    monkeypatch, tmp_path, exported
):
    """Unset stays unset, and an exported value is not overwritten."""
    def fake_detect(self):
        self.profile = HardwareProfile("Simulated GPU", 6.0, 8, 16.0,
                                       os_type="Linux")
        return self.profile

    monkeypatch.setattr(HardwareDetector, "detect", fake_detect)
    # setenv first: monkeypatch then restores whatever detection writes.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", exported or "")
    if exported is None:
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")

    detect_and_optimize(log_dir=str(tmp_path))

    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == exported
