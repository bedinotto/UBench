"""UB-42: the forehead must not erase the features painted inside the face.

``create_segmentation_mask`` painted regions in class order, so ``Testa``
(class 9) went last and won every overlap. In some frames the dataset's own
forehead points reach down to eye level: 503 of the 8003 real masks lost more
than 10% of their eye and eyebrow labels, and 41 lost practically all of them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from codes.preprocess_manifest import MANIFEST_NAME, verify_preprocess_manifest
from codes.unified_data import Config, MultiDirectoryDataLoader

# Every region except the jaw outline and the forehead itself.
_FEATURES = ["Sombrancelha esquerda", "Sombrancelha direita", "Nariz",
             "Olho esquerdo", "Olho direito", "Boca", "Labios"]


def _rect(x0: int, y0: int, x1: int, y1: int) -> list[list[int]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _paint(regions: dict, tmp_path, monkeypatch) -> tuple[np.ndarray, list[str]]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    config = Config()
    loader = MultiDirectoryDataLoader(config)
    loader.all_polygons = {"S1/R1": regions}
    return loader.create_segmentation_mask("S1/R1", (100, 100)), config.REGION_NAMES


def test_forehead_does_not_erase_the_features_under_it(tmp_path, monkeypatch):
    boxes = {name: (8 + 12 * i, 40, 16 + 12 * i, 50)
             for i, name in enumerate(_FEATURES)}
    regions = {name: _rect(*box) for name, box in boxes.items()}
    regions["Testa"] = _rect(5, 5, 95, 60)      # reaches below eye level

    mask, names = _paint(regions, tmp_path, monkeypatch)

    assert set(names[1:]) == {"Contorno inferior do Rosto", "Testa", *_FEATURES}
    for name, (x0, y0, x1, y1) in boxes.items():
        assert (mask[y0:y1 + 1, x0:x1 + 1] == names.index(name)).all(), name
    assert (mask[5:40, 5:96] == names.index("Testa")).all()


def test_forehead_still_wins_over_the_jaw_outline(tmp_path, monkeypatch):
    """Only the features inside the face moved on top; this pair did not."""
    mask, names = _paint(
        {"Contorno inferior do Rosto": _rect(5, 30, 95, 95),
         "Testa": _rect(5, 5, 95, 50)}, tmp_path, monkeypatch)
    assert (mask[30:51, 5:96] == names.index("Testa")).all()
    assert (mask[51:96, 5:96] == names.index("Contorno inferior do Rosto")).all()


def test_masks_painted_in_the_old_order_are_rejected(tmp_path):
    """Version 2 data holds the old masks; it must not be trained on silently."""
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"preprocess_version": 2}))
    with pytest.raises(ValueError, match="force-preprocess"):
        verify_preprocess_manifest(tmp_path)
