from __future__ import annotations

import pytest

from cxr.synthetic import make_synthetic


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """A small fake dataset (64x64 images) in the same format as data/nih/processed/."""
    return make_synthetic(tmp_path_factory.mktemp("synthetic"), n_patients=200, image_size=64, seed=0)
