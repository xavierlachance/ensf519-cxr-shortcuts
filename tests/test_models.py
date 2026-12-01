from __future__ import annotations

import pytest
import torch

from cxr.models import MODEL_NAMES, USES_IMAGES, build_model, count_parameters


@pytest.fixture(scope="module")
def inputs():
    torch.manual_seed(0)
    image = torch.rand(4, 1, 64, 64)
    meta = torch.tensor([[0.5, 1.0, 1.0], [0.3, 0.0, 0.0], [0.7, 1.0, 0.0], [0.2, 0.0, 1.0]])
    return image, meta


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_output_shape(name, inputs):
    model = build_model(name, pretrained=False).eval()
    assert model.uses_images == USES_IMAGES[name]
    with torch.no_grad():
        assert model(*inputs).shape == (4, 14)


def test_model_a_size_matches_proposal():
    assert 1_000_000 <= count_parameters(build_model("A")) <= 3_000_000


def outputs(model, image, meta):
    with torch.no_grad():
        return model.eval()(image, meta)


def test_patient_information_is_used_as_specified(inputs):
    image, meta = inputs
    flipped_view = meta.clone()
    flipped_view[:, 2] = 1 - flipped_view[:, 2]
    torch.manual_seed(0)
    c, c_noview, b, baseline = (build_model(n, pretrained=False) for n in ("C", "C_noview", "B", "baseline"))
    assert not torch.allclose(outputs(c, image, meta), outputs(c, image, flipped_view))
    assert torch.allclose(outputs(c_noview, image, meta), outputs(c_noview, image, flipped_view))
    assert torch.allclose(outputs(b, image, meta), outputs(b, image, flipped_view))
    assert torch.allclose(outputs(baseline, image, meta), outputs(baseline, torch.zeros_like(image), meta))


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("D")
