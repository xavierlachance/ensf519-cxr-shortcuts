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


# sha256 (first 16 hex digits) of "key:shape:dtype" for every state-dict entry, recorded from the models on
# main before feature_maps/classify existed. A change means old checkpoints (e.g. from TALC) no longer load.
STATE_DICT_FINGERPRINTS = {
    "A": (92, "d4e945d82d9bbe3c"),
    "B": (729, "2e93e5b073b3ac75"),
    "C": (733, "5c22b64f16ae3d6f"),
    "C_noview": (733, "c26f89a1f64ad155"),
    "baseline": (6, "c79bc42100008456"),
}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_state_dict_is_unchanged_so_old_checkpoints_load(name):
    import hashlib

    state = build_model(name, pretrained=False).state_dict()
    text = ";".join(f"{key}:{tuple(value.shape)}:{value.dtype}" for key, value in state.items())
    assert (len(state), hashlib.sha256(text.encode()).hexdigest()[:16]) == STATE_DICT_FINGERPRINTS[name]


@pytest.mark.parametrize("name, channels", [("A", 256), ("B", 1024), ("C", 1024)])
def test_model_parts_compose_to_forward(name, channels):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval()
    image = torch.rand(2, 1, 224, 224)
    meta = torch.tensor([[0.5, 1.0, 1.0], [0.3, 0.0, 0.0]])
    with torch.no_grad():
        maps = model.feature_maps(image)
        assert maps.shape == (2, channels, 7, 7) and maps.min() >= 0  # after ReLU
        assert torch.allclose(model.classify(maps, meta), model(image, meta), atol=1e-5)
        assert torch.allclose(model.image_features(image), maps.mean(dim=(2, 3)), atol=1e-5)
