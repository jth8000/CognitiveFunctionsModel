import numpy as np
import pytest
import torch

from cfm.visualizer.encoder import IMAGENET_MEAN, IMAGENET_STD, DinoEncoder, patch_index
from cfm.world.render import render
from cfm.world.scene import Obj, Scene


def test_patch_index():
    assert patch_index(0, 0) == 0
    assert patch_index(13.9, 13.9) == 0
    assert patch_index(14, 0) == 1
    assert patch_index(0, 14) == 16
    assert patch_index(223.9, 223.9) == 255


@pytest.fixture(scope="module")
def enc():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return DinoEncoder()


def test_preprocess_keeps_full_image(enc):
    # A red square in the extreme top-left corner must survive preprocessing
    # (Hugging Face's default DINOv2 processor would crop it away).
    img = render(Scene([Obj("red", "square", "small", 0, 0, 16.0, 16.0)]))
    x = enc.preprocess(np.asarray(img)[None])
    assert x.shape == (1, 3, 224, 224)
    corner = x[0, :, 10, 10].cpu() * torch.tensor(IMAGENET_STD) + torch.tensor(IMAGENET_MEAN)
    assert corner[0] > 0.8 and corner[1] < 0.3, corner


def test_forward_shapes(enc):
    hs = enc(np.zeros((2, 224, 224, 3), dtype=np.uint8), layers=[0, 6, 12])
    assert set(hs) == {0, 6, 12}
    assert hs[12].shape == (2, 257, 384)
    assert not any(p.requires_grad for p in enc.model.parameters())


def test_resampler_and_projection_shapes_and_scale():
    from cfm.comms.projection import ToReasoner
    from cfm.visualizer.resampler import Resampler

    res = Resampler(384, 256, n_queries=3)
    msg = res(torch.randn(5, 256, 384))
    assert msg.shape == (5, 3, 256)
    steered = res(torch.randn(5, 256, 384), steer=torch.randn(5, 1, 256))
    assert steered.shape == (5, 3, 256)
    proj = ToReasoner(256, 1024, embed_rms=0.03)
    out = proj(msg)
    assert out.shape == (5, 3, 1024)
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.full_like(rms, 0.03), rtol=1e-3), "slots must start at token-embedding scale"


def test_feature_store_shuffle_never_returns_own_image():
    from pathlib import Path

    from cfm.visualizer.features import FeatureStore

    root = Path("data/shapes_v1")
    if not (root / "features" / "dinov2-small_L4" / "val.pt").exists():
        pytest.skip("features not cached")
    fs = FeatureStore(root, device="cpu")
    ids = ["val_000000", "val_000001", "val_000001", "val_000999"]
    own, shuf = fs.get(ids), fs.get(ids, shuffle=True)
    assert own.shape == (4, 256, 384)
    for i in range(len(ids)):
        assert not torch.equal(own[i], shuf[i])
    assert torch.equal(own[1], own[2]) and torch.equal(shuf[1], shuf[2]), "deterministic"
