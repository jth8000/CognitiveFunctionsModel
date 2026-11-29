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
