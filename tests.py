"""Lightweight test suite for HW9. Run with: python3 tests.py

Includes a test mirroring the autograder test block from PDF §4.3.3 against
``attention_viz``, plus smoke tests for helpers. No pytest dependency.
"""
from __future__ import annotations

import sys
import traceback

import numpy as np
import torch


def test_hw9_utils_importable():
    from hw9_utils import FOOD20_CLASSES, pick_device, set_seed

    assert len(FOOD20_CLASSES) == 20, "FOOD20_CLASSES must have exactly 20 entries"
    assert len(set(FOOD20_CLASSES)) == 20, "FOOD20_CLASSES must contain no duplicates"
    assert isinstance(pick_device(), torch.device)
    set_seed(123)
    a = torch.rand(3)
    set_seed(123)
    b = torch.rand(3)
    assert torch.equal(a, b), "set_seed is not deterministic across calls"


def test_autograder_contract():
    """Mirrors the exact test block from PDF §4.3.3 (page 16-17)."""
    from attention_viz import VisionTransformer, extract_attention_weights

    model = VisionTransformer(
        image_size=8, patch_size=4,       # num_patches=4 -> seq_len=5
        embedding_size=128,
        num_basic_encoders=2,
        num_atten_heads=4,
        num_classes=20,
        device='cpu')

    dummy_input = torch.randn(1, 5, 128)
    weights = extract_attention_weights(model, dummy_input)

    assert isinstance(weights, list), f"expected list, got {type(weights)}"
    assert len(weights) == 2, f"expected 2 BasicEncoders, got {len(weights)}"
    assert weights[0].shape == (4, 5, 5), f"weights[0].shape = {weights[0].shape}"
    assert weights[1].shape == (4, 5, 5), f"weights[1].shape = {weights[1].shape}"
    for w in weights:
        row_sums = w.sum(dim=-1).numpy()
        assert np.allclose(row_sums, 1.0, atol=1e-5), \
            f"softmax rows do not sum to 1 (max deviation {abs(row_sums - 1).max()})"


def test_forward_on_images_smoke():
    from attention_viz import VisionTransformer
    model = VisionTransformer(image_size=64, patch_size=8, embedding_size=128,
                              num_basic_encoders=2, num_atten_heads=4,
                              num_classes=20, device='cpu')
    imgs = torch.randn(2, 3, 64, 64)
    logits = model(imgs)
    assert logits.shape == (2, 20), f"logits.shape = {logits.shape}"


def run_all() -> int:
    tests = [v for k, v in globals().items() if k.startswith('test_') and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"  OK   {t.__name__}")
        except Exception:
            failures += 1
            print(f"  FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == '__main__':
    sys.exit(run_all())
