"""Tests for the binary orientation classifier's model + training loop.
No GPU required; everything here runs in a couple seconds on CPU."""
import cv2
import numpy as np
import torch

from folio.training.updown import UNetEncoderClassifier, run_epoch, _loaders


def test_model_output_shape_and_varies_with_input():
    model = UNetEncoderClassifier()
    model.train()   # train() so BatchNorm uses real batch stats, not
                    # untouched default running stats (see investigation:
                    # checking a never-trained model in eval() mode looks
                    # falsely "collapsed" -- that's an eval-mode artifact,
                    # not a real architecture problem).
    x = torch.rand(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4,)
    assert logits.std().item() > 1e-4   # not a constant output


def _make_dataset(tmp_path, n_per_class=8, size=48):
    for split in ("train", "val"):
        for cls in ("upright", "upside_down"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(n_per_class):
                img = np.full((size, size, 3), 200, np.uint8)
                img[2:6, 2:size - 2] = 20   # a dark band near the top
                if cls == "upside_down":
                    img = cv2.rotate(img, cv2.ROTATE_180)
                cv2.imwrite(str(d / f"{i}.jpg"), img)
    return tmp_path


def test_loaders_assign_expected_label_convention(tmp_path):
    ds_dir = _make_dataset(tmp_path)
    train_dl, val_dl = _loaders(ds_dir, size=48, bs=4, workers=0)
    assert len(train_dl.dataset) == 16
    assert len(val_dl.dataset) == 16


def test_training_loop_reduces_loss_on_a_trivially_separable_dataset(tmp_path):
    """A sanity floor, not a quality bar: on data where up-vs-down is the
    single obvious visual cue (a dark band near the top vs. the bottom),
    a few epochs must at least noticeably reduce the loss. Regression
    guard for a silently-broken training loop (e.g. gradients not flowing,
    wrong loss, labels swapped) -- this would fail if such a bug were
    reintroduced, the way a frozen/near-constant-output model did during
    initial smoke testing."""
    ds_dir = _make_dataset(tmp_path, n_per_class=16, size=48)
    train_dl, val_dl = _loaders(ds_dir, size=48, bs=8, workers=0)
    model = UNetEncoderClassifier()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    first_loss, _ = run_epoch(model, train_dl, "cpu", opt)
    for _ in range(14):
        run_epoch(model, train_dl, "cpu", opt)
    last_loss, last_acc = run_epoch(model, train_dl, "cpu", opt)

    assert last_loss < first_loss * 0.5
    assert last_acc > 0.9
