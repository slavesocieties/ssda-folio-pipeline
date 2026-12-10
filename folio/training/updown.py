"""Train the binary upright/upside_down classifier.

Deliberately simple and self-contained (one file, no pretrained-backbone
download, no CUDA-only ops) per the latest direction: this doesn't need to
be the existing multi-task ConvNeXt-V2 infra in train.py (which also
hardcodes torch.cuda.amp.GradScaler and has never actually been run -- see
CLAUDE.md). "Binary UNet" here means the ENCODER half of a U-Net (the
downsampling feature extractor -- channel-doubling conv blocks), with a
decoder for dense segmentation output. Pooled to one feature vector and
fed through a single linear unit, since the task is one yes/no decision
per image, not a pixel map.

Expects the folder layout tools/build_orientation_dataset.py produces:
    data/orientation_binary/{train,val}/{upright,upside_down}/*.jpg

Usage:
    python -m folio.training.updown --data data/orientation_binary \\
        --out weights/updown_classifier.pt --epochs 15
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _DoubleConv(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetEncoderClassifier(nn.Module):
    """The downsampling half of a standard U-Net (double-conv + 2x maxpool,
    channels doubling 32->64->128->256->512), global-average-pooled to a
    single upright-vs-upside_down logit. No decoder: this is a yes/no
    decision, not a pixel map, so there's nothing to reconstruct."""

    def __init__(self):
        super().__init__()
        chans = [3, 32, 64, 128, 256, 512]
        self.blocks = nn.ModuleList(
            _DoubleConv(chans[i], chans[i + 1]) for i in range(len(chans) - 1))
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Linear(chans[-1], 1)

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.blocks) - 1:   # no pool after the bottleneck block
                x = self.pool(x)
        x = x.mean(dim=(2, 3))             # global average pool
        return self.head(x).squeeze(1)     # raw logit, shape (B,)


def _loaders(data_dir: Path, size: int, bs: int, workers: int):
    # mild jitter only -- NEVER a horizontal flip or a 90-degree rotation,
    # either of which would corrupt the up/down label (a mirrored or
    # sideways page is not a valid "upright" example).
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)
    # ImageFolder assigns labels alphabetically -- confirm the convention
    # we rely on (0=upright, 1=upside_down) actually holds, rather than
    # silently trusting folder order.
    assert train_ds.class_to_idx == {"upright": 0, "upside_down": 1}, train_ds.class_to_idx

    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers,
                          drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=workers)
    return train_dl, val_dl


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    crit = nn.BCEWithLogitsLoss()
    loss_sum, n, correct = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device).float()
            logits = model(x)
            loss = crit(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            loss_sum += loss.detach().item() * x.size(0)
            n += x.size(0)
            correct += int(((logits > 0) == (y > 0.5)).sum())
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/orientation_binary"))
    ap.add_argument("--out", type=Path, default=Path("weights/updown_classifier.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = _device(args.device)
    print(f"device: {device}")
    train_dl, val_dl = _loaders(args.data, args.size, args.bs, args.workers)
    print(f"train batches: {len(train_dl)}  val batches: {len(val_dl)}")

    model = UNetEncoderClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, device, opt)
        va_loss, va_acc = run_epoch(model, val_dl, device)
        dt = time.time() - t0
        print(f"epoch {ep:2d}/{args.epochs}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}  ({dt:.1f}s)")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            scripted = torch.jit.script(model.cpu())
            scripted.save(str(args.out))
            model.to(device)
            print(f"  saved {args.out}  (val_acc={va_acc:.4f})")

    print(f"done. best val_acc={best_val_acc:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
