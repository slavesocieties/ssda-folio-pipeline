"""Build a binary (upright vs. upside-down) orientation training set from
real pipeline output already on disk.

Why this source and this shape:
  - Trains on the SAME kind of image the classifier will see at inference
    time (the pipeline's actual final single-folio crop) rather than on
    original un-split scans. Daniel's "orientation is harder on cropped
    images" observation is a domain-shift symptom -- the fix is matching
    training distribution to inference distribution, not avoiding crops.
  - Every source folio is strictly quality-filtered (not flagged for
    review, high orientation confidence, never needed an OCR rescue) so
    its CURRENT orientation can be trusted as a real "upright" label with
    no manual labeling.
  - Each kept folio contributes BOTH classes: the image as-is (upright)
    and a 180-rotated copy (upside_down) -- perfectly balanced by
    construction, and because the same page appears in both classes the
    model can't shortcut by learning page content instead of orientation.

Usage:
  python tools/build_orientation_dataset.py qa_samples/full_run_v3 \\
      --out data/orientation_binary --size 256 --val-frac 0.1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2


def strict_clean_folios(run_dir: Path, min_orient_conf: float = 0.90):
    """Yield (stem_with_label, crop_path) for folios trustworthy enough to
    use as a ground-truth 'upright' label."""
    for sc in sorted((run_dir / "sidecars").glob("*.json")):
        data = json.loads(sc.read_text())
        for f in data.get("folios", []):
            if (f["needs_review"] or f["is_blank"]
                    or f["orientation_conf"] < min_orient_conf
                    or f.get("ocr_rescued", False)
                    or f.get("ocr_suspected_flip", False)):
                continue
            sfx = f"-{f['label']}" if f.get("label") else ""
            name = f"{sc.stem}{sfx}.jpg"
            path = run_dir / "folios" / name
            if path.exists():
                yield name, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="a folio.cli output dir (needs sidecars/ + folios/)")
    ap.add_argument("--out", type=Path, default=Path("data/orientation_binary"))
    ap.add_argument("--size", type=int, default=256, help="square training resolution")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None, help="cap source folios (for a quick test run)")
    ap.add_argument("--min-orient-conf", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    candidates = list(strict_clean_folios(args.run_dir, args.min_orient_conf))
    print(f"strict-clean source folios available: {len(candidates)}")
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    if args.limit:
        candidates = candidates[: args.limit]

    n_val = int(len(candidates) * args.val_frac)
    splits = {"val": candidates[:n_val], "train": candidates[n_val:]}

    for cls in ("upright", "upside_down"):
        for split in ("train", "val"):
            (args.out / split / cls).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    size = args.size
    for split, items in splits.items():
        for name, path in items:
            im = cv2.imread(str(path))
            if im is None:
                continue
            up = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
            down = cv2.rotate(up, cv2.ROTATE_180)

            up_path = args.out / split / "upright" / name
            down_path = args.out / split / "upside_down" / name
            cv2.imwrite(str(up_path), up)
            cv2.imwrite(str(down_path), down)

            manifest_rows.append({"source": str(path), "split": split,
                                  "label": "upright", "out_path": str(up_path)})
            manifest_rows.append({"source": str(path), "split": split,
                                  "label": "upside_down", "out_path": str(down_path)})

    with open(args.out / "manifest.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["source", "split", "label", "out_path"])
        wtr.writeheader()
        wtr.writerows(manifest_rows)

    for split, items in splits.items():
        print(f"{split}: {len(items)} source folios -> {2*len(items)} images "
              f"({len(items)} upright + {len(items)} upside_down)")
    print(f"dataset written to {args.out}")


if __name__ == "__main__":
    main()
