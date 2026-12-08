"""Tests for tools/build_orientation_dataset.py's filtering + pairing logic."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "build_orientation_dataset",
    Path(__file__).resolve().parents[1] / "tools" / "build_orientation_dataset.py")
build_ds = importlib.util.module_from_spec(_SPEC)
sys.modules["build_orientation_dataset"] = build_ds
_SPEC.loader.exec_module(build_ds)


def _write_sidecar(run_dir: Path, stem: str, folios: list[dict]):
    (run_dir / "sidecars").mkdir(parents=True, exist_ok=True)
    (run_dir / "sidecars" / f"{stem}.json").write_text(
        json.dumps({"source_key": f"{stem}.jpg", "folios": folios}))


def _folio(label="", needs_review=False, is_blank=False, orient_conf=0.98,
          ocr_rescued=False, ocr_suspected_flip=False):
    return {"label": label, "needs_review": needs_review, "is_blank": is_blank,
            "orientation_conf": orient_conf, "ocr_rescued": ocr_rescued,
            "ocr_suspected_flip": ocr_suspected_flip}


def test_strict_clean_accepts_a_confident_unflagged_folio(tmp_path):
    run = tmp_path / "run"
    (run / "folios").mkdir(parents=True)
    (run / "folios" / "a.jpg").write_bytes(b"x")
    _write_sidecar(run, "a", [_folio()])
    got = list(build_ds.strict_clean_folios(run))
    assert got == [("a.jpg", run / "folios" / "a.jpg")]


def test_strict_clean_rejects_flagged_blank_low_conf_and_rescued(tmp_path):
    run = tmp_path / "run"
    (run / "folios").mkdir(parents=True)
    cases = {
        "flagged": _folio(needs_review=True),
        "blank": _folio(is_blank=True),
        "lowconf": _folio(orient_conf=0.5),
        "rescued": _folio(ocr_rescued=True),
        "suspected": _folio(ocr_suspected_flip=True),
    }
    for stem, folio in cases.items():
        (run / "folios" / f"{stem}.jpg").write_bytes(b"x")
        _write_sidecar(run, stem, [folio])
    assert list(build_ds.strict_clean_folios(run)) == []


def test_strict_clean_skips_a_folio_with_no_crop_file_on_disk(tmp_path):
    run = tmp_path / "run"
    (run / "folios").mkdir(parents=True)
    _write_sidecar(run, "missing", [_folio()])   # no matching folios/missing.jpg
    assert list(build_ds.strict_clean_folios(run)) == []


def test_strict_clean_handles_two_folio_labels(tmp_path):
    run = tmp_path / "run"
    (run / "folios").mkdir(parents=True)
    (run / "folios" / "a-A.jpg").write_bytes(b"x")
    (run / "folios" / "a-B.jpg").write_bytes(b"x")
    _write_sidecar(run, "a", [_folio(label="A"), _folio(label="B")])
    names = {name for name, _ in build_ds.strict_clean_folios(run)}
    assert names == {"a-A.jpg", "a-B.jpg"}


def _real_page_image(h=100, w=80):
    img = np.full((h, w, 3), 230, np.uint8)
    img[10:15, 10:60] = 30          # a dark band near the TOP only
    return img


def test_main_pairs_each_folio_into_both_classes_and_rotates_correctly(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "folios").mkdir(parents=True)
    img = _real_page_image()
    cv2.imwrite(str(run / "folios" / "p.jpg"), img)
    _write_sidecar(run, "p", [_folio()])

    out = tmp_path / "ds"
    argv = ["prog", str(run), "--out", str(out), "--size", "64", "--val-frac", "0.0"]
    monkeypatch.setattr(sys, "argv", argv)
    build_ds.main()

    up = cv2.imread(str(out / "train" / "upright" / "p.jpg"))
    down = cv2.imread(str(out / "train" / "upside_down" / "p.jpg"))
    assert up is not None and down is not None
    assert up.shape[:2] == (64, 64)
    # the dark band is near the TOP in "upright" and near the BOTTOM in "upside_down"
    assert up[:20].mean() < up[-20:].mean()
    assert down[-20:].mean() < down[:20].mean()

    import csv
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert {r["label"] for r in rows} == {"upright", "upside_down"}
    assert len(rows) == 2
