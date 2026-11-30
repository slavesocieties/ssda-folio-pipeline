"""Unit tests for the folio.process driver helpers (no torch/GPU/weights)."""
import csv
import os
import numpy as np
import cv2
import pytest

from folio import process as P
from folio.pipeline import FolioPipeline


def test_parse_s3_basic():
    assert P.parse_s3("s3://bucket/prefix/x") == ("bucket", "prefix/x")
    assert P.parse_s3("s3://bucket") == ("bucket", "")
    assert P.parse_s3("s3://b/") == ("b", "")


def test_parse_s3_rejects_non_s3():
    with pytest.raises(ValueError):
        P.parse_s3("/local/path.jpg")


def test_find_legacy_weights_explicit(tmp_path):
    wd = tmp_path / "lw"
    wd.mkdir()
    (wd / "unet_folio_split.pth").write_bytes(b"x")
    assert P.find_legacy_weights(str(wd), None) == str(wd)


def test_find_legacy_weights_env(tmp_path, monkeypatch):
    wd = tmp_path / "envlw"
    wd.mkdir()
    (wd / "unet_folio_split.pth").write_bytes(b"x")
    monkeypatch.setenv("FOLIO_LEGACY_WEIGHTS", str(wd))
    assert P.find_legacy_weights(None, None) == str(wd)


def test_find_legacy_weights_requires_marker(tmp_path):
    # an explicit dir WITHOUT the marker .pth is never returned as-is
    empty = tmp_path / "nope"
    empty.mkdir()
    assert P.find_legacy_weights(str(empty), None) != str(empty)


def test_list_images(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    got = [p.name for p in P.list_images(tmp_path)]
    assert got == ["a.jpg", "b.PNG"]
    single = tmp_path / "a.jpg"
    assert P.list_images(single) == [single]


def test_parse_shard():
    from folio.cli import _parse_shard
    assert _parse_shard(None) is None
    assert _parse_shard("0/8") == (0, 8)
    assert _parse_shard("7/8") == (7, 8)
    import pytest as _pt
    with _pt.raises(SystemExit):
        _parse_shard("8/8")          # i must be < N


def test_shard_partition_is_complete_and_disjoint():
    """Every key lands in exactly one shard across N workers (the run_s3 rule)."""
    import zlib
    keys = [f"vol/{i}-{j}.jpg" for i in range(300) for j in range(3)]
    N = 6
    seen = {}
    for shard in range(N):
        for k in keys:
            if (zlib.crc32(k.encode()) % N) == shard:
                seen[k] = seen.get(k, 0) + 1
    assert len(seen) == len(keys)            # complete coverage
    assert set(seen.values()) == {1}         # disjoint (each key once)


def test_build_pipeline_classical_fallback(tmp_path):
    """No legacy weights AND no trained weights -> pure classical, no torch required.
    (With trained weights present, the no-legacy path upgrades to the trained heads;
    that path is exercised by the end-to-end tests on a weights-equipped machine.)"""
    cfg = P.make_config(device="cpu")
    missing = str(tmp_path / "absent.pt")            # simulate a machine with no weights
    for attr in ("folio_seg_weights", "orientation_weights",
                 "folio_count_weights", "blank_weights"):
        setattr(cfg.model, attr, missing)
    pipe, mode = P.build_pipeline(cfg, legacy_weights=None, prepass=True)
    assert isinstance(pipe, FolioPipeline)
    assert "classical" in mode
    assert pipe.coarse_orienter is None  # no pre-pass without a neural head


def _make_page(fill=235, text=200):
    img = np.full((400, 300, 3), fill, np.uint8)
    img[60:340, 40:260] = text
    for y in range(80, 320, 24):
        img[y:y + 3, 60:240] = 40
    return img


def test_resumed_run_merges_manifest_instead_of_overwriting(tmp_path, monkeypatch):
    """A resumed run only re-processes the not-yet-done images, so its own
    stats.manifest only covers those -- writing that alone would discard
    every earlier invocation's rows even though their crops/sidecars are
    still on disk. Confirmed happening in practice across a long run
    interrupted and resumed many times: the final manifest only reflected
    the last invocation's slice."""
    monkeypatch.setattr(P, "find_legacy_weights", lambda *a, **k: None)
    for name in ("a", "b"):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), _make_page())
    out = tmp_path / "out"

    # first invocation: only "a" (simulates it being interrupted before "b")
    P.run_local(tmp_path / "a.jpg", out, device="cpu", legacy=None, tight_crop=False)
    assert {r["source"] for r in csv.DictReader(open(out / "manifest.csv"))} == {"a.jpg"}

    # resumed invocation over the whole folder: "a" is skipped, only "b" runs
    stats, _ = P.run_local(tmp_path, out, device="cpu", legacy=None,
                           tight_crop=False, resume=True)
    assert stats.images == 1   # confirms "a" really was skipped, not reprocessed
    sources = {r["source"] for r in csv.DictReader(open(out / "manifest.csv"))}
    assert sources == {"a.jpg", "b.jpg"}   # both rows present, not just this run's


def test_manifest_includes_images_from_an_invocation_that_never_finished(tmp_path, monkeypatch):
    """The deeper version of the bug above: an invocation that gets killed
    mid-run never reaches its own write_manifest call at all (that happened
    repeatedly in practice across one long, many-times-interrupted run) --
    its images' sidecars/crops land on disk, but a naive resume-merge (which
    only folds together what EACH invocation's own manifest.csv captured)
    never sees rows that were never written anywhere. Simulates that by
    writing a sidecar/crop directly (as write_image_result would) WITHOUT
    ever calling write_manifest, then confirms a normal run_local
    afterwards still produces a complete manifest -- because it's rebuilt
    from every sidecar on disk, not from any prior manifest.csv content."""
    monkeypatch.setattr(P, "find_legacy_weights", lambda *a, **k: None)
    for name in ("a", "b", "c"):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), _make_page())
    out = tmp_path / "out"
    P._ensure_dirs(out)

    # "a" processed by a run that got killed before reaching write_manifest:
    # sidecar/crop exist, manifest.csv does not.
    cfg = P.make_config(device="cpu")
    pipe, _ = P.build_pipeline(cfg, None, prepass=True)
    img = cv2.imread(str(tmp_path / "a.jpg"))
    res = pipe.process_image("a.jpg", img)
    stub_stats = P.RunStats()
    P.write_image_result(out, "a.jpg", "a", res, stub_stats, enhance=False)
    assert not (out / "manifest.csv").exists()          # confirms the simulated gap

    # a later, normal (non-resumed) run only covering "b" and "c"
    stats, _ = P.run_local([tmp_path / "b.jpg", tmp_path / "c.jpg"], out,
                           device="cpu", legacy=None, tight_crop=False)
    sources = {r["source"] for r in csv.DictReader(open(out / "manifest.csv"))}
    assert sources == {"a.jpg", "b.jpg", "c.jpg"}        # "a" is not lost


def test_run_local_classical_end_to_end(tmp_path, monkeypatch):
    """A whole local run on a synthetic page produces a crop, sidecar, manifest.
    Force classical (no weights) so the test is hermetic on any machine."""
    monkeypatch.setattr(P, "find_legacy_weights", lambda *a, **k: None)
    src = tmp_path / "page.jpg"
    cv2.imwrite(str(src), _make_page())
    out = tmp_path / "out"
    # tight_crop=False keeps the test hermetic (no EasyOCR / GPU dependency)
    stats, mode = P.run_local(src, out, device="cpu", legacy=None, tight_crop=False)
    assert stats.images == 1
    assert stats.folios >= 1
    assert (out / "manifest.csv").exists()
    assert list((out / "sidecars").glob("*.json"))
    assert list((out / "folios").glob("*.jpg"))
