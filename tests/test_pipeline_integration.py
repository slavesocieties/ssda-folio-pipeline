"""End-to-end wiring test using stub models (no torch/GPU required).
Proves the orchestrator splits a two-folio spread at the TRUE off-center
gutter and emits two upright crops + a provenance sidecar."""
import numpy as np
from folio.config import PipelineConfig
from folio.pipeline import FolioPipeline
from folio.schemas import PageBox, PageCount


def _two_folio_image(w=600, h=400, gutter_x=230):
    img = np.full((h, w, 3), 235, np.uint8)
    img[:, max(gutter_x - 4, 0):gutter_x + 4] = 30  # dark off-center spine
    return img, gutter_x


class StubCounter:
    def predict(self, image):
        return PageCount.TWO, 0.99


class StubSegmenter:
    """Two page boxes on either side of x=230, full-height masks per side."""
    def __init__(self, gutter_x):
        self.g = gutter_x
    def detect(self, image, max_pages=2):
        h, w = image.shape[:2]
        return [PageBox(8, 8, self.g - 5, h - 8, 0.97),
                PageBox(self.g + 5, 8, w - 8, h - 8, 0.96)]
    def segment(self, image, boxes):
        h, w = image.shape[:2]
        out = []
        for b in boxes:
            m = np.zeros((h, w), np.uint8)
            m[b.y1:b.y2, b.x1:b.x2] = 1
            out.append(m)
        return out


class StubOrienter:
    def predict_probs(self, image):
        return np.array([0.95, 0.02, 0.02, 0.01])  # already upright


class ConfidentButInconsistentOrienter:
    """Simulates the real failure found via auto_verify's sibling-consistency
    audit: the 4-way head's documented 0-vs-180 blind spot flips one side of
    a spread independently of the other, CONFIDENTLY on both sides, so
    low_orientation_conf never fires for either. First call (side A) is a
    confident upright call; second call (side B) is an equally confident
    upside-down call -- exactly the shape of the real corpus failures
    (checked: e.g. 152112-0189, side A upright, side B genuinely upside
    down, both individually high-confidence)."""
    def __init__(self):
        self.calls = 0

    def predict_probs(self, image):
        self.calls += 1
        return (np.array([0.95, 0.02, 0.02, 0.01]) if self.calls == 1
                else np.array([0.02, 0.01, 0.96, 0.01]))


def test_two_folio_split_off_center():
    img, gx = _two_folio_image(gutter_x=230)
    cfg = PipelineConfig()
    pipe = FolioPipeline(cfg, segmenter=StubSegmenter(gx),
                         counter=StubCounter(), orienter=StubOrienter())
    res = pipe.process_image("vol/DSC_0013.JPG", img)

    assert res.error is None, res.error
    assert res.page_count == PageCount.TWO
    assert len(res.folios) == 2
    assert {f.label for f in res.folios} == {"A", "B"}

    # gutter found near the TRUE spine (230), NOT the midpoint (300)
    seam = np.array(res.gutter_seam)
    assert abs(float(np.median(seam)) - 230) <= 10
    assert abs(float(np.median(seam)) - 300) > 50   # legacy W//2 would be 300

    # crops exist and are non-trivial
    for f in res.folios:
        assert f.crop is not None and f.crop.size > 0

    # sidecar serialises cleanly (provenance)
    sc = res.sidecar()
    assert sc["page_count"] == "two_folios"
    assert sc["gutter_seam_summary"]["mean_x"] < 280


class _OneBoxSegmenter:
    """Detects the whole spread as ONE box (the under-segmentation case);
    segment() masks whatever boxes it is handed."""
    def detect(self, image, max_pages=2):
        h, w = image.shape[:2]
        return [PageBox(8, 8, w - 8, h - 8, 0.97)]
    def segment(self, image, boxes):
        h, w = image.shape[:2]
        out = []
        for b in boxes:
            m = np.zeros((h, w), np.uint8)
            m[b.y1:b.y2, b.x1:b.x2] = 1
            out.append(m)
        return out


def test_two_folio_split_when_detection_finds_one_box():
    """count==two but only one box detected -> still split into two folios."""
    img, gx = _two_folio_image(gutter_x=230)
    cfg = PipelineConfig()
    pipe = FolioPipeline(cfg, segmenter=_OneBoxSegmenter(),
                         counter=StubCounter(), orienter=StubOrienter())
    res = pipe.process_image("vol/spread.jpg", img)
    assert res.error is None, res.error
    assert len(res.folios) == 2
    assert {f.label for f in res.folios} == {"A", "B"}


def test_sibling_mismatch_flagged_when_one_side_confidently_flipped():
    """Regression test for the real failure found via an auto-verify audit:
    one side of a two-folio spread can be confidently (wrongly) flipped 180
    by the orientation head while the other side is confidently correct, and
    neither individually triggers low_orientation_conf. The pipeline's own
    sibling cross-check must catch this -- flagged for review, never
    auto-rotated (no validated signal for which side is actually wrong)."""
    img, gx = _two_folio_image(gutter_x=230)
    cfg = PipelineConfig()
    pipe = FolioPipeline(cfg, segmenter=StubSegmenter(gx),
                         counter=StubCounter(), orienter=ConfidentButInconsistentOrienter())
    res = pipe.process_image("vol/mismatch.jpg", img)
    assert res.error is None, res.error
    assert len(res.folios) == 2
    for f in res.folios:
        assert "sibling_orientation_mismatch" in f.review_reasons
        assert f.needs_review is True
        assert f.orientation_conf > 0.9   # confirms neither side was individually low-confidence


def test_sibling_match_not_flagged_for_genuinely_consistent_sides():
    img, gx = _two_folio_image(gutter_x=230)
    cfg = PipelineConfig()
    pipe = FolioPipeline(cfg, segmenter=StubSegmenter(gx),
                         counter=StubCounter(), orienter=StubOrienter())
    res = pipe.process_image("vol/ok.jpg", img)
    assert res.error is None, res.error
    for f in res.folios:
        assert "sibling_orientation_mismatch" not in f.review_reasons
