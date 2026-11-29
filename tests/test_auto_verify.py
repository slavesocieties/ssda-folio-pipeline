"""Tests for tools/auto_verify.py's ground-truth-free checks.

tools/ isn't an installed package, so import the module directly by path
(it has no package-level dependents to worry about breaking)."""
import importlib.util
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "auto_verify", Path(__file__).resolve().parents[1] / "tools" / "auto_verify.py")
auto_verify = importlib.util.module_from_spec(_SPEC)
sys.modules["auto_verify"] = auto_verify
_SPEC.loader.exec_module(auto_verify)


def test_small_independent_skew_difference_is_not_a_mismatch():
    """Confirmed on the real corpus: two sides of the same spread can each
    apply up to +/- skew_max_deg (15, folio/config.py) of independent fine
    deskew and both be genuinely, visually upright. A ~15-23deg gap between
    them is exactly that -- not a defect."""
    assert auto_verify._rotation_mismatch(5.25, -9.88) is False    # real case, ~15deg
    assert auto_verify._rotation_mismatch(8.29, -15.0) is False    # real case, ~23deg
    assert auto_verify._rotation_mismatch(-14.85, 1.63) is False   # real case, ~16deg


def test_combined_max_skew_at_the_boundary():
    # two sides at opposite skew extremes: ~30deg gap, still legitimate
    assert auto_verify._rotation_mismatch(15.0, -15.0) is False
    # comfortably past what two independent +/-15deg corrections can produce
    assert auto_verify._rotation_mismatch(40.0, -40.0) is True


def test_near_180_offset_is_a_real_mismatch_not_an_excused_case():
    """A previous version of this check treated a ~180deg gap as possible
    'shared skew' and excused it -- that was wrong: two independent small
    skew corrections cannot produce a ~180deg gap, so this is exactly the
    genuine one-side-flipped-relative-to-its-sibling defect the check exists
    to catch."""
    assert auto_verify._rotation_mismatch(0.0, 180.0) is True
    assert auto_verify._rotation_mismatch(165.0, -15.0) is True


def test_identical_rotation_is_never_a_mismatch():
    assert auto_verify._rotation_mismatch(12.3, 12.3) is False
