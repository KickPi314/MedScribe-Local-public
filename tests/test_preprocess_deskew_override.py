"""Phase 1's deskew override (run_pipeline(skew_override_deg=...)).

Synthetic pages only: drawn text lines on white, generated in memory.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.preprocess.config import load_config
from src.preprocess.ingest import PageImage
from src.preprocess.pipeline import run_pipeline
from src.preprocess.steps import rotate_image


def _page(angle_cw: float = 0.0) -> PageImage:
    """A white page of printed-looking text rows, content rotated clockwise."""
    h, w = 1100, 800
    img = np.full((h, w, 3), 255, np.uint8)
    for i, y in enumerate(range(120, 1000, 60)):
        cv2.putText(img, f"Line {i} of printed text for testing", (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.line(img, (60, 1030), (740, 1030), (30, 30, 30), 3)
    if angle_cw:
        img = rotate_image(img, -angle_cw)
    return PageImage(
        page_id="synthetic_override_p0", image=img, page_index=0,
        source_path=Path("synthetic.png"), source_kind="image",
        effective_dpi=(200.0, 200.0),
    )


def test_override_applies_exactly_the_supplied_angle_and_says_so():
    cfg = load_config()
    page = _page(2.0)
    res = run_pipeline(page, cfg, skew_override_deg=1.25, skew_override_reason="test")
    info = res.stage("deskew").info
    assert info["angle_source"] == "override"
    assert info["override_reason"] == "test"
    assert info["applied"] is True
    assert res.ctx["applied_skew_deg"] == 1.25
    # the deskew stage output is the channel-separated image rotated by exactly
    # the supplied angle -- no estimator contributed to it
    sep = res.stage("channel_separation").image
    assert np.array_equal(res.stage("deskew").image, rotate_image(sep, 1.25))
    # and every later stage ran on it, so the crops keep Phase 1's provenance
    assert res.stage("binarize").image.shape == sep.shape


def test_no_override_is_the_ordinary_estimated_run():
    cfg = load_config()
    page = _page(1.0)
    a = run_pipeline(page, cfg)
    b = run_pipeline(page, cfg, skew_override_deg=None)
    assert "skew_override_deg" not in a.ctx
    assert a.stage("deskew").info.get("angle_source") != "override"
    for sa, sb in zip(a.stages, b.stages):
        assert (sa.image is None) == (sb.image is None)
        if sa.image is not None:
            assert np.array_equal(sa.image, sb.image), sa.name
    # the result carries its config, so a later stage can re-run Phase 1
    assert a.config is cfg


def test_override_still_obeys_the_page_level_gates():
    cfg = load_config()
    max_angle = float(cfg.get("deskew", "max_angle_deg"))
    min_angle = float(cfg.get("deskew", "min_angle_deg"))
    page = _page(0.0)

    too_big = run_pipeline(page, cfg, skew_override_deg=max_angle + 1.0)
    info = too_big.stage("deskew").info
    assert info["applied"] is False and "max_angle_deg" in info["reason"]
    assert too_big.ctx.get("applied_skew_deg") is None

    tiny = run_pipeline(page, cfg, skew_override_deg=min_angle / 2.0)
    info = tiny.stage("deskew").info
    assert info["applied"] is False and "min_angle_deg" in info["reason"]
    assert np.array_equal(
        tiny.stage("deskew").image, tiny.stage("channel_separation").image
    )
