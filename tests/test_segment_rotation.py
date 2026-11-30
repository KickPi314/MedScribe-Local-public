"""Rotation recovery and the frame-verification gate (src/segment).

Everything here runs on a DRAWN fake letterhead -- a made-up wordmark, doctor
block, vitals-label column and footer, plus scribbles standing in for
handwriting -- rotated by known angles. The template PNGs are cut from the
untilted drawing into pytest's tmp_path, and the real config/segment.toml is
re-pointed at them, so every gate, floor and tolerance under test is the
shipped value. No scan, no real letterhead asset, nothing under samples/ or
data/ is read.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocess.config import ConfigError, load_config
from src.preprocess.ingest import PageImage
from src.preprocess.pipeline import run_pipeline
from src.preprocess.steps import rotate_image, to_gray
from src.segment import pipeline as seg_pipeline
from src.segment.anchors import AnchorFrame, LandmarkCheck, load_templates, verify_frame
from src.segment.config import DEFAULT_SEGMENT_CONFIG_PATH, load_segment_config
from src.segment.pipeline import resolve_frame, segment_page
from src.segment.rotation import search_letterhead_rotation

H, W = 1400, 1000
DPI = (200.0, 200.0)
INK = (25, 25, 25)

# where each printed feature is drawn: (x0, x1, y0, y1) boxes the templates are
# cut from, i.e. the "reference_box_px" of the synthetic letterhead
LOGO_BOX = [40, 360, 80, 185]
REG_BOX = [540, 985, 70, 200]
VITALS_BOX = [745, 870, 228, 520]
FOOTER_BOX = [90, 915, 1235, 1370]


def _draw_letterhead(img: np.ndarray, *, reg: bool = True, footer: bool = True,
                     vitals_dy: int = 0) -> None:
    f = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, "Medicus", (55, 160), f, 2.3, INK, 6, cv2.LINE_AA)
    if reg:
        cv2.putText(img, "Dr. Example Person", (555, 115), f, 1.05, INK, 2, cv2.LINE_AA)
        cv2.putText(img, "M.B.B.S., D.C.H.", (735, 150), f, 0.75, INK, 2, cv2.LINE_AA)
        cv2.putText(img, "Paediatric Practice", (690, 182), f, 0.75, INK, 2, cv2.LINE_AA)
    for i, lab in enumerate(["Dt", "Wt", "T", "SpO2", "HR", "MAC"]):
        cv2.putText(img, lab + " :", (755, 262 + 46 * i + vitals_dy), f, 0.8, INK, 2,
                    cv2.LINE_AA)
    if footer:
        cv2.putText(img, "For appointment call 00000 00000", (260, 1262), f, 0.8, INK, 2,
                    cv2.LINE_AA)
        cv2.line(img, (100, 1282), (905, 1282), INK, 3)
        cv2.putText(img, "Example Road, Example Town 000000", (110, 1318), f, 0.75,
                    INK, 2, cv2.LINE_AA)
        cv2.putText(img, "Ph 000 0000000 | example.invalid", (110, 1352), f, 0.75, INK,
                    2, cv2.LINE_AA)


def _scribbles(img: np.ndarray, seed: int = 7) -> None:
    """Pen-like strokes in the body, standing in for handwriting."""
    rng = np.random.default_rng(seed)
    for row in range(14):
        y = 260 + row * 62
        x = 70 + int(rng.integers(0, 40))
        pts = []
        for k in range(40):
            pts.append((x + k * 15, y + int(10 * np.sin(k * 0.9 + row)) + int(rng.integers(-3, 4))))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (120, 40, 60), 2, cv2.LINE_AA)


def _canvas(**kw) -> np.ndarray:
    img = np.full((H, W, 3), 255, np.uint8)
    _draw_letterhead(img, **kw)
    _scribbles(img)
    return img


def _page(img: np.ndarray, angle_cw: float = 0.0, page_id: str = "synthetic_p0") -> PageImage:
    """Content rotated CLOCKWISE by angle_cw, as a tilted photo would be."""
    if angle_cw:
        img = rotate_image(img, -angle_cw)
    return PageImage(page_id=page_id, image=img, page_index=0,
                     source_path=Path("synthetic.png"), source_kind="image",
                     effective_dpi=DPI)


@pytest.fixture(scope="module")
def tpl_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synthetic_templates")
    gray = to_gray(_canvas())
    for name, (x0, x1, y0, y1) in {
        "logo.png": LOGO_BOX, "registration_block.png": REG_BOX,
        "check_vitals_labels.png": VITALS_BOX, "check_footer_block.png": FOOTER_BOX,
    }.items():
        ok, buf = cv2.imencode(".png", gray[y0:y1, x0:x1])
        assert ok
        (d / name).write_bytes(buf.tobytes())
    return d


def _scfg(tpl_dir: Path, **sections):
    """The shipped segment config, re-pointed at the synthetic letterhead."""
    base = load_segment_config()
    tpl = base.section("templates")
    fc = base.section("frame_check")
    over = {
        "templates": {
            "dir": str(tpl_dir), "source_page_id": "synthetic_reference",
            "reference_dpi": list(DPI), "reference_shape_hw": [H, W],
            "logo": {**tpl["logo"], "reference_box_px": LOGO_BOX},
            "registration_block": {**tpl["registration_block"], "reference_box_px": REG_BOX},
        },
        "frame_check": {
            "vitals_labels": {**fc["vitals_labels"], "reference_box_px": VITALS_BOX},
            "footer_block": {**fc["footer_block"], "reference_box_px": FOOTER_BOX},
        },
    }
    for sec, kv in sections.items():
        over.setdefault(sec, {}).update(kv)
    return base.with_overrides(over)


def _pcfg(**deskew):
    cfg = load_config()
    return cfg.with_overrides({"deskew": deskew}) if deskew else cfg


# ---------------------------------------------------------------------------
# the angle search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 3.0, -2.5])
def test_search_finds_the_letterhead_orientation(tpl_dir, angle):
    scfg = _scfg(tpl_dir)
    gray = to_gray(_page(_canvas(), angle).image)
    res = search_letterhead_rotation(gray, scfg, DPI, load_templates(scfg))
    assert res.ok, res.reason
    # the fine grid is 0.25 deg; allow one step
    assert abs(res.angle_deg - angle) <= 0.25 + 1e-9
    assert all(s is not None and s > 0.8 for s in res.anchor_scores.values())
    assert len(res.coarse_curve) == 13 and res.fine_curve


def test_search_refuses_when_the_peak_is_at_the_range_edge(tpl_dir):
    scfg = _scfg(tpl_dir, rotation_recovery={"angle_range_deg": 2.0})
    gray = to_gray(_page(_canvas(), 4.5).image)
    res = search_letterhead_rotation(gray, scfg, DPI, load_templates(scfg))
    assert not res.ok and res.angle_deg is None
    assert "edge of the searched range" in res.reason


# ---------------------------------------------------------------------------
# the decision: ordinary path first, recovery only when it is needed
# ---------------------------------------------------------------------------


def test_a_sound_page_never_reaches_recovery(tpl_dir, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("rotation recovery ran on a page that anchored soundly")

    monkeypatch.setattr(seg_pipeline, "search_letterhead_rotation", boom)
    scfg = _scfg(tpl_dir)
    pcfg = _pcfg()
    page = _page(_canvas())
    pres = run_pipeline(page, pcfg)
    r = resolve_frame(page, pres, scfg)
    assert r.outcome == "phase1_verified"
    assert [a.path for a in r.attempts] == ["phase1_deskew"]
    assert r.frame.ok and r.frame.source == "two_anchor"

    # and segment_page cuts its crops from the ordinary Phase 1 image
    res = segment_page(page, pres, scfg)
    assert res.anchored and res.frame_resolution["outcome"] == "phase1_verified"
    box = res.region("vitals_column").box_px
    src = pres.stage("binarize").image
    assert np.array_equal(res.region("vitals_column").image,
                          src[box[2]:box[3], box[0]:box[1]])


def test_tilted_page_is_recovered_and_verified(tpl_dir):
    scfg = _scfg(tpl_dir)
    # method "none": Phase 1 measures but does not rotate, so the ordinary path
    # sees the full tilt -- the situation recovery exists for
    pcfg = _pcfg(method="none")
    page = _page(_canvas(), 3.5)
    pres = run_pipeline(page, pcfg)
    r = resolve_frame(page, pres, scfg)
    assert not r.attempts[0].verified
    assert r.outcome == "recovered", r.attempts[-1].problems
    rec = r.accepted
    assert rec.path == "rotation_recovery"
    assert abs(rec.deskew_angle_deg - 3.5) <= 0.25 + 1e-9
    assert r.frame.ok and r.frame.source == "two_anchor:rotation_recovered"
    for c in rec.checks:
        assert c.found and c.within_tolerance, c
    # the re-run is a real Phase 1 run with the override recorded
    info = rec.presult.stage("deskew").info
    assert info["angle_source"] == "override" and info["applied"]

    res = segment_page(page, pres, scfg)
    assert res.anchored
    assert res.frame_resolution["outcome"] == "recovered"
    assert all(r_.geometry_ok for r_ in res.regions)
    # crops come from the RE-PROCESSED page, not from the first Phase 1 run
    box = res.region("vitals_column").box_px
    src2 = rec.presult.stage("binarize").image
    assert np.array_equal(res.region("vitals_column").image,
                          src2[box[2]:box[3], box[0]:box[1]])


def test_unverifiable_two_anchor_frame_is_refused(tpl_dir):
    scfg = _scfg(tpl_dir)
    page = _page(_canvas(footer=False))
    pres = run_pipeline(page, _pcfg())
    r = resolve_frame(page, pres, scfg)
    assert r.attempts[0].frame.source == "two_anchor"   # built ...
    assert not r.attempts[0].verified                   # ... but not checkable
    assert r.outcome == "refused"
    assert not r.frame.ok and r.frame.source.startswith("unverified:")
    assert "footer_block" in r.frame.reason

    res = segment_page(page, pres, scfg)
    assert not res.anchored and res.regions == []


def test_single_anchor_frame_that_fails_its_check_is_refused(tpl_dir):
    # doctor block absent -> single_anchor:logo; vitals labels moved 60 px, so
    # the frame is demonstrably off where the vitals crops would be cut
    scfg = _scfg(tpl_dir)
    page = _page(_canvas(reg=False, vitals_dy=60))
    pres = run_pipeline(page, _pcfg())
    r = resolve_frame(page, pres, scfg)
    assert r.attempts[0].frame.source == "single_anchor:logo"
    assert r.outcome == "refused"
    assert r.frame.source == "unverified:single_anchor:logo"
    assert not r.frame.ok


def test_refuse_unverified_false_keeps_the_old_warn_only_behaviour(tpl_dir):
    scfg = _scfg(tpl_dir, frame_check={"refuse_unverified": False})
    page = _page(_canvas(footer=False))
    pres = run_pipeline(page, _pcfg())
    r = resolve_frame(page, pres, scfg)
    assert r.outcome == "unverified_kept"
    assert r.frame.ok and r.frame.source == "two_anchor"


def test_recovery_disabled_means_no_second_attempt(tpl_dir):
    scfg = _scfg(tpl_dir, rotation_recovery={"enabled": False})
    page = _page(_canvas(), 3.5)
    pres = run_pipeline(page, _pcfg(method="none"))
    r = resolve_frame(page, pres, scfg)
    assert [a.path for a in r.attempts] == ["phase1_deskew"]
    assert r.outcome == "refused" and not r.frame.ok


# ---------------------------------------------------------------------------
# the gate itself, and its config validation
# ---------------------------------------------------------------------------


def _chk(name, found=True, resid=0.01, tol=0.03):
    return LandmarkCheck(
        name=name, found=found, reason=None if found else "not found",
        residual_px=None if not found else resid * 1000,
        residual_units=None if not found else resid, tolerance_units=tol,
        within_tolerance=None if not found else resid <= tol,
    )


def test_verify_frame_requires_every_named_landmark():
    scfg = load_segment_config()
    ok_frame = AnchorFrame(ok=True, source="two_anchor", origin_x=0, origin_y=0,
                           span_px=1000.0, scale=1.0)
    good = [_chk("vitals_labels"), _chk("footer_block", resid=0.1, tol=0.16)]
    assert verify_frame(ok_frame, good, scfg) == (True, [])

    v, why = verify_frame(ok_frame, [_chk("vitals_labels")], scfg)
    assert not v and "'footer_block' was not checked" in why[0]
    v, why = verify_frame(ok_frame, [_chk("vitals_labels", found=False), good[1]], scfg)
    assert not v and "not located" in why[0]
    v, why = verify_frame(ok_frame, [_chk("vitals_labels", resid=0.05), good[1]], scfg)
    assert not v and "tolerance" in why[0]
    v, why = verify_frame(AnchorFrame(ok=False, source="unanchored", reason="x"), good, scfg)
    assert not v


def _write_cfg(tmp_path: Path, old: str, new: str) -> Path:
    text = DEFAULT_SEGMENT_CONFIG_PATH.read_text(encoding="utf-8")
    assert text.count(old) == 1
    p = tmp_path / "segment.toml"
    p.write_text(text.replace(old, new), encoding="utf-8")
    return p


def test_config_rejects_an_unknown_required_landmark(tmp_path):
    p = _write_cfg(tmp_path, 'required_landmarks = ["vitals_labels", "footer_block"]',
                   'required_landmarks = ["vitals_labels", "no_such_landmark"]')
    with pytest.raises(ConfigError, match="no_such_landmark"):
        load_segment_config(p)


def test_config_rejects_a_gate_that_could_never_pass(tmp_path):
    text = DEFAULT_SEGMENT_CONFIG_PATH.read_text(encoding="utf-8")
    head, tail = text.split("[frame_check]", 1)
    tail = tail.replace("enabled = true", "enabled = false", 1)
    p = tmp_path / "segment.toml"
    p.write_text(head + "[frame_check]" + tail, encoding="utf-8")
    with pytest.raises(ConfigError, match="refuse_unverified"):
        load_segment_config(p)
