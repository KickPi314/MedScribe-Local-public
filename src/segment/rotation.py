"""Rotation recovery: re-anchor a page whose Phase 1 deskew left it un-anchorable.

Why this exists
---------------
Phase 1 deskews from Hough lines over the whole page (config/preprocess.toml,
``[deskew]``). On flatbed scans that is accurate to ~0.1 deg, and all 7 original
pages anchor soundly from it. Phone photos of a hand-held slip break it in a way
no single angle can fix: the paper bends, so the letterhead at the top and the
printed footer at the bottom sit at DIFFERENT angles (measured up to 2.4 deg
apart on one page). Hough follows the body and the footer, which leaves the
letterhead tilted in the deskewed frame, and the two anchors then disagree
vertically by more than ``[frame].max_anchor_y_residual_units`` -- the
``rejected`` frames.

The anchor frame is built from the letterhead, so it needs the LETTERHEAD's
orientation. This module measures it from the two anchor templates themselves
and hands that angle back to Phase 1 as a deskew override, so the page is
re-processed exactly as any other page is (same channel separation, CLAHE and
binarisation), only rotated to suit the frame. Choices and the alternatives that
were measured and rejected are written up in config/segment.toml under
``[rotation_recovery]``.

How the angle is measured
-------------------------
Rotate the page by each candidate angle and template-match both anchors; the
angle where the two correlation peaks are jointly highest is the one at which
the printed letterhead is level. Coarse over the whole range at reduced
resolution, then fine around the best coarse angle at full resolution.

What it deliberately does NOT use
---------------------------------
* The anchor pair's vertical offset. It looks like the obvious angle estimate,
  but the new scans include a second letterhead print whose doctor block sits
  0.04-0.08 anchor units higher relative to the wordmark; reading that offset as
  a rotation tilts a straight page by 2-4 deg.
* The ``[frame_check]`` landmarks. They stay an independent test of the frame
  built here, never an input to it.

Never guess
-----------
Returns ``ok=False`` with a reason, and no angle, when the best coarse angle is
at the edge of the searched range (the true orientation may lie outside it).
Everything downstream -- the anchor floors, the frame gates and the independent
frame check -- still has to pass on the re-processed page before any crop is
cut from it; this module only proposes the angle.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from ..preprocess.config import Config
from ..preprocess.steps import rotate_image
from .anchors import AnchorMatch, dpi_scale_for, match_anchor
from .config import ANCHOR_NAMES, template_specs


@dataclass
class RotationSearch:
    """Result of the letterhead-orientation search on one page."""

    ok: bool
    reason: str | None = None
    # The deskew angle that levels the letterhead, in Phase 1's convention
    # (positive = content rotated clockwise; rotate_image(img, angle) corrects).
    angle_deg: float | None = None
    # Sum of the two anchors' correlation peaks at that angle.
    joint_score: float | None = None
    # Per-anchor result at the chosen angle (fine stage, full resolution).
    anchor_scores: dict[str, float | None] = field(default_factory=dict)
    anchor_scales: dict[str, list[float] | None] = field(default_factory=dict)
    # [angle, joint score] samples, so the curve can be inspected in the manifest.
    coarse_curve: list[list[float]] = field(default_factory=list)
    fine_curve: list[list[float]] = field(default_factory=list)
    duration_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _params(cfg: Config) -> dict[str, float]:
    sec = "rotation_recovery"
    return {
        "range": float(cfg.get(sec, "angle_range_deg")),
        "coarse_step": float(cfg.get(sec, "coarse_step_deg")),
        "fine_step": float(cfg.get(sec, "fine_step_deg")),
        "downscale": float(cfg.get(sec, "coarse_downscale")),
        "coarse_hw": float(cfg.get(sec, "coarse_scale_halfwidth")),
        "coarse_ss": float(cfg.get(sec, "coarse_scale_step")),
        "fine_hw": float(cfg.get(sec, "fine_scale_halfwidth")),
        "fine_ss": float(cfg.get(sec, "fine_scale_step")),
    }


def _grid(lo: float, hi: float, step: float) -> list[float]:
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 4) for i in range(n + 1)]


def _match_both(
    gray: np.ndarray,
    cfg: Config,
    templates: dict[str, np.ndarray],
    hints: dict[str, tuple[float, float]],
    halfwidth: float,
    step: float,
) -> dict[str, AnchorMatch]:
    specs = template_specs(cfg)
    return {
        n: match_anchor(
            gray, templates[n], cfg, n, specs[n], hints[n],
            sweep_halfwidth=halfwidth, sweep_step=step,
        )
        for n in ANCHOR_NAMES
    }


def _joint(ms: dict[str, AnchorMatch]) -> float:
    return float(sum((m.score or 0.0) for m in ms.values()))


def search_letterhead_rotation(
    source_gray: np.ndarray,
    cfg: Config,
    page_dpi: tuple[float, float] | None,
    templates: dict[str, np.ndarray],
) -> RotationSearch:
    """Find the deskew angle at which both letterhead anchors match best.

    ``source_gray`` is the page's untouched luminance (NOT Phase 1's deskewed
    frame): the returned angle is absolute, ready to pass to
    ``run_pipeline(..., skew_override_deg=angle)``.
    """
    t0 = time.perf_counter()
    p = _params(cfg)
    ds = dpi_scale_for(cfg, page_dpi)
    rng, cstep = p["range"], p["coarse_step"]

    # --- coarse: whole range, reduced resolution ----------------------------
    d = p["downscale"]
    small = source_gray
    if d != 1.0:
        small = cv2.resize(
            source_gray, None, fx=d, fy=d, interpolation=cv2.INTER_AREA
        )
    small_hint = {n: (ds[0] * d, ds[1] * d) for n in ANCHOR_NAMES}
    coarse: list[tuple[float, dict[str, AnchorMatch]]] = []
    for a in _grid(-rng, rng, cstep):
        g = rotate_image(small, a) if a != 0.0 else small
        coarse.append((a, _match_both(g, cfg, templates, small_hint,
                                      p["coarse_hw"], p["coarse_ss"])))
    res = RotationSearch(
        ok=False,
        coarse_curve=[[a, round(_joint(ms), 4)] for a, ms in coarse],
    )
    best_a, best_ms = max(coarse, key=lambda t: _joint(t[1]))
    if abs(best_a) >= rng - 1e-9:
        res.reason = (
            f"the letterhead matches best at the edge of the searched range "
            f"({best_a:+.1f} deg of [rotation_recovery].angle_range_deg "
            f"{rng}); its true orientation may lie outside it, so no angle is "
            f"proposed"
        )
        res.duration_s = round(time.perf_counter() - t0, 3)
        return res

    # --- fine: around the best coarse angle, full resolution ----------------
    # Each anchor's sweep is re-centred on the scale the coarse stage found for
    # it, so the fine stage spends its sweep on precision rather than search.
    hints = {}
    for n, m in best_ms.items():
        f = m.sweep_factor if m.sweep_factor is not None else 1.0
        hints[n] = (ds[0] * f, ds[1] * f)
    fine: list[tuple[float, dict[str, AnchorMatch]]] = []
    for a in _grid(best_a - cstep, best_a + cstep, p["fine_step"]):
        g = rotate_image(source_gray, a) if a != 0.0 else source_gray
        fine.append((a, _match_both(g, cfg, templates, hints,
                                    p["fine_hw"], p["fine_ss"])))
    res.fine_curve = [[a, round(_joint(ms), 4)] for a, ms in fine]
    fa, fms = max(fine, key=lambda t: _joint(t[1]))
    res.ok = True
    res.angle_deg = float(fa) + 0.0  # normalise -0.0
    res.joint_score = round(_joint(fms), 4)
    res.anchor_scores = {n: m.score for n, m in fms.items()}
    res.anchor_scales = {
        n: (None if m.scale_x is None else [m.scale_x, m.scale_y])
        for n, m in fms.items()
    }
    res.duration_s = round(time.perf_counter() - t0, 3)
    return res
