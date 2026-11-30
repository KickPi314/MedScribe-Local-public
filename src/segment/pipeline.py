"""Phase 2 orchestration: ingest -> Phase 1 pipeline -> anchor -> crop -> split.

Dump layout mirrors Phase 1's ``data/dumps/<page_id>/``::

    data/segments/<page_id>/header_strip.png
                           /vitals_column.png
                           /...
                           /prescription_block.png
                           /prescription_block_line_0.png
                           /overlay.png
                           /manifest.json

PHI: directories and manifests are keyed on ``page_id`` (a content hash) only.
No source filename, no patient name, ever -- same rule as Phase 1, and
``data/segments/`` is gitignored for the same reason ``data/dumps/`` is.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..preprocess.config import Config, ConfigError, PROJECT_ROOT
from ..preprocess.config import STEP_NAMES
from ..preprocess.ingest import PageImage
from ..preprocess.pipeline import PipelineResult, _write_png, run_pipeline
from ..preprocess.steps import to_gray
from .anchors import (
    AnchorFrame,
    AnchorMatch,
    LandmarkCheck,
    build_frame,
    check_landmarks,
    deskewed_source_gray,
    dpi_scale_for,
    load_templates,
    match_anchor,
    match_anchors,
    verify_frame,
)
from .config import ANCHOR_NAMES, template_specs
from .lines import LineBand, split_lines
from .regions import RegionCrop, crop_regions
from .rotation import RotationSearch, search_letterhead_rotation

DEFAULT_SEGMENT_ROOT = PROJECT_ROOT / "data" / "segments"

PRESCRIPTION_REGION = "prescription_block"


@dataclass
class SegmentResult:
    page_id: str
    source_shape_hw: list[int]
    effective_dpi: list[float] | None
    crop_source_stage: str
    anchors: dict[str, AnchorMatch] = field(default_factory=dict)
    frame: AnchorFrame | None = None
    checks: list[LandmarkCheck] = field(default_factory=list)
    regions: list[RegionCrop] = field(default_factory=list)
    lines: list[LineBand] = field(default_factory=list)
    line_info: dict[str, Any] = field(default_factory=dict)
    line_dumps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    # How the frame was arrived at: which attempts ran, which was accepted, and
    # why (see resolve_frame). Written to the manifest as "frame_resolution".
    frame_resolution: dict[str, Any] = field(default_factory=dict)

    @property
    def anchored(self) -> bool:
        return self.frame is not None and self.frame.ok

    def region(self, name: str) -> RegionCrop | None:
        for r in self.regions:
            if r.name == name:
                return r
        return None


# ---------------------------------------------------------------------------
# choosing the image the crops come from
# ---------------------------------------------------------------------------


def _crop_source(presult: PipelineResult, cfg: Config) -> tuple[np.ndarray, str, list[str]]:
    """Pick the Phase 1 stage image that region crops are cut from.

    It must be a stage that runs *before* Phase 1's ``crop`` step: ``crop``
    changes the pixel frame (it removes the header band), so cutting anchor-frame
    boxes out of the Phase 1 *final* image would shift every one of them by the
    header crop. Everything from ``deskew`` onwards shares one frame -- the
    deskewed page at full size -- which is the frame the anchors are matched in.
    """
    want = str(cfg.get("source", "stage"))
    order = [s.name for s in presult.stages]
    if want not in STEP_NAMES:
        raise ConfigError(
            f"[source].stage {want!r} is not a Phase 1 step; choose one of "
            f"{[s for s in STEP_NAMES if s != 'crop']}"
        )
    if want == "crop":
        raise ConfigError(
            "[source].stage may not be 'crop': the crop step changes the pixel "
            "frame the anchors were matched in"
        )
    if "crop" in order and order.index(want) > order.index("crop"):
        raise ConfigError(
            f"[source].stage {want!r} runs after Phase 1's 'crop' step in "
            f"[steps].order, so its pixel frame no longer matches the anchors"
        )

    notes: list[str] = []
    stage = presult.stage(want)
    if stage is not None and stage.enabled and stage.image is not None:
        return stage.image, want, notes

    # Configured stage is switched off: fall back to the last enabled stage
    # before 'crop' and say so, rather than silently using a different image.
    fallback = None
    for s in presult.stages:
        if s.name == "crop":
            break
        if s.image is not None:
            fallback = s
    if fallback is None:
        raise ConfigError(
            f"[source].stage {want!r} produced no image and no earlier Phase 1 "
            f"stage did either"
        )
    notes.append(
        f"[source].stage {want!r} is disabled in the preprocess config; region "
        f"crops were cut from {fallback.name!r} instead"
    )
    return fallback.image, fallback.name, notes


# ---------------------------------------------------------------------------
# deciding the frame: Phase 1's deskew first, rotation recovery second
# ---------------------------------------------------------------------------

PATH_PHASE1 = "phase1_deskew"
PATH_RECOVERY = "rotation_recovery"
RECOVERED_SOURCE_SUFFIX = ":rotation_recovered"


@dataclass
class FrameAttempt:
    """One way of anchoring a page, and what the independent check said."""

    path: str
    presult: PipelineResult | None
    gray: np.ndarray | None
    anchors: dict[str, AnchorMatch]
    frame: AnchorFrame
    checks: list[LandmarkCheck]
    verified: bool
    problems: list[str]
    deskew_angle_deg: float | None = None
    search: RotationSearch | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "deskew_angle_deg": (
                None if self.deskew_angle_deg is None
                else round(float(self.deskew_angle_deg), 3)
            ),
            "frame": self.frame.as_dict(),
            "anchors": {k: v.as_dict() for k, v in self.anchors.items()},
            "frame_check": [c.as_dict() for c in self.checks],
            "verified": self.verified,
            "problems": self.problems,
            "rotation_search": None if self.search is None else self.search.as_dict(),
        }


@dataclass
class FrameResolution:
    attempts: list[FrameAttempt]
    accepted: FrameAttempt | None
    frame: AnchorFrame
    # "phase1_verified"   -- the ordinary path, verified; recovery never ran
    # "recovered"         -- Phase 1's frame was unusable, recovery's verified
    # "phase1_degraded"   -- recovery failed, but Phase 1's (single-anchor)
    #                        frame did verify
    # "refused"           -- no attempt produced a verified frame
    # "unverified_kept"   -- [frame_check].refuse_unverified = false: the old
    #                        warn-only behaviour
    outcome: str

    @property
    def reported(self) -> FrameAttempt:
        """The attempt whose anchors/checks are shown: the accepted one, else
        the last one that got as far as building a frame, else Phase 1's."""
        if self.accepted is not None:
            return self.accepted
        for a in reversed(self.attempts):
            if a.frame.ok:
                return a
        return self.attempts[0]

    def summary(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "accepted_path": None if self.accepted is None else self.accepted.path,
            "attempts": [a.summary() for a in self.attempts],
        }


def _attempt_phase1(page: PageImage, presult: PipelineResult, gray: np.ndarray,
                    cfg: Config, templates) -> FrameAttempt:
    """The ordinary path, unchanged: anchors on Phase 1's deskewed frame."""
    anchors = match_anchors(
        gray, cfg, page.effective_dpi, templates=templates, page_id=page.page_id
    )
    frame = build_frame(anchors, cfg)
    checks: list[LandmarkCheck] = []
    if frame.ok:
        checks = check_landmarks(gray, frame, cfg, page.effective_dpi, templates=templates)
    verified, problems = verify_frame(frame, checks, cfg)
    return FrameAttempt(
        path=PATH_PHASE1, presult=presult, gray=gray, anchors=anchors,
        frame=frame, checks=checks, verified=verified, problems=problems,
        deskew_angle_deg=presult.ctx.get("applied_skew_deg"),
    )


def _recovery_gates(cfg: Config) -> dict[str, Any]:
    sec = "rotation_recovery"
    return {
        "min_scale": float(cfg.get(sec, "min_scale")),
        "max_scale": float(cfg.get(sec, "max_scale")),
        "max_anchor_y_residual_units": float(cfg.get(sec, "max_anchor_y_residual_units")),
        "allow_single_anchor": bool(cfg.get(sec, "allow_single_anchor")),
    }


def _attempt_recovery(page: PageImage, presult: PipelineResult, cfg: Config,
                      templates, why: str) -> FrameAttempt:
    """Measure the letterhead's orientation, re-run Phase 1 with it, re-anchor."""

    def failed(reason: str, search: RotationSearch | None = None) -> FrameAttempt:
        return FrameAttempt(
            path=PATH_RECOVERY, presult=None, gray=None, anchors={},
            frame=AnchorFrame(ok=False, source="recovery_failed", reason=reason),
            checks=[], verified=False, problems=[reason], search=search,
        )

    pcfg = presult.config
    if pcfg is None:
        return failed(
            "the Phase 1 result does not carry its preprocess config, so Phase 1 "
            "cannot be re-run with a different deskew angle"
        )
    search = search_letterhead_rotation(
        to_gray(page.image), cfg, page.effective_dpi, templates
    )
    if not search.ok:
        return failed(f"rotation search: {search.reason}", search)

    presult2 = run_pipeline(
        page, pcfg, dump_dir=None,
        skew_override_deg=search.angle_deg,
        skew_override_reason=f"Phase 2 rotation recovery ({why})",
    )
    dstage = presult2.stage("deskew")
    min_angle = float(pcfg.get("deskew", "min_angle_deg"))
    if (dstage is None or not dstage.enabled) and abs(search.angle_deg) >= min_angle:
        return failed(
            "Phase 1's deskew step is disabled, so the recovered angle cannot be "
            "applied", search,
        )
    if dstage is not None and dstage.enabled and not dstage.info.get("applied") \
            and abs(search.angle_deg) >= min_angle:
        return failed(
            f"Phase 1 refused the recovered deskew angle {search.angle_deg:+.2f} "
            f"deg ({dstage.info.get('reason')})", search,
        )
    gray2 = deskewed_source_gray(page, presult2)

    # Re-match on the re-processed page itself, each anchor's sweep centred on
    # the scale the search measured for it: a phone photo's magnification is
    # not predicted by its dpi metadata.
    specs = template_specs(cfg)
    hw = float(cfg.get("rotation_recovery", "fine_scale_halfwidth"))
    ss = float(cfg.get("rotation_recovery", "fine_scale_step"))
    src_page_id = str(cfg.get("templates", "source_page_id"))
    ds = dpi_scale_for(cfg, page.effective_dpi)
    anchors = {}
    for n in ANCHOR_NAMES:
        hint = search.anchor_scales.get(n) or [ds[0], ds[1]]
        anchors[n] = match_anchor(
            gray2, templates[n], cfg, n, specs[n], (hint[0], hint[1]),
            is_template_source=(page.page_id == src_page_id),
            sweep_halfwidth=hw, sweep_step=ss,
        )
    frame = build_frame(anchors, cfg, gates=_recovery_gates(cfg))
    if frame.ok:
        frame.source = frame.source + RECOVERED_SOURCE_SUFFIX
        frame.reason = (
            (frame.reason + "; " if frame.reason else "")
            + f"anchored after rotation recovery: Phase 1 re-run with the "
            f"letterhead's measured orientation, deskew {search.angle_deg:+.2f} deg"
        )
    checks: list[LandmarkCheck] = []
    if frame.ok:
        hint = (frame.scale, frame.scale) if bool(
            cfg.get("rotation_recovery", "landmark_scale_from_frame")
        ) else None
        checks = check_landmarks(
            gray2, frame, cfg, page.effective_dpi, templates=templates, scale_hint=hint
        )
    verified, problems = verify_frame(frame, checks, cfg)
    return FrameAttempt(
        path=PATH_RECOVERY, presult=presult2, gray=gray2, anchors=anchors,
        frame=frame, checks=checks, verified=verified, problems=problems,
        deskew_angle_deg=presult2.ctx.get("applied_skew_deg"), search=search,
    )


def _refusal(attempt: FrameAttempt, recovery: FrameAttempt | None) -> AnchorFrame:
    """The frame reported when no attempt verified. Never ``ok``."""
    f = attempt.frame
    parts = []
    if f.ok:
        parts.append(
            f"the {f.source} frame failed its independent check: "
            + "; ".join(attempt.problems)
        )
    else:
        parts.append(f.reason or f.source)
    if recovery is not None and recovery is not attempt:
        parts.append("rotation recovery: " + "; ".join(recovery.problems))
    reason = (
        "; ".join(parts)
        + ". Refusing the page rather than cutting crops from an unverified frame "
        "(spec section 1.3)"
    )
    return AnchorFrame(
        ok=False,
        source=f.source if not f.ok else f"unverified:{f.source}",
        reason=reason,
        origin_x=f.origin_x,
        origin_y=f.origin_y,
        span_px=f.span_px,
        scale=f.scale,
        anchor_y_residual_px=f.anchor_y_residual_px,
        anchors_used=list(f.anchors_used),
    )


def resolve_frame(
    page: PageImage,
    presult: PipelineResult,
    cfg: Config,
    templates: dict[str, np.ndarray] | None = None,
    gray: np.ndarray | None = None,
) -> FrameResolution:
    """Anchor one page: the ordinary path first, rotation recovery only if needed.

    The ordinary path is exactly the pre-recovery behaviour -- anchors matched on
    Phase 1's deskewed page, ``[frame]`` gates, ``[frame_check]`` landmarks.
    When it yields a two-anchor frame that its independent check verifies, it is
    used as is and NOTHING else runs, so a page that anchored soundly before
    anchors identically now, and its crops are byte-identical.

    Otherwise, when ``[rotation_recovery].enabled``, the page is re-anchored
    after re-running Phase 1 with the letterhead's measured orientation. A frame
    is only ever used if its independent check verifies it; with
    ``[frame_check].refuse_unverified`` (the default) a page with no verified
    frame is refused outright instead of being cropped from a frame known to be
    off or impossible to check.
    """
    templates = templates if templates is not None else load_templates(cfg)
    if gray is None:
        gray = deskewed_source_gray(page, presult)
    a0 = _attempt_phase1(page, presult, gray, cfg, templates)
    if a0.verified and a0.frame.source == "two_anchor":
        return FrameResolution([a0], a0, a0.frame, "phase1_verified")

    attempts = [a0]
    recovery = None
    # With the check switched off nothing can be verified, so a recovered frame
    # could never be accepted; do not spend the search on it.
    if bool(cfg.get("rotation_recovery", "enabled")) and bool(
        cfg.get("frame_check", "enabled")
    ):
        why = (
            f"Phase 1 frame {a0.frame.source}"
            + (": " + "; ".join(a0.problems) if a0.problems else "")
        )
        recovery = _attempt_recovery(page, presult, cfg, templates, why[:300])
        attempts.append(recovery)
        if recovery.verified:
            return FrameResolution(attempts, recovery, recovery.frame, "recovered")
    if a0.verified:
        # e.g. a single-anchor frame the landmarks confirm, after recovery could
        # not produce a two-anchor one
        return FrameResolution(attempts, a0, a0.frame, "phase1_degraded")
    if not bool(cfg.get("frame_check", "refuse_unverified")):
        accepted = a0 if a0.frame.ok else None
        return FrameResolution(attempts, accepted, a0.frame, "unverified_kept")
    res = FrameResolution(attempts, None, a0.frame, "refused")
    res.frame = _refusal(res.reported, recovery)
    return res


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------


def segment_page(
    page: PageImage,
    presult: PipelineResult,
    cfg: Config,
    dump_dir: Path | None = None,
    templates: dict[str, np.ndarray] | None = None,
    keep_images: bool = True,
) -> SegmentResult:
    """Anchor, crop and line-split one page.

    ``presult`` is the Phase 1 :func:`~src.preprocess.pipeline.run_pipeline`
    result for the same page, run with ``keep_stage_images=True``.
    """
    t0 = time.perf_counter()
    src_img, src_stage, notes = _crop_source(presult, cfg)

    res = SegmentResult(
        page_id=page.page_id,
        source_shape_hw=list(presult.source_shape),
        effective_dpi=(
            [round(page.effective_dpi[0], 1), round(page.effective_dpi[1], 1)]
            if page.effective_dpi
            else None
        ),
        crop_source_stage=src_stage,
        warnings=list(notes),
    )

    gray = deskewed_source_gray(page, presult)
    if gray.shape[:2] != src_img.shape[:2]:
        # Would mean a Phase 1 step changed the frame before 'crop'. Refuse
        # rather than cut boxes out of a mismatched image.
        res.warnings.append(
            f"anchor frame {gray.shape[:2]} and crop source {src_img.shape[:2]} "
            f"have different shapes; refusing to segment this page"
        )
        res.duration_s = time.perf_counter() - t0
        return res

    templates = templates if templates is not None else load_templates(cfg)
    resolution = resolve_frame(page, presult, cfg, templates=templates, gray=gray)
    shown = resolution.reported
    res.anchors = shown.anchors
    res.frame = resolution.frame
    # Independent check: printed landmarks the frame did not use. Reported,
    # never fed back to adjust the frame (same rule as Phase 1's crosscheck).
    res.checks = shown.checks
    res.frame_resolution = resolution.summary()

    if shown.path == PATH_RECOVERY and shown.presult is not None:
        # Crops, overlay and line split all come from the re-processed page.
        src_img, src_stage, notes = _crop_source(shown.presult, cfg)
        res.crop_source_stage = src_stage
        res.warnings.extend(notes)
        gray = shown.gray
        first = resolution.attempts[0]
        if resolution.outcome == "recovered":
            res.warnings.append(
                f"rotation recovery: Phase 1's deskew ({_fmt_angle(first.deskew_angle_deg)}) "
                f"gave no verified frame ({'; '.join(first.problems)}); the page was "
                f"re-processed with the letterhead's measured orientation "
                f"({_fmt_angle(shown.deskew_angle_deg)})"
            )
        if gray.shape[:2] != src_img.shape[:2]:
            res.warnings.append(
                f"anchor frame {gray.shape[:2]} and crop source {src_img.shape[:2]} "
                f"have different shapes; refusing to segment this page"
            )
            res.frame = AnchorFrame(
                ok=False, source="refused:shape_mismatch",
                reason="recovered anchor frame and crop source differ in shape",
            )

    for name in ANCHOR_NAMES:
        m = res.anchors.get(name)
        if m is not None and not m.found:
            res.warnings.append(f"anchor {name!r} not located: {m.reason}")
    if not res.frame.ok:
        res.warnings.append(f"page not anchored: {res.frame.reason}")
        res.duration_s = time.perf_counter() - t0
        if dump_dir is not None:
            _dump(dump_dir, page, cfg, res, src_img, gray)
        return res
    if res.frame.source.startswith("single_anchor"):
        res.warnings.append(f"degraded frame: {res.frame.reason}")

    for c in res.checks:
        if not c.found:
            res.warnings.append(
                f"frame-check landmark {c.name!r} not located, so the frame is "
                f"unverified there: {c.reason}"
            )
        elif c.within_tolerance is False:
            res.warnings.append(
                f"frame-check landmark {c.name!r} sits {c.residual_px:.0f}px "
                f"({c.residual_units:.3f} anchor units, tolerance "
                f"{c.tolerance_units:.3f}) from where the frame predicts it; "
                f"region boxes near it are off by about that much"
            )

    res.regions = crop_regions(
        src_img, res.frame, cfg, keep_images=True, checks=res.checks
    )

    presc = res.region(PRESCRIPTION_REGION)
    if presc is not None and presc.image is not None and presc.geometry_ok:
        res.lines, res.line_info = split_lines(
            presc.image,
            cfg,
            res.frame.span_px,
            block_x0_px=presc.box_px[0],
            origin_x=res.frame.origin_x,
        )
        if not res.line_info.get("split_ok"):
            res.warnings.append(
                f"prescription line split not trustworthy: "
                f"{res.line_info.get('reason', 'unknown')}"
            )

    if dump_dir is not None:
        _dump(dump_dir, page, cfg, res, src_img, gray)

    if not keep_images:
        for r in res.regions:
            r.image = None

    res.duration_s = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------------------
# dumping
# ---------------------------------------------------------------------------


def _dump(
    dump_dir: Path,
    page: PageImage,
    cfg: Config,
    res: SegmentResult,
    src_img: np.ndarray,
    gray: np.ndarray,
) -> None:
    dump_dir = Path(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    dump_max = int(cfg.get("dump", "max_long_edge"))

    for r in res.regions:
        if r.image is None:
            continue
        name = f"{r.name}.png"
        _write_png(dump_dir / name, r.image, dump_max)
        r.dump = name

    presc = res.region(PRESCRIPTION_REGION)
    # Only write per-line crops when the split is trustworthy. An untrustworthy
    # split still gets its bands recorded in the manifest with the reason, so the
    # operator can see what happened -- but a directory full of line_N.png files
    # would read as a finished answer.
    if presc is not None and presc.image is not None and res.line_info.get("split_ok"):
        for band in res.lines:
            fname = f"{PRESCRIPTION_REGION}_line_{band.index}.png"
            _write_png(dump_dir / fname, presc.image[band.y0 : band.y1], dump_max)
            res.line_dumps.append(fname)

    if bool(cfg.get("dump", "overlay")):
        ov = _overlay(gray, res, cfg)
        if ov is not None:
            _write_png(dump_dir / "overlay.png", ov, int(cfg.get("dump", "overlay_max_long_edge")))

    (dump_dir / "manifest.json").write_text(
        json.dumps(_manifest(page, cfg, res), indent=2), encoding="utf-8"
    )


def _ref_span(cfg: Config) -> float:
    from .anchors import reference_span

    return reference_span(cfg)


_OVERLAY_COLOURS = {
    "header_strip": (0, 160, 255),
    "date_row": (255, 200, 0),
    "vitals_column": (0, 200, 0),
    "complaints_block": (255, 120, 0),
    "diagnosis_line": (200, 0, 200),
    "investigations_margin": (0, 200, 200),
    "prescription_block": (255, 0, 0),
}


def _overlay(gray: np.ndarray, res: SegmentResult, cfg: Config) -> np.ndarray | None:
    """Anchor and region boxes drawn on the deskewed page, for eyeball checking.

    This is the artefact that makes the region numbers in config/segment.toml
    reviewable: the operator edits a box, re-runs, and looks at the overlay.
    """
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for name in ANCHOR_NAMES:
        m = res.anchors.get(name)
        if m is None or m.x is None:
            continue
        colour = (0, 255, 0) if m.found else (0, 0, 255)
        cv2.rectangle(bgr, (m.x, m.y), (m.x + m.w, m.y + m.h), colour, 3)
        cv2.putText(
            bgr,
            f"{name} {m.score:.3f}/{m.peak_ratio:.2f}{'' if m.found else ' REJECTED'}",
            (m.x, max(m.y - 8, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            colour,
            2,
            cv2.LINE_AA,
        )
    # Frame-check landmarks: predicted position (dashed-looking thin box) vs
    # measured position. A visible gap between the two IS the frame error.
    for c in res.checks:
        if c.predicted_x is None:
            continue
        spec = cfg.section("frame_check").get(c.name)
        if not isinstance(spec, dict):
            continue
        rx0, rx1, ry0, ry1 = spec["reference_box_px"]
        pw = int(round((float(rx1) - float(rx0)) * (res.frame.span_px / _ref_span(cfg))))
        ph = int(round((float(ry1) - float(ry0)) * (res.frame.span_px / _ref_span(cfg))))
        px, py = int(round(c.predicted_x)), int(round(c.predicted_y))
        cv2.rectangle(bgr, (px, py), (px + pw, py + ph), (140, 140, 140), 2)
        if c.found and c.measured_x is not None:
            cv2.rectangle(
                bgr,
                (c.measured_x, c.measured_y),
                (c.measured_x + pw, c.measured_y + ph),
                (0, 140, 255),
                2,
            )
            cv2.putText(
                bgr,
                f"check {c.name} resid={c.residual_px:.0f}px",
                (c.measured_x, max(c.measured_y - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )
    for r in res.regions:
        if r.box_px is None:
            continue
        x0, x1, y0, y1 = r.box_px
        colour = _OVERLAY_COLOURS.get(r.name, (128, 128, 128))
        cv2.rectangle(bgr, (x0, y0), (x1, y1), colour, 3)
        cv2.putText(
            bgr,
            r.name,
            (x0 + 6, y0 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            colour,
            2,
            cv2.LINE_AA,
        )
    presc = res.region(PRESCRIPTION_REGION)
    if presc is not None and presc.box_px is not None and res.line_info.get("split_ok"):
        px0, px1, py0, _py1 = presc.box_px
        for band in res.lines:
            cv2.line(bgr, (px0, py0 + band.y0), (px1, py0 + band.y0), (255, 255, 0), 2)
            cv2.line(bgr, (px0, py0 + band.y1), (px1, py0 + band.y1), (255, 255, 0), 2)
    # Only pages that did NOT anchor on the ordinary path get a banner, so an
    # ordinary page's overlay is unchanged by the recovery machinery.
    outcome = res.frame_resolution.get("outcome")
    if outcome and outcome != "phase1_verified":
        attempts = res.frame_resolution.get("attempts") or []
        angles = ", ".join(
            f"{a['path']} {'-' if a['deskew_angle_deg'] is None else format(a['deskew_angle_deg'], '+.2f')}"
            f"{' verified' if a['verified'] else ' unverified'}"
            for a in attempts
        )
        text = f"{outcome.upper()}: {res.frame.source} | {angles}"
        colour = (0, 150, 0) if res.anchored else (0, 0, 255)
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 44), (255, 255, 255), -1)
        cv2.putText(bgr, text[:120], (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    colour, 2, cv2.LINE_AA)
    return bgr


def _manifest(page: PageImage, cfg: Config, res: SegmentResult) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "phase": 2,
        "stage": "region_segmentation",
        # Deliberately no source filename: filenames contain patient names.
        "page_id": res.page_id,
        "source_page_index": page.page_index,
        "source_shape_hw": res.source_shape_hw,
        "effective_dpi": res.effective_dpi,
        "crop_source_stage": res.crop_source_stage,
        "anchors": {k: v.as_dict() for k, v in res.anchors.items()},
        "frame": None if res.frame is None else res.frame.as_dict(),
        "frame_check": [c.as_dict() for c in res.checks],
        "frame_resolution": res.frame_resolution,
        "regions": [r.as_dict() for r in res.regions],
        "prescription_lines": {
            "info": res.line_info,
            "bands": [b.as_dict() for b in res.lines],
            "dumps": res.line_dumps,
        },
        "warnings": res.warnings,
        "duration_s": round(res.duration_s, 3),
        "not_implemented": {
            "gujarati_marginalia_crop": (
                "spec section 4 requires the Gujarati marginalia to be cropped and "
                "attached as an image to each prescription line. Detecting the "
                "marginalia sub-region is not part of the spec section 3.4 region "
                "list and is not implemented in Phase 2."
            ),
            "region_box_accuracy": (
                "there is no ground truth for region boxes, so no accuracy number "
                "is computed anywhere in Phase 2. See python -m src.eval segment "
                "for the proxy signals that are measured instead."
            ),
        },
        "config": cfg.as_dict(),
    }


def _fmt_angle(a: float | None) -> str:
    return "no rotation" if a is None else f"{a:+.2f} deg"


def segment_dir_for(page_id: str, root: str | Path | None = None) -> Path:
    return Path(root or DEFAULT_SEGMENT_ROOT) / page_id
