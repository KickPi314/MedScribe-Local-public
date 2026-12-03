"""Slip images for the page view: region crops, the full page with the Phase 2
boxes outlined, and handing a file to the OS image viewer.

No Textual here, so all of it is testable without a terminal. ``app.py`` puts
the results on screen with the widget :func:`init_images` picks.

RENDERING. ``textual-image`` draws an image with Sixel or the Kitty graphics
protocol when the terminal says it supports one, and with coloured Unicode
half-blocks otherwise. It is a pure local renderer: PIL decodes the file and
the bytes go to the terminal; it has no socket, HTTP or subprocess code. It
asks the terminal what it supports once, with escape sequences on stdin and
stdout, and that has to happen before Textual takes over the terminal, so
:func:`init_images` is called from ``__main__`` before the app starts. Only
``auto`` probes: ``halfcell`` and ``off`` (and every headless test) never
write a query to the terminal. When ``auto`` finds neither protocol it shows
no picture, only a line saying the terminal can't draw images and that ``o``
opens the file: half-blocks are two pixels per cell, too coarse for
handwriting, so they are only used when asked for (``--images halfcell``).

WHERE THE BOXES COME FROM. Phase 2's ``manifest.json`` records each region's
box in pixels of the page it cut the crops from (``source_shape_hw``). A box
is only drawn on an image that is provably that page: same shape, and the
pixels inside one recorded box equal the crop file Phase 2 wrote from it.
Otherwise the page is shown without boxes, with the reason -- a box drawn on
the wrong image would point a reviewer at the wrong handwriting.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

IMAGE_MODES = ("auto", "halfcell", "off")

#: Cell size assumed when the terminal is not asked (VT340, textual-image's
#: own default). Only the 1:2 ratio matters for half-blocks.
DEFAULT_CELL_PX = (10, 20)

#: A crop matches the page when the mean absolute grey difference inside its
#: box is at most this (Phase 2 copies pixels, so a true match is 0).
MATCH_TOLERANCE = 1.0

#: Image suffixes the full-page view decodes directly (PDFs go through Phase 1's
#: own decoder instead).
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# Outline colours drawn INTO the page image (not text roles): every box in a
# dark blue, prescription lines lighter, the selected one thicker in magenta --
# none of the three role hues, so an outline never reads as agree/diff/withheld.
BOX_RGB = (31, 94, 168)
LINE_RGB = (110, 150, 205)
SELECTED_RGB = (200, 30, 160)


# ---------------------------------------------------------------------------
# the renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageSupport:
    """Which widget draws images, and how many image pixels one cell shows."""

    widget: Any = None
    renderer: str = "off"
    note: str = ""
    cell_px: tuple[int, int] = DEFAULT_CELL_PX

    @property
    def available(self) -> bool:
        return self.widget is not None

    @property
    def px_per_cell(self) -> tuple[int, int]:
        """Image pixels per terminal cell: half-blocks show 1x2, graphics
        protocols the cell's real pixel size."""
        if self.renderer == "half-blocks":
            return (1, 2)
        return self.cell_px


def _preset_probe(T: Any) -> None:
    """Fill textual-image's probe cache without asking the terminal.

    This uses ``textual_image._terminal`` (private), which is why
    requirements.txt caps textual-image below 0.15."""
    if not hasattr(T.probe_terminal, "_result"):
        setattr(T.probe_terminal, "_result", T.TerminalCapabilities(
            T.CellSize(*DEFAULT_CELL_PX), sixel=False, tgp=False))


def init_images(mode: str = "halfcell") -> ImageSupport:
    """Pick the image widget. ``auto`` asks the terminal (call it before the
    app starts); ``halfcell`` never does; ``off`` shows file paths only."""
    if mode not in IMAGE_MODES:
        raise ValueError(f"image mode must be one of {IMAGE_MODES}, not {mode!r}")
    if mode == "off":
        return ImageSupport(note="images are off (--images off)")
    try:
        from textual_image import _terminal as T
    except ImportError as exc:
        return ImageSupport(note=f"textual-image is not installed ({exc}); "
                                 f"pip install -r requirements.txt")
    tty = bool(sys.__stdout__ and sys.__stdout__.isatty()
               and sys.__stdin__ and sys.__stdin__.isatty())
    if mode == "auto" and tty:
        try:
            T.probe_terminal()
        except Exception:  # a terminal that answers oddly: no graphics, no crash
            _preset_probe(T)
    else:
        _preset_probe(T)
    try:
        from textual_image import widget as W
        caps = T.probe_terminal()
    except Exception as exc:  # pragma: no cover - depends on the terminal
        return ImageSupport(note=f"textual-image could not start ({exc})")
    cell = (int(caps.cell_size.width) or DEFAULT_CELL_PX[0],
            int(caps.cell_size.height) or DEFAULT_CELL_PX[1])
    # textual-image's own order: Sixel first (Kitty has no Sixel; some
    # terminals report the Kitty protocol but only draw Sixel correctly).
    if mode == "auto" and caps.sixel:
        return ImageSupport(W.SixelImage, "sixel", cell_px=cell)
    if mode == "auto" and caps.tgp:
        return ImageSupport(W.TGPImage, "kitty graphics", cell_px=cell)
    if mode == "auto":
        # Half-blocks show two pixels per cell: handwriting turns into
        # coloured noise that looks like a broken image. Say so instead, and
        # leave half-blocks to an explicit --images halfcell.
        return ImageSupport(note="this terminal can't draw images", cell_px=cell)
    return ImageSupport(W.HalfcellImage, "half-blocks", cell_px=cell)


def fit_cells(img_w: int, img_h: int, max_cols: int, max_rows: int,
              cell_px: tuple[int, int] = DEFAULT_CELL_PX) -> tuple[int, int]:
    """The largest ``(cols, rows)`` that shows the image whole, aspect kept,
    within ``max_cols`` x ``max_rows`` cells of ``cell_px`` pixels."""
    if img_w <= 0 or img_h <= 0 or max_cols <= 0 or max_rows <= 0:
        return (0, 0)
    cw, ch = cell_px
    scale = min(max_cols * cw / img_w, max_rows * ch / img_h)
    cols = max(1, min(max_cols, int(img_w * scale / cw)))
    rows = max(1, min(max_rows, int(img_h * scale / ch)))
    return cols, rows


def to_rgb_for_cells(img: np.ndarray, cols: int, rows: int,
                     px_per_cell: tuple[int, int]):
    """A PIL RGB image resized to exactly what ``cols`` x ``rows`` cells show,
    so the renderer does not rescale it (and 1px outlines stay 1px)."""
    from PIL import Image as PILImage

    w, h = max(1, cols * px_per_cell[0]), max(1, rows * px_per_cell[1])
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA
                       if w < img.shape[1] else cv2.INTER_LINEAR)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    else:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return PILImage.fromarray(small)


def read_image(path: Path) -> np.ndarray | None:
    """Decode an image file as is (grey or BGR); ``None`` if unreadable.
    ``np.fromfile`` + ``imdecode`` so non-ASCII Windows paths work."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(float(img.max()), 1.0))
    return img


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Phase 2 geometry
# ---------------------------------------------------------------------------


def box_key(segment_region: str, line_index: int | None) -> str:
    """Key of one box: the manifest's region name, or its line crop's name."""
    if line_index is None:
        return segment_region
    return f"{segment_region}_line_{line_index}"


@dataclass(frozen=True)
class Box:
    key: str
    x0: int
    y0: int
    x1: int
    y1: int
    #: the crop file Phase 2 wrote from this box, if it names one
    dump: str | None = None
    line: bool = False

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


@dataclass
class PageGeometry:
    seg_dir: Path
    shape_hw: tuple[int, int] | None = None
    crop_source_stage: str = ""
    boxes: list[Box] = field(default_factory=list)
    #: why there are no boxes ("" when there are)
    problem: str = ""


def read_geometry(seg_dir: Path) -> PageGeometry:
    """Every box Phase 2 recorded for one page, clamped to the page."""
    geo = PageGeometry(seg_dir=seg_dir)
    m = seg_dir / "manifest.json"
    if not m.is_file():
        geo.problem = "no Phase 2 manifest for this page"
        return geo
    try:
        data = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        geo.problem = f"manifest unreadable: {exc}"
        return geo
    shape = data.get("source_shape_hw")
    if isinstance(shape, list) and len(shape) == 2:
        geo.shape_hw = (int(shape[0]), int(shape[1]))
    geo.crop_source_stage = str(data.get("crop_source_stage") or "")
    H, W = geo.shape_hw or (10**9, 10**9)

    def clamp(x0, x1, y0, y1) -> tuple[int, int, int, int]:
        return (max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1)))

    blocks: dict[str, tuple[int, int, int, int]] = {}
    for r in data.get("regions") or []:
        bp = r.get("box_px")
        if not (isinstance(bp, list) and len(bp) == 4) or not r.get("geometry_ok", False):
            continue
        x0, y0, x1, y1 = clamp(*bp)
        if x1 <= x0 or y1 <= y0:
            continue
        blocks[str(r.get("name"))] = (x0, y0, x1, y1)
        geo.boxes.append(Box(str(r.get("name")), x0, y0, x1, y1, r.get("dump")))
    lines = data.get("prescription_lines") or {}
    block = blocks.get("prescription_block")
    if block is not None:
        dumps = lines.get("dumps") or []
        for band in lines.get("bands") or []:
            try:
                i, y0, y1 = int(band["index"]), int(band["y0"]), int(band["y1"])
            except (KeyError, TypeError, ValueError):
                continue
            x0, by0, x1, by1 = block
            ly0, ly1 = min(by1, by0 + y0), min(by1, by0 + y1)
            if ly1 <= ly0:
                continue
            name = f"prescription_block_line_{i}.png"
            geo.boxes.append(Box(box_key("prescription_block", i), x0, ly0, x1, ly1,
                                 name if name in dumps else None, line=True))
    if geo.shape_hw is None:
        geo.problem = "the manifest records no page size (source_shape_hw)"
    elif not geo.boxes:
        geo.problem = "the manifest records no region boxes (box_px)"
    return geo


def matches_page(img: np.ndarray, geo: PageGeometry) -> tuple[bool, str]:
    """Is ``img`` the page Phase 2 cut its crops from? Same shape, and every
    region crop that is on disk equals the pixels inside its recorded box."""
    if geo.shape_hw is None:
        return False, "no page size in the manifest"
    if tuple(img.shape[:2]) != geo.shape_hw:
        h, w = img.shape[:2]
        return False, (f"it is {w}x{h}px, the manifest's page is "
                       f"{geo.shape_hw[1]}x{geo.shape_hw[0]}px")
    gray = _gray(img)
    checked = 0
    for b in geo.boxes:
        if b.line or not b.dump:
            continue
        crop = read_image(geo.seg_dir / b.dump)
        if crop is None:
            continue
        crop = _gray(crop)
        sub = gray[b.y0:b.y1, b.x0:b.x1]
        if sub.shape != crop.shape:
            return False, f"{b.dump} is not the size of its box"
        diff = float(np.abs(sub.astype(np.int16) - crop.astype(np.int16)).mean())
        if diff > MATCH_TOLERANCE:
            return False, f"{b.dump} differs from the image inside its box"
        checked += 1
    if not checked:
        return False, "no region crop on disk to check the image against"
    return True, f"checked against {checked} crop(s)"


# ---------------------------------------------------------------------------
# the full page
# ---------------------------------------------------------------------------


@dataclass
class FullPage:
    page_id: str
    #: the image shown (grey or BGR), None if nothing could be decoded
    image: np.ndarray | None = None
    #: the file it came from, None for a page rendered out of a PDF
    path: Path | None = None
    #: what the image is, in words
    what: str = ""
    geometry: PageGeometry | None = None
    #: boxes are drawn only when the image is verified to be the crop source
    boxes_drawn: bool = False
    #: why boxes are not drawn, or how they were verified
    note: str = ""


def load_full_page(ws: Any, page: Any, seg_dir: Path,
                   load_page: Callable[[Any, Any], Any] | None = None) -> FullPage:
    """The page image to show, and whether the manifest's boxes belong on it.

    Tried in order: Phase 1's dump of the stage Phase 2 cut from, then the
    input page itself. The first one that :func:`matches_page` gets boxes.
    Otherwise Phase 2's own ``overlay.png`` if there is one (its boxes are
    drawn by segmentation, so the selection is not highlighted), else the
    input page with no boxes. Reads only; writes nothing.
    """
    out = FullPage(page_id=page.page_id)
    geo = read_geometry(seg_dir)
    out.geometry = geo
    tried: list[str] = []
    candidates: list[tuple[str, Path | None, Callable[[], np.ndarray | None]]] = []
    dump_dir = Path(ws.dumps_root) / page.page_id
    if geo.crop_source_stage and dump_dir.is_dir():
        for p in sorted(dump_dir.glob(f"*_{geo.crop_source_stage}.png")):
            candidates.append((f"Phase 1 '{geo.crop_source_stage}' image", p,
                               lambda p=p: read_image(p)))
    src = Path(page.source)
    if src.suffix.lower() in _IMAGE_SUFFIXES and int(getattr(page, "n_pages", 1)) == 1:
        candidates.append(("input page", src, lambda: read_image(src)))
    elif load_page is not None:
        def _decode() -> np.ndarray | None:
            try:
                return load_page(ws, page).image
            except Exception:
                return None
        candidates.append(("input page", None, _decode))

    first: tuple[str, Path | None, np.ndarray] | None = None
    for what, path, get in candidates:
        img = get()
        if img is None:
            tried.append(f"{what}: unreadable")
            continue
        if first is None:
            first = (what, path, img)
        if geo.problem:
            break
        ok, why = matches_page(img, geo)
        if ok:
            out.image, out.path, out.what = img, path, what
            out.boxes_drawn = True
            out.note = f"boxes from {seg_dir.name}/manifest.json; image {why}"
            return out
        tried.append(f"{what}: {why}")

    overlay = seg_dir / "overlay.png"
    reason = geo.problem or ("; ".join(tried) if tried else "no page image found")
    if overlay.is_file():
        img = read_image(overlay)
        if img is not None:
            out.image, out.path, out.what = img, overlay, "Phase 2's overlay.png"
            out.note = (f"boxes drawn by segmentation, not by this view ({reason}); "
                        f"the selected region is not highlighted")
            return out
    if first is not None:
        out.what, out.path, out.image = first
        out.note = f"no boxes drawn: {reason}"
    else:
        out.note = f"no page image to show: {reason}"
    return out


#: Below this many image pixels of page height, prescription-line outlines
#: (one every few pixels) would bury the page, so only the selected one is drawn.
MIN_PX_FOR_ALL_LINES = 300


def draws_all_lines(rows: int, px_per_cell: tuple[int, int]) -> bool:
    return rows * px_per_cell[1] >= MIN_PX_FOR_ALL_LINES


def draw_boxes(img: np.ndarray, boxes: list[Box], selected: str | None,
               scale: float, thickness: int = 1, all_lines: bool = True) -> np.ndarray:
    """``img`` (already scaled by ``scale``) as BGR with ``boxes`` outlined;
    the ``selected`` one drawn last, thicker. Without ``all_lines``, a
    prescription line is outlined only when it is the selected one."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    bgr = {k: (c[2], c[1], c[0]) for k, c in
           (("box", BOX_RGB), ("line", LINE_RGB), ("sel", SELECTED_RGB))}
    H, W = out.shape[:2]

    def rect(b: Box, colour, t: int) -> None:
        x0 = min(W - 1, int(b.x0 * scale))
        y0 = min(H - 1, int(b.y0 * scale))
        x1 = min(W - 1, max(x0, int(round(b.x1 * scale)) - 1))
        y1 = min(H - 1, max(y0, int(round(b.y1 * scale)) - 1))
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, t)

    for b in boxes:
        if b.key != selected and (all_lines or not b.line):
            rect(b, bgr["line"] if b.line else bgr["box"], thickness)
    for b in boxes:
        if b.key == selected:
            rect(b, bgr["sel"], thickness + 1)
    return out


def render_full_page(fp: FullPage, cols: int, rows: int, px_per_cell: tuple[int, int],
                     selected: str | None):
    """The full page as a PIL image for exactly ``cols`` x ``rows`` cells."""
    assert fp.image is not None
    h, w = fp.image.shape[:2]
    tw, th = max(1, cols * px_per_cell[0]), max(1, rows * px_per_cell[1])
    small = cv2.resize(fp.image, (tw, th), interpolation=cv2.INTER_AREA)
    if fp.boxes_drawn and fp.geometry is not None:
        # The page is scaled by the same factor both ways (aspect kept by
        # fit_cells), so one scale maps every box.
        t = 1 if px_per_cell == (1, 2) else max(1, tw // 400)
        small = draw_boxes(small, fp.geometry.boxes, selected, tw / w, t,
                           all_lines=draws_all_lines(rows, px_per_cell))
    return to_rgb_for_cells(small, cols, rows, px_per_cell)


def full_resolution_overlay(fp: FullPage, selected: str | None) -> np.ndarray:
    """The page at full size with its boxes, for the OS viewer."""
    assert fp.image is not None
    if not (fp.boxes_drawn and fp.geometry is not None):
        return fp.image
    t = max(2, max(fp.image.shape[:2]) // 600)
    return draw_boxes(fp.image, fp.geometry.boxes, selected, 1.0, t)


def write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise OSError(f"could not encode {path.name}")
    path.write_bytes(buf.tobytes())


# ---------------------------------------------------------------------------
# the OS image viewer
# ---------------------------------------------------------------------------


def workspace_roots(ws: Any) -> list[Path]:
    """Where a file must be for ``o`` to open it: the page inputs, Phase 1
    dumps, Phase 2 segments, and the TUI's own output folder."""
    roots = [Path(ws.segments_root), Path(ws.dumps_root), Path(ws.out_dir)]
    roots += [Path(p) for p in ws.inputs]
    return roots


def inside_workspace(ws: Any, path: Path) -> bool:
    try:
        p = Path(path).resolve()
    except OSError:
        return False
    for root in workspace_roots(ws):
        try:
            r = root.resolve()
        except OSError:
            continue
        if p == r or p.is_relative_to(r):
            return True
    return False


def _system_open(path: Path) -> None:
    """Hand ``path`` to the OS's default viewer. No shell, no URL: a file
    path only, checked by :func:`open_in_viewer` first."""
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


#: Replaced in tests, so no viewer pops up.
OPENER: Callable[[Path], None] = _system_open


def open_in_viewer(ws: Any, path: Path | None) -> tuple[bool, str]:
    """Open an image file in the OS viewer, only if it is inside the
    workspace and is a file. Returns ``(opened, message)``."""
    if path is None:
        return False, "no file to open"
    p = Path(path)
    if not p.is_file():
        return False, f"no such file: {p}"
    if p.suffix.lower() not in _IMAGE_SUFFIXES:
        return False, f"not an image file: {p.name}"
    if not inside_workspace(ws, p):
        return False, f"refused: {p} is outside the workspace"
    try:
        OPENER(p.resolve())
    except OSError as exc:
        return False, f"could not open {p.name}: {exc}"
    return True, f"opened {p.name} in the system image viewer"


__all__ = [
    "Box", "FullPage", "IMAGE_MODES", "ImageSupport", "PageGeometry", "box_key",
    "draw_boxes", "fit_cells", "full_resolution_overlay", "init_images",
    "inside_workspace", "load_full_page", "matches_page", "open_in_viewer",
    "read_geometry", "read_image", "render_full_page", "to_rgb_for_cells",
    "workspace_roots", "write_png",
]
