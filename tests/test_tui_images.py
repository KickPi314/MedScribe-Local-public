"""Slip images in the page screen: the crop pane, the full-page view with the
Phase 2 boxes, the OS viewer hand-off, and the no-graphics fallback.

Headless runs use half-blocks (no terminal query is ever written); the demo
workspace supplies the two redacted slips, whose crops were cut from the
shipped page with the manifest's own geometry.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import outbound
from src.tui import images as IMG
from src.tui.app import FullPageScreen, ImagePane, MedScribeTUI, PageScreen
from src.tui.demo import REDACTED_DIR, REDACTED_PAGES, build_demo
from test_tui_demo import _repo_snapshot, row_text, settle, text_of
from textual.widgets import DataTable, Static

SIZES = [(160, 48), (120, 40)]
SLIP_A = f"{REDACTED_PAGES[0][1]}_p0"
SLIP_B = f"{REDACTED_PAGES[1][1]}_p0"


def colours(pil) -> set:
    return {c for _, c in pil.getcolors(maxcolors=1 << 24)}


def _page(page_id: str, source: Path):
    from types import SimpleNamespace

    return SimpleNamespace(page_id=page_id, source=source, n_pages=1)


# ---------------------------------------------------------------------------
# no terminal
# ---------------------------------------------------------------------------


def test_geometry_of_a_redacted_slip_is_verified_against_its_crops():
    seg = REDACTED_DIR / "segments" / SLIP_B
    geo = IMG.read_geometry(seg)
    assert not geo.problem and geo.shape_hw == (2332, 1688)
    keys = [b.key for b in geo.boxes]
    assert "vitals_column" in keys and "prescription_block_line_6" in keys
    assert sum(b.line for b in geo.boxes) == 7
    scan = REDACTED_DIR / "scans" / f"{REDACTED_PAGES[1][1]}.png"
    ws = type("WS", (), {"dumps_root": Path("no-such-dumps")})()
    fp = IMG.load_full_page(ws, _page(SLIP_B, scan), seg)
    assert fp.boxes_drawn and fp.path == scan and "checked against 7 crop" in fp.note
    pil = IMG.render_full_page(fp, 40, 30, (1, 2), "prescription_block_line_2")
    assert pil.size == (40, 60)
    assert IMG.SELECTED_RGB in colours(pil)  # the selected box is outlined


def test_boxes_are_not_drawn_on_an_image_that_is_not_the_crop_source(tmp_path):
    seg = REDACTED_DIR / "segments" / SLIP_B
    ws = type("WS", (), {"dumps_root": tmp_path})()
    # Same size, different pixels: shape alone must not be trusted.
    other = tmp_path / "other.png"
    cv2.imwrite(str(other), np.full((2332, 1688), 200, np.uint8))
    fp = IMG.load_full_page(ws, _page(SLIP_B, other), seg)
    assert not fp.boxes_drawn and fp.image is not None
    assert "differs from the image inside its box" in fp.note
    # Another size: refused on shape.
    small = tmp_path / "small.png"
    cv2.imwrite(str(small), np.full((100, 80), 200, np.uint8))
    fp = IMG.load_full_page(ws, _page(SLIP_B, small), seg)
    assert not fp.boxes_drawn and "the manifest's page is 1688x2332px" in fp.note


def test_fit_cells_keeps_the_aspect_and_the_limits():
    assert IMG.fit_cells(451, 534, 50, 40, (1, 2)) == (50, 29)
    assert IMG.fit_cells(1561, 191, 100, 12, (1, 2)) == (100, 6)
    assert IMG.fit_cells(1561, 191, 100, 3, (1, 2)) == (49, 3)
    assert IMG.fit_cells(0, 10, 10, 10) == (0, 0)


def test_halfcell_and_off_never_query_the_terminal(monkeypatch):
    from textual_image import _terminal as T

    def boom(*_a, **_k):
        raise AssertionError("the terminal was queried")

    monkeypatch.setattr(T, "capture_until_primary_da", boom)
    half = IMG.init_images("halfcell")
    assert half.available and half.renderer == "half-blocks" and half.px_per_cell == (1, 2)
    off = IMG.init_images("off")
    assert not off.available and "off" in off.note
    # auto with no terminal to ask (as here) finds no graphics protocol: no
    # half-block mush, a note instead.
    auto = IMG.init_images("auto")
    assert not auto.available and "can't draw images" in auto.note
    with pytest.raises(ValueError):
        IMG.init_images("sixel-please")


def test_open_in_viewer_only_opens_image_files_inside_the_workspace(tmp_path, monkeypatch):
    demo = build_demo(tmp_path / "demo", preprocess=False)
    opened: list[Path] = []
    monkeypatch.setattr(IMG, "OPENER", opened.append)
    crop = demo.ws.segments_root / SLIP_A / "vitals_column.png"
    assert IMG.open_in_viewer(demo.ws, crop)[0]
    outside = tmp_path / "outside.png"
    outside.write_bytes(crop.read_bytes())
    ok, msg = IMG.open_in_viewer(demo.ws, outside)
    assert not ok and "outside the workspace" in msg
    ok, msg = IMG.open_in_viewer(demo.ws, demo.ws.segments_root / SLIP_A / "manifest.json")
    assert not ok and "not an image" in msg
    assert opened == [crop.resolve()]


# ---------------------------------------------------------------------------
# the app, headless
# ---------------------------------------------------------------------------


def _shown(pane: ImagePane):
    img = pane.query_one(".img")
    return pane.display and img.display and img.image is not None, img


@pytest.mark.parametrize("size", SIZES)
def test_crop_pane_follows_the_region_and_toggles(tmp_path, network, monkeypatch, size):
    demo = build_demo(tmp_path / "demo")
    opened: list[Path] = []
    monkeypatch.setattr(IMG, "OPENER", opened.append)
    before = _repo_snapshot()

    async def go():
        app = MedScribeTUI(demo.ws, demo=True)
        assert app.images.renderer == "half-blocks"
        async with app.run_test(size=size) as pilot:
            await settle(app, pilot)
            await pilot.press("enter")
            await pilot.pause(0.4)
            screen = app.screen
            assert isinstance(screen, PageScreen) and screen.page_id == SLIP_A
            top = screen.query_one("#crop-top", ImagePane)
            side = screen.query_one("#crop-side", ImagePane)

            seen = {}
            regions = screen.query_one("#regions", DataTable)
            for row in range(regions.row_count):
                regions.move_cursor(row=row)
                await pilot.pause(0.15)
                pane = top if screen.image_place == "top" else side
                shown, img = _shown(pane)
                assert shown, row_text(regions, row)
                assert not (top.display and side.display)
                crop = screen._crop
                cap = text_of(pane.query_one(".imgcap", Static))
                assert cap.startswith("crop  " + row_text(regions, row)[0])
                # the picture is the crop: same aspect, within a cell
                h, w = IMG.read_image(crop.crop_path).shape[:2]
                cols, rows = img.styles.width.value, img.styles.height.value
                assert abs(cols / (rows * 2) - w / h) <= (w / h) / min(cols, rows) + 0.05
                # never wider than the screen, and the fields stay whole
                assert pane.region.right <= size[0]
                fields = screen.query_one("#fields", DataTable)
                if screen.image_place == "side":  # beside the fields, never over them
                    assert fields.virtual_size.width <= fields.size.width + 1
                seen[row_text(regions, row)[0]] = screen.image_place
            assert seen["rx L0"] == "top"
            if size == (160, 48):
                assert seen["vitals"] == "side"

            # i hides the pane, and it stays hidden on the next page
            await pilot.press("i")
            await pilot.pause(0.1)
            assert not top.display and not side.display and screen.image_place == ""
            await pilot.press("n")
            await pilot.pause(0.4)
            assert not app.screen.query_one("#crop-top").display
            await pilot.press("i")
            await pilot.pause(0.3)
            assert app.screen.image_place in ("top", "side")

            # o opens the crop in the system viewer (stubbed here)
            await pilot.press("o")
            await pilot.pause(0.1)
            assert opened == [app.screen._crop.crop_path.resolve()]
            assert app.requests_sent == 0
    asyncio.run(go())
    assert outbound(network) == []
    assert _repo_snapshot() == before


def test_full_page_opens_highlights_and_closes(tmp_path, network, monkeypatch):
    demo = build_demo(tmp_path / "demo")
    opened: list[Path] = []
    monkeypatch.setattr(IMG, "OPENER", opened.append)
    before = _repo_snapshot()

    async def go():
        app = MedScribeTUI(demo.ws, demo=True)
        async with app.run_test(size=(160, 48)) as pilot:
            await settle(app, pilot)
            await pilot.press("down", "enter")
            await pilot.pause(0.4)
            page = app.screen
            assert page.page_id == SLIP_B
            regions = page.query_one("#regions", DataTable)
            names = [row_text(regions, i)[0] for i in range(regions.row_count)]
            regions.move_cursor(row=names.index("rx L2"))
            await pilot.pause(0.2)

            await pilot.press("f")
            await pilot.pause(0.2)
            await app.workers.wait_for_complete()
            await pilot.pause(0.3)
            fp = app.screen
            assert isinstance(fp, FullPageScreen)
            assert fp.full.boxes_drawn and fp.selected == "prescription_block_line_2"
            head = text_of(fp.query_one("#fp-head", Static))
            assert "input page" in head and "checked against 7 crop(s)" in head
            boxes = fp.query_one("#fp-boxes", DataTable)
            assert row_text(boxes, boxes.cursor_row)[0] == "rx L2"
            shown, img = _shown(fp.query_one("#fp-image", ImagePane))
            assert shown and IMG.SELECTED_RGB in colours(img.image)
            # moving in the list moves the highlight
            await pilot.press("up")
            await pilot.pause(0.2)
            assert fp.selected == "prescription_block_line_1"

            # o writes the page with its boxes inside the workspace, then opens it
            await pilot.press("o")
            await pilot.pause(0.2)
            out = Path(demo.ws.out_dir) / "page_views" / f"{SLIP_B}_regions.png"
            assert opened == [out.resolve()] and out.is_file()
            assert out.resolve().is_relative_to(demo.root.resolve())

            await pilot.press("escape")
            await pilot.pause(0.2)
            assert app.screen is page

            # a synthetic page's manifest has no box geometry: shown, no boxes
            await pilot.press("escape")
            await pilot.pause(0.2)
            await pilot.press("down", "enter")
            await pilot.pause(0.4)
            await pilot.press("f")
            await pilot.pause(0.2)
            await app.workers.wait_for_complete()
            await pilot.pause(0.3)
            assert isinstance(app.screen, FullPageScreen)
            assert not app.screen.full.boxes_drawn
            assert "no boxes drawn" in text_of(app.screen.query_one("#fp-head", Static))
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert isinstance(app.screen, PageScreen)
            assert app.requests_sent == 0
    asyncio.run(go())
    assert outbound(network) == []
    assert _repo_snapshot() == before


def test_without_a_renderer_the_pane_names_the_crop_file(tmp_path, network):
    demo = build_demo(tmp_path / "demo", preprocess=False)

    async def go():
        app = MedScribeTUI(demo.ws, demo=True, images=IMG.init_images("off"))
        async with app.run_test(size=(120, 40)) as pilot:
            await settle(app, pilot)
            await pilot.press("enter")
            await pilot.pause(0.4)
            await pilot.press("down", "down")
            await pilot.pause(0.3)
            top = app.screen.query_one("#crop-top", ImagePane)
            assert top.display and not top.query(".img")
            cap = text_of(top.query_one(".imgcap", Static))
            assert "vitals_column.png" in cap and "images are off" in cap
            await pilot.press("f")
            await pilot.pause(0.2)
            await app.workers.wait_for_complete()
            await pilot.pause(0.3)
            cap = text_of(app.screen.query_one("#fp-image .imgcap", Static))
            assert "redacted_slip_A.png" in cap
            await pilot.press("escape")
    asyncio.run(go())
    assert outbound(network) == []
