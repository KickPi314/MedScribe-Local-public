"""The Textual UI for ``python -m src.tui``.

Four screens, all keyboard-driven:

    pages   every input page, its page_id and what each stage has produced
    page    one page's extraction, region by region: both passes, each field's
            parse status, the withholding reason, and the raw replies on demand
    run     run preprocess / segment / extract for one page; the explicit,
            confirmed "infer what the cache is missing" action lives here
    eval    the tables ``python -m src.eval vitals`` and ``extract`` compute,
            from the metrics JSON those commands write, plus their full report

All the work happens in ``workspace.py`` on worker threads; this module only
lays out what ``views.py`` says each cell contains and maps a cell's role to a
colour. That mapping (:data:`_ROLE_COLOURS`) is the only place a colour is
chosen, and it has three hues -- agreed, disagreed-or-flagged, withheld --
plus a muted grey for "nothing here". Chrome is neutral grey.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Log, Static, TabbedContent, TabPane

from . import images as IMG
from . import views as V
from .demo import INFER_UNAVAILABLE as DEMO_INFER_UNAVAILABLE
from .demo import SEGMENT_UNAVAILABLE as DEMO_SEGMENT_UNAVAILABLE
from .demo import relabel_eval_output
from .workspace import (
    EVAL_KINDS,
    EvalRun,
    InferencePlan,
    PageRef,
    PageReplay,
    StageReport,
    Workspace,
    crop_label,
    discover_pages,
    load_page_image,
    ollama_version,
    plan_inference,
    read_dump_status,
    read_fixture_statuses,
    read_segment_status,
    rel,
    replay_page,
    requires_sound_geometry,
    run_eval,
    run_preprocess_stage,
    run_segment_stage,
    summarise_replay,
)

# ---------------------------------------------------------------------------
# themes and the role -> colour rule
# ---------------------------------------------------------------------------

LIGHT = Theme(
    name="medscribe-light",
    primary="#5B6670",
    secondary="#7A848D",
    accent="#5B6670",
    foreground="#1F2328",
    background="#ECECEA",
    surface="#F6F6F4",
    panel="#DCDCD8",
    success="#1E7A3C",
    warning="#A35F00",
    error="#B42318",
    dark=False,
    variables={
        "block-cursor-background": "#CBD2D9",
        "block-cursor-foreground": "#1F2328",
        "block-cursor-text-style": "none",
        "block-cursor-blurred-background": "#E0E3E6",
        "block-cursor-blurred-foreground": "#1F2328",
        "footer-key-foreground": "#2F3740",
        "footer-description-foreground": "#4A535C",
    },
)

DARK = Theme(
    name="medscribe-dark",
    primary="#7D8B98",
    secondary="#66727D",
    accent="#7D8B98",
    foreground="#D6D6D6",
    background="#1B1C1E",
    surface="#222326",
    panel="#2C2E32",
    success="#5DBB76",
    warning="#E0A33A",
    error="#EE7B68",
    dark=True,
    variables={
        "block-cursor-background": "#3A4048",
        "block-cursor-foreground": "#E6E6E6",
        "block-cursor-text-style": "none",
        "block-cursor-blurred-background": "#2E3238",
        "block-cursor-blurred-foreground": "#D6D6D6",
        "footer-key-foreground": "#C8CDD2",
    },
)

THEMES = {"light": LIGHT, "dark": DARK}

#: The ONLY colour decisions in the UI. Meaning, never decoration.
_ROLE_COLOURS: dict[str, dict[str, str]] = {
    LIGHT.name: {V.ROLE_OK: "#1E7A3C", V.ROLE_DIFF: "#A35F00",
                 V.ROLE_WITHHELD: "#B42318", V.ROLE_DIM: "#7D848B"},
    DARK.name: {V.ROLE_OK: "#5DBB76", V.ROLE_DIFF: "#E0A33A",
                V.ROLE_WITHHELD: "#EE7B68", V.ROLE_DIM: "#80868C"},
}


def role_style(app: App, role: str) -> str:
    if role == V.ROLE_STRONG:
        return "bold"
    # Keyed on the theme chosen at construction, not on ``app.theme``, which
    # only switches from Textual's default once the app has mounted.
    name = getattr(app, "_theme_name", LIGHT.name)
    return _ROLE_COLOURS.get(name, _ROLE_COLOURS[LIGHT.name]).get(role, "")


def cell_text(app: App, c: V.Cell) -> Text:
    """A cell as Rich Text. Never markup: model output can contain ``[``."""
    return Text(c.text, style=role_style(app, c.role),
                justify="right" if c.right else "left", no_wrap=True, overflow="ellipsis")


def lines_text(app: App, lines: list[V.Line]) -> Text:
    out = Text()
    for i, line in enumerate(lines):
        if i:
            out.append("\n")
        for s, role in line:
            out.append(s, style=role_style(app, role))
    return out


def fill_table(app: App, table: DataTable, cols: list[tuple[str, bool]],
               rows: list[V.Row], keys: list[str] | None = None) -> None:
    table.clear(columns=True)
    for i, (label, right) in enumerate(cols):
        table.add_column(Text(label, justify="right" if right else "left"), key=f"c{i}")
    for i, row in enumerate(rows):
        table.add_row(*[cell_text(app, c) for c in row], key=None if keys is None else keys[i])


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _python_cmd() -> str:
    """The interpreter running this UI, as the user would type it here.

    A bare ``python`` can be a different interpreter without the project's
    packages (on Windows, often the Store stub), so name this one instead:
    relative to the current folder when it lives under it (``.venv\\...``).
    """
    exe = Path(sys.executable)
    try:
        return str(exe.relative_to(Path.cwd()))
    except ValueError:
        return f'"{exe}"' if " " in str(exe) else str(exe)


def post(app: App, fn: Callable[..., Any], *args: Any) -> bool:
    """``call_from_thread`` from a worker, tolerating an app that has exited."""
    try:
        app.call_from_thread(fn, *args)
        return True
    except RuntimeError:
        return False


# ---------------------------------------------------------------------------
# shared widgets
# ---------------------------------------------------------------------------


class TopBar(Static):
    """Where you are, what model, and whether Ollama has been contacted."""

    def __init__(self, where: str) -> None:
        super().__init__("", markup=False, classes="topbar")
        self.where = where

    def on_mount(self) -> None:
        self.refresh_bar()

    def refresh_bar(self) -> None:
        app: MedScribeTUI = self.app  # type: ignore[assignment]
        spans: V.Line = [("MedScribe Local", V.PLAIN)]
        if app.demo:
            spans.append(("  ·  DEMO · redacted + synthetic data", V.ROLE_STRONG))
        spans += [(f"  ·  {self.where}", V.PLAIN), (f"  ·  model {app.ws.model}", V.ROLE_DIM)]
        if app.inferring:
            spans.append(("  ·  INFERENCE: sending to Ollama", V.ROLE_DIFF))
        else:
            spans.append(("  ·  cache replay", V.ROLE_DIM))
        spans.append((f"  ·  ollama: {app.ollama_state}", V.ROLE_DIM))
        self.update(lines_text(app, [spans]))


class DraftBar(Static):
    """Spec section 1.4/6: the output is a draft. Always on screen."""

    TEXT = ("DRAFT · readings by a local model, not verified · check every value "
            "against the original slip before any clinical use")

    def __init__(self) -> None:
        super().__init__(self.TEXT, markup=False, classes="draftbar")


class ConfirmScreen(ModalScreen[bool]):
    """Yes/no. Only ``y`` confirms; ``n``, ``escape`` and anything else do not."""

    BINDINGS = [
        Binding("y", "answer(True)", "confirm"),
        Binding("n", "answer(False)", "cancel"),
        Binding("escape", "answer(False)", "cancel", show=False),
    ]

    def __init__(self, title: str, body: Text, confirm: str) -> None:
        super().__init__()
        self._title, self._body, self._confirm = title, body, confirm

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self._title, markup=False, id="dialog-title")
            yield Static(self._body, markup=False, id="dialog-body")
            yield Static(f"y  {self._confirm}        n / esc  cancel (default)",
                         markup=False, id="dialog-keys")

    def action_answer(self, ok: bool) -> None:
        self.dismiss(bool(ok))


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------


class PagesScreen(Screen):
    BINDINGS = [
        Binding("enter", "open_page", "open", priority=True),
        Binding("r", "run", "run stages"),
        Binding("e", "eval", "eval"),
        Binding("s", "rescan", "rescan"),
        Binding("q", "app.quit", "quit"),
    ]

    def compose(self) -> ComposeResult:
        yield TopBar("pages")
        yield Static("", markup=False, id="pages-info")
        yield DataTable(id="pages", cursor_type="row")
        yield Static("", markup=False, id="pages-status")
        yield DraftBar()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self._show_info()
        app = self.app
        if app.scan_done:
            self._rebuild()
        else:
            self.scan()

    def on_screen_resume(self) -> None:
        if self.app.scan_done:
            self._rebuild(keep_cursor=True)
            self.query_one(TopBar).refresh_bar()

    # -- content ---------------------------------------------------------
    def _show_info(self) -> None:
        app = self.app
        ws = app.ws
        line1: V.Line = [
            ("inputs ", V.ROLE_DIM), (", ".join(rel(p) for p in ws.inputs), V.PLAIN),
            ("   fixtures ", V.ROLE_DIM), (rel(ws.fixtures_root), V.PLAIN),
            ("   cache ", V.ROLE_DIM), (rel(ws.cache_root), V.PLAIN),
            ("   segments ", V.ROLE_DIM), (rel(ws.segments_root), V.PLAIN),
            ("   dumps ", V.ROLE_DIM), (rel(ws.dumps_root), V.PLAIN),
        ]
        line2: V.Line = [
            ("agree", V.ROLE_OK), (" both passes read the same value   ", V.ROLE_DIM),
            ("diff", V.ROLE_DIFF), (" the passes disagree   ", V.ROLE_DIM),
            ("null", V.PLAIN), (" both read nothing   ", V.ROLE_DIM),
            ("withheld", V.ROLE_WITHHELD), (" values the parser withheld (A+B)", V.ROLE_DIM),
        ]
        lines = [line1, line2]
        if app.demo:
            lines.insert(0, [
                ("DEMO ", V.ROLE_STRONG),
                ("the first two pages are real slips with the patient's and clinic's "
                 "identifiers blacked out, shared with consent; their header and date "
                 "are withheld (not read). The rest are synthetic. All built in a "
                 "temporary directory (removed on exit). Segmentation and inference "
                 "are off in demo mode.", V.ROLE_DIM)])
        if ws.fixtures_disagree():
            lines.append([("! ", V.ROLE_DIFF),
                          (f"[fixtures].dir in {rel(ws.eval_config_path)} is "
                           f"{rel(ws.eval_fixtures_root)} but the extract config reads "
                           f"{rel(ws.fixtures_root)}", V.PLAIN)])
        self.query_one("#pages-info", Static).update(lines_text(app, lines))

    def _setup_columns(self) -> DataTable:
        table = self.query_one("#pages", DataTable)
        table.clear(columns=True)
        for i, (label, right) in enumerate(V.PAGE_COLUMNS):
            table.add_column(Text(label, justify="right" if right else "left"), key=f"c{i}")
        return table

    def _row(self, i: int, page: PageRef) -> list[Text]:
        app = self.app
        pid = page.page_id
        row = V.page_row(i, page, app.gt.get(pid), app.dumps.get(pid), app.segs.get(pid),
                         app.replays.get(pid))
        return [cell_text(app, c) for c in row]

    def _rebuild(self, keep_cursor: bool = False) -> None:
        table = self.query_one("#pages", DataTable)
        cursor = table.cursor_row if keep_cursor else 0
        self._setup_columns()
        for i, page in enumerate(self.app.pages, start=1):
            table.add_row(*self._row(i, page), key=page.page_id)
        if self.app.pages:
            table.move_cursor(row=min(max(cursor, 0), len(self.app.pages) - 1))
        self._show_status()

    def _show_status(self, scanning: str = "") -> None:
        app = self.app
        lines: list[V.Line] = []
        if scanning:
            lines.append([(scanning, V.ROLE_DIM)])
        elif app.scan_done:
            reps = [app.replays[p.page_id] for p in app.pages if p.page_id in app.replays]
            present = sum(r.n_passes_present for r in reps)
            total = sum(r.n_passes for r in reps)
            sent = (f"  ·  {app.requests_sent} inference request(s) sent this session, "
                    f"each confirmed" if app.requests_sent else
                    "  ·  replay only: nothing was sent to Ollama")
            lines.append([
                (f"{len(app.pages)} page(s)  ·  ", V.ROLE_DIM),
                (f"{present}/{total}", V.PLAIN if present == total else V.ROLE_WITHHELD),
                (" passes in the cache  ·  scanned in ", V.ROLE_DIM),
                (f"{app.scan_seconds:.1f}s", V.PLAIN),
                (sent, V.ROLE_DIM),
            ])
            if app.pages:
                lines.append(V.corpus_summary(app.pages, app.gt, app.replays))
        empty = not app.pages and app.scan_done
        if empty:
            where = ", ".join(rel(p) for p in app.ws.inputs)
            lines.append([("No scans found under " + where + ". ", V.ROLE_WITHHELD),
                          ("This repository ships none, because the real slips are "
                           "patient data.", V.PLAIN)])
            if not app.demo:
                lines.append([("To see the UI working: press q, then run  ", V.PLAIN),
                              (f"{_python_cmd()} -m src.tui --demo", V.ROLE_STRONG)])
                lines.append([("To use your own slips: put PDFs or images in "
                               + where + " and press s to rescan.", V.PLAIN)])
            # The missing-folder and missing-fixtures notes only repeat the above.
            return self.query_one("#pages-status", Static).update(lines_text(app, lines))
        for p in app.page_problems + ([app.gt_problem] if app.gt_problem else []):
            lines.append([("! ", V.ROLE_DIFF), (p, V.PLAIN)])
        self.query_one("#pages-status", Static).update(lines_text(app, lines))

    # -- scan (worker) ---------------------------------------------------
    @work(thread=True, exclusive=True, group="scan")
    def scan(self) -> None:
        app = self.app
        ws = app.ws
        t0 = time.perf_counter()
        pages, problems = discover_pages(ws.inputs)
        gt, gt_problem = read_fixture_statuses(ws)
        if not post(app, self._scan_started, pages, problems, gt, gt_problem):
            return
        for n, page in enumerate(pages, start=1):
            d = read_dump_status(ws, page.page_id)
            s = read_segment_status(ws, page.page_id)
            r = replay_page(ws, page.page_id)  # cache only, writes nothing
            if not post(app, self._scan_page, n, len(pages), page, d, s, r):
                return
        post(app, self._scan_finished, time.perf_counter() - t0)

    def _scan_started(self, pages, problems, gt, gt_problem) -> None:
        app = self.app
        app.pages, app.page_problems = pages, problems
        app.gt, app.gt_problem = gt, gt_problem
        app.dumps.clear()
        app.segs.clear()
        app.replays.clear()
        app.scan_done = False
        self._rebuild()
        self._show_status(f"scanning {len(pages)} page(s): reading manifests and "
                          f"replaying the extraction cache{V.ELLIPSIS}")

    def _scan_page(self, n, total, page, d, s, r) -> None:
        app = self.app
        if page not in app.pages:  # from a scan that has since been superseded
            return
        app.dumps[page.page_id], app.segs[page.page_id] = d, s
        app.replays[page.page_id] = r
        table = self.query_one("#pages", DataTable)
        for j, cell in enumerate(self._row(n, page)):
            table.update_cell(page.page_id, f"c{j}", cell, update_width=True)
        self._show_status(f"scanning {n}/{total}{V.ELLIPSIS}")

    def _scan_finished(self, seconds: float) -> None:
        app = self.app
        app.scan_done = True
        app.scan_seconds = seconds
        self._show_status()

    # -- actions ---------------------------------------------------------
    def _highlighted(self) -> PageRef | None:
        app = self.app
        if not app.pages:
            return None
        row = self.query_one("#pages", DataTable).cursor_row
        if 0 <= row < len(app.pages):
            return app.pages[row]
        return None

    def action_open_page(self) -> None:
        page = self._highlighted()
        if page is not None:
            self.app.push_screen(PageScreen(page.page_id))

    def action_run(self) -> None:
        page = self._highlighted()
        if page is not None:
            self.app.push_screen(RunScreen(page.page_id))

    def action_eval(self) -> None:
        self.app.push_screen(EvalScreen())

    def action_rescan(self) -> None:
        if not self.app.scan_done:
            self.app.notify("a scan is already running", severity="warning")
            return
        if self.app.busy:
            self.app.notify(f"{self.app.busy} is running; rescan when it finishes",
                            severity="warning")
            return
        self.scan()


# ---------------------------------------------------------------------------
# one page
# ---------------------------------------------------------------------------


class ImagePane(Vertical):
    """One image fitted into a box of cells, under a one-line caption.

    The image is handed over already resized to exactly the cells it gets
    (see :func:`images.to_rgb_for_cells`), so the renderer -- Sixel, Kitty or
    half-blocks -- never rescales it. With no renderer, only the caption
    shows, and it names the file instead.
    """

    def __init__(self, support: IMG.ImageSupport, id: str) -> None:
        super().__init__(id=id, classes="imagepane")
        self.support = support

    def compose(self) -> ComposeResult:
        yield Static("", markup=False, classes="imgcap")
        if self.support.available:
            yield self.support.widget(None, classes="img")

    def caption(self, text: Text) -> None:
        self.query_one(".imgcap", Static).update(text)

    def put(self, pil: Any, cols: int = 0, rows: int = 0, indent: int = 1) -> None:
        if not self.support.available:
            return
        w = self.query_one(".img")
        if pil is None or cols <= 0 or rows <= 0:
            w.image = None
            w.display = False
            return
        w.styles.width, w.styles.height = cols, rows
        w.styles.margin = (0, 0, 0, max(0, indent))
        w.image = pil
        w.display = True


#: Decoded crops, by path and mtime: moving the cursor back and forth does
#: not decode the same PNG again.
_DECODED: dict[tuple[str, int], Any] = {}


def decoded(path: Path) -> Any:
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _DECODED:
        if len(_DECODED) > 64:
            _DECODED.clear()
        _DECODED[key] = IMG.read_image(path)
    return _DECODED[key]


class PageScreen(Screen):
    BINDINGS = [
        Binding("escape", "back", "back"),
        Binding("i", "toggle_image", "crop image"),
        Binding("f", "full_page", "full page"),
        Binding("o", "open_image", "open in viewer"),
        Binding("v", "toggle_raw", "raw replies"),
        Binding("n", "step(1)", "next page"),
        Binding("p", "step(-1)", "prev page"),
        Binding("r", "run", "run stages"),
        Binding("e", "eval", "eval"),
        Binding("q", "app.quit", "quit", show=False),
    ]

    #: The crop pane takes at most this share of the right-hand column's
    #: height (above the fields) or width (beside them).
    IMAGE_SHARE_TOP = 0.42
    IMAGE_SHARE_SIDE = 0.5
    #: Narrower than this beside the fields, the crop goes above them instead.
    MIN_SIDE_COLS = 24

    def __init__(self, page_id: str) -> None:
        super().__init__()
        self.page_id = page_id
        self.replay: PageReplay | None = None
        self.show_raw = False
        self._keys: dict[str, tuple[Any, Any]] = {}
        self._crop = None
        self._region = None
        self._field: str | None = None
        #: where the crop pane is now: "top", "side" or "" (hidden)
        self.image_place = ""

    def compose(self) -> ComposeResult:
        support = self.app.images
        yield TopBar(f"page {self.page_id}")
        yield Static("", markup=False, id="page-head")
        with Horizontal(id="page-body"):
            yield DataTable(id="regions", cursor_type="row")
            with Vertical(id="page-right"):
                yield Static("", markup=False, id="region-head")
                yield ImagePane(support, id="crop-top")
                with Horizontal(id="page-lower"):
                    with Vertical(id="page-fields"):
                        yield DataTable(id="fields", cursor_type="row")
                        with VerticalScroll(id="detail-box"):
                            yield Static("", markup=False, id="detail")
                    yield ImagePane(support, id="crop-side")
        yield DraftBar()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        for pane in self.query(ImagePane):
            pane.display = False
        self._load()

    def on_screen_resume(self) -> None:
        if self.app.replays.get(self.page_id) is not self.replay:
            self._load()
        self.query_one(TopBar).refresh_bar()

    def on_resize(self) -> None:
        self.call_after_refresh(self._update_image)

    def _page(self) -> PageRef | None:
        return next((p for p in self.app.pages if p.page_id == self.page_id), None)

    # -- the crop pane ---------------------------------------------------
    def _crop_caption(self, crop: Any, img: Any) -> Text:
        spans: V.Line = [("crop  ", V.ROLE_DIM), (V.region_label(crop), V.PLAIN)]
        if img is not None:
            spans.append((f"  {img.shape[1]}x{img.shape[0]}px", V.ROLE_DIM))
        spans.append(("  ·  o opens it", V.ROLE_DIM))
        return lines_text(self.app, [spans])

    def _update_image(self) -> None:
        """Show the selected crop beside (or above) its fields, or hide it."""
        if not self.is_mounted:
            return
        top = self.query_one("#crop-top", ImagePane)
        side = self.query_one("#crop-side", ImagePane)
        support: IMG.ImageSupport = self.app.images
        if not self.app.show_crop_image:
            top.display = side.display = False
            self.image_place = ""
            return
        crop = self._crop
        path = crop.crop_path if crop is not None else None
        img = decoded(path) if path is not None and crop.crop_exists else None
        if img is None or not support.available:
            # One line instead of a picture: what is missing, and where.
            if crop is None:
                spans: V.Line = [("crop  ", V.ROLE_DIM), ("no crop for this region", V.ROLE_DIM)]
            elif path is None or not crop.crop_exists:
                spans = [("crop  ", V.ROLE_DIM), (V.region_label(crop), V.PLAIN),
                         ("  no crop file", V.ROLE_WITHHELD),
                         (f"  {rel(path)}" if path is not None else "", V.ROLE_DIM)]
            elif img is None:
                spans = [("crop  ", V.ROLE_DIM), (rel(path), V.PLAIN),
                         ("  could not be decoded", V.ROLE_WITHHELD)]
            else:
                spans = [("crop  ", V.ROLE_DIM), (rel(path), V.PLAIN),
                         (f"  {img.shape[1]}x{img.shape[0]}px", V.ROLE_DIM),
                         (f"  ·  {support.note}  ·  o opens it", V.ROLE_DIM)]
            side.display = False
            top.display = True
            top.styles.height = 1
            top.caption(lines_text(self.app, [spans]))
            top.put(None)
            self.image_place = "top"
            return

        right = self.query_one("#page-right").content_size
        if right.width <= 0 or right.height <= 0:
            self.call_after_refresh(self._update_image)
            return
        ih, iw = img.shape[:2]
        ppc = support.px_per_cell
        avail_h = right.height - 1  # the region head
        # Above the fields: full width, a share of the height.
        top_fit = IMG.fit_cells(iw, ih, right.width - 2,
                                max(3, int(avail_h * self.IMAGE_SHARE_TOP) - 1), ppc)
        # Beside them: what the fields table leaves of the width (it is never
        # pushed into a horizontal scroll), at most a share, full height.
        fields_w = self.query_one("#fields", DataTable).virtual_size.width + 2
        side_cols = min(right.width - fields_w, int(right.width * self.IMAGE_SHARE_SIDE)) - 3
        side_fit = (IMG.fit_cells(iw, ih, side_cols, avail_h - 1, ppc)
                    if side_cols >= self.MIN_SIDE_COLS else (0, 0))
        place = "top" if top_fit[0] * top_fit[1] >= side_fit[0] * side_fit[1] else "side"
        cols, rows = top_fit if place == "top" else side_fit
        pane, other = (top, side) if place == "top" else (side, top)
        other.display = False
        other.put(None)
        pane.display = True
        if place == "top":
            pane.styles.height = rows + 1
            pane.styles.width = "1fr"
        else:
            pane.styles.width = max(cols, self.MIN_SIDE_COLS) + 3
            pane.styles.height = "1fr"
        pane.caption(self._crop_caption(crop, img))
        pane.put(IMG.to_rgb_for_cells(img, cols, rows, ppc), cols, rows)
        self.image_place = place

    def _selected_box(self) -> str | None:
        if self._crop is not None:
            return IMG.box_key(self._crop.segment_region, self._crop.line_index)
        if self._region is not None:
            return self._region.segment_region
        return None

    def _load(self) -> None:
        replay = self.app.replays.get(self.page_id)
        if replay is None:
            self.query_one("#detail", Static).update(
                lines_text(self.app, [[(f"replaying the cache for {self.page_id}{V.ELLIPSIS}",
                                        V.ROLE_DIM)]]))
            self._replay_worker()
        else:
            self._show(replay)

    @work(thread=True, exclusive=True, group="page-replay")
    def _replay_worker(self) -> None:
        r = replay_page(self.app.ws, self.page_id)  # cache only, writes nothing
        post(self.app, self._replayed, r)

    def _replayed(self, r: PageReplay) -> None:
        self.app.replays[self.page_id] = r
        self._show(r)

    def _show(self, replay: PageReplay) -> None:
        app = self.app
        self.replay = replay
        page = self._page()
        head = V.page_head(self.page_id, page.source_label if page is not None else "",
                           app.gt.get(self.page_id), replay,
                           requires_sound_geometry(app.ws.extract_cfg))
        self.query_one("#page-head", Static).update(lines_text(app, head))

        table = self.query_one("#regions", DataTable)
        previous = None
        if table.row_count and 0 <= table.cursor_row < table.row_count:
            previous = list(self._keys)[table.cursor_row] if self._keys else None
        rows = V.region_rows(replay)
        self._keys = {}
        for key, _row in rows:
            region_name, line = key.split(":", 1)
            rv = next(r for r in replay.regions if r.region == region_name)
            crop = None
            if line != "none":
                idx = None if line == "" else int(line)
                crop = next((c for c in rv.crops if c.line_index == idx), None)
            self._keys[key] = (rv, crop)
        fill_table(app, table, V.REGION_COLUMNS, [r for _, r in rows], [k for k, _ in rows])
        keys = list(self._keys)
        if keys:
            index = keys.index(previous) if previous in keys else 0
            table.move_cursor(row=index)
            self._show_region(keys[index])

    # A refill posts a highlight for row 0 that can arrive after the cursor
    # was moved programmatically; only an event for the row the cursor is on
    # now is acted on.
    @on(DataTable.RowHighlighted, "#regions")
    def _region_moved(self, event: DataTable.RowHighlighted) -> None:
        if (event.cursor_row == event.data_table.cursor_row
                and event.row_key.value in self._keys):
            self._show_region(event.row_key.value)

    @on(DataTable.RowHighlighted, "#fields")
    def _field_moved(self, event: DataTable.RowHighlighted) -> None:
        if (event.cursor_row == event.data_table.cursor_row
                and self._crop is not None and event.row_key.value in self._crop.fields):
            self._show_field(event.row_key.value)

    def _show_region(self, key: str) -> None:
        app = self.app
        rv, crop = self._keys[key]
        if crop is self._crop and rv is self._region and crop is not None:
            return
        self._region, self._crop = rv, crop
        self.query_one("#region-head", Static).update(lines_text(app, [V.region_head(rv, crop)]))
        # After the fields table is refilled and laid out: its width decides
        # whether the crop fits beside it.
        self.call_after_refresh(self._update_image)
        fields = self.query_one("#fields", DataTable)
        if crop is None:
            fill_table(app, fields, V.FIELD_COLUMNS, [])
            self._field = None
            detail = V.region_problem_detail(
                rv, self.replay.segment if self.replay is not None else None,
                requires_sound_geometry(app.ws.extract_cfg))
            self.query_one("#detail", Static).update(lines_text(app, detail))
            return
        rows = V.field_rows(crop, app.ws.extract_cfg)
        fill_table(app, fields, V.FIELD_COLUMNS, [r for _, r in rows], [k for k, _ in rows])
        keep = self._field if self._field in crop.fields else crop.fields[0]
        fields.move_cursor(row=list(crop.fields).index(keep))
        self._show_field(keep)

    def _show_field(self, name: str) -> None:
        app = self.app
        self._field = name
        lines = V.field_detail(self._crop, name, app.ws.extract_cfg, self.show_raw)
        self.query_one("#detail", Static).update(lines_text(app, lines))

    # -- actions ---------------------------------------------------------
    def action_back(self) -> None:
        self.app.pop_screen()

    def action_toggle_raw(self) -> None:
        self.show_raw = not self.show_raw
        if self._crop is not None and self._field is not None:
            self._show_field(self._field)

    def action_toggle_image(self) -> None:
        self.app.show_crop_image = not self.app.show_crop_image
        self._update_image()

    def action_full_page(self) -> None:
        if self.replay is None:
            return
        labels: dict[str, str] = {}
        for rv in self.replay.regions:
            for crop in rv.crops:
                labels[IMG.box_key(crop.segment_region, crop.line_index)] = V.region_label(crop)
            labels.setdefault(rv.segment_region, "rx" if rv.per_line else rv.region)
        self.app.push_screen(FullPageScreen(self.page_id, self._selected_box(), labels))

    def action_open_image(self) -> None:
        crop = self._crop
        if crop is None or crop.crop_path is None:
            self.app.notify("no crop for this region", severity="warning")
            return
        ok, msg = IMG.open_in_viewer(self.app.ws, crop.crop_path)
        self.app.notify(msg, severity="information" if ok else "warning")

    def action_step(self, delta: int) -> None:
        pages = self.app.pages
        ids = [p.page_id for p in pages]
        if self.page_id not in ids or len(ids) < 2:
            return
        nxt = ids[(ids.index(self.page_id) + int(delta)) % len(ids)]
        self.app.switch_screen(PageScreen(nxt))

    def action_run(self) -> None:
        self.app.push_screen(RunScreen(self.page_id))

    def action_eval(self) -> None:
        self.app.push_screen(EvalScreen())


# ---------------------------------------------------------------------------
# one page, the whole image
# ---------------------------------------------------------------------------

BOX_COLUMNS = [("region", False), ("x0,y0", True), ("w x h", True)]


class FullPageScreen(Screen):
    """The page image with Phase 2's boxes outlined; the highlighted row's box
    is drawn thicker. Boxes are drawn only on an image proven to be the one
    the crops were cut from (see :func:`images.load_full_page`)."""

    BINDINGS = [
        Binding("escape", "back", "back"),
        Binding("o", "open_image", "open in viewer"),
        Binding("q", "app.quit", "quit", show=False),
    ]

    def __init__(self, page_id: str, selected: str | None,
                 labels: dict[str, str] | None = None) -> None:
        super().__init__()
        self.page_id = page_id
        self.selected = selected
        self.labels = labels or {}
        self.full: IMG.FullPage | None = None
        self._keys: list[str] = []
        self._has_lines = False

    def compose(self) -> ComposeResult:
        yield TopBar(f"page {self.page_id} · full page")
        yield Static("", markup=False, id="fp-head")
        with Horizontal(id="fp-body"):
            yield ImagePane(self.app.images, id="fp-image")
            with Vertical(id="fp-side"):
                yield DataTable(id="fp-boxes", cursor_type="row")
                yield Static("", markup=False, id="fp-note")
        yield DraftBar()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.query_one("#fp-head", Static).update(lines_text(
            self.app, [[(f"loading the page image{V.ELLIPSIS}", V.ROLE_DIM)]]))
        self._load_worker()

    @work(thread=True, exclusive=True, group="full-page")
    def _load_worker(self) -> None:
        app = self.app
        page = next((p for p in app.pages if p.page_id == self.page_id), None)
        if page is None:
            fp = IMG.FullPage(page_id=self.page_id, note="this page is not in the page list")
        else:
            seg_dir = Path(app.ws.segments_root) / self.page_id
            fp = IMG.load_full_page(app.ws, page, seg_dir, load_page_image)
        post(app, self._loaded, fp)

    def _loaded(self, fp: IMG.FullPage) -> None:
        self.full = fp
        app = self.app
        head: V.Line = [(fp.what or "no image", V.PLAIN)]
        if fp.path is not None:
            head.append((f"  {rel(fp.path)}", V.ROLE_DIM))
        if fp.image is not None:
            head.append((f"  {fp.image.shape[1]}x{fp.image.shape[0]}px", V.ROLE_DIM))
        note_role = V.ROLE_DIM if fp.boxes_drawn else V.ROLE_WITHHELD
        lines = [head, [(fp.note, note_role)]]
        self.query_one("#fp-head", Static).update(lines_text(app, lines))

        table = self.query_one("#fp-boxes", DataTable)
        boxes = fp.geometry.boxes if (fp.geometry is not None and fp.boxes_drawn) else []
        self._keys = [b.key for b in boxes]
        self._has_lines = any(b.line for b in boxes)
        rows = [[V.text(self.labels.get(b.key, b.key)), V.text(f"{b.x0},{b.y0}"),
                 V.text(f"{b.w}x{b.h}")] for b in boxes]
        for r in rows:
            for i in (1, 2):
                r[i] = V.Cell(r[i].text, V.ROLE_DIM, True)
        fill_table(app, table, BOX_COLUMNS, rows, self._keys)
        if self.selected in self._keys:
            table.move_cursor(row=self._keys.index(self.selected))
        elif self._keys:
            self.selected = self._keys[0]
        table.focus()
        self.call_after_refresh(self._draw)

    @on(DataTable.RowHighlighted, "#fp-boxes")
    def _box_moved(self, event: DataTable.RowHighlighted) -> None:
        if (event.cursor_row == event.data_table.cursor_row
                and event.row_key.value in self._keys and event.row_key.value != self.selected):
            self.selected = event.row_key.value
            self._draw()

    def on_resize(self) -> None:
        self.call_after_refresh(self._draw)

    def _draw(self) -> None:
        fp = self.full
        if fp is None or not self.is_mounted:
            return
        pane = self.query_one("#fp-image", ImagePane)
        support: IMG.ImageSupport = self.app.images
        label = self.labels.get(self.selected or "", self.selected or "")
        cap: V.Line = [("page  ", V.ROLE_DIM), (self.page_id, V.PLAIN)]
        if fp.boxes_drawn and self.selected:
            cap += [("  ·  highlighted ", V.ROLE_DIM), (label, V.PLAIN)]
        if fp.image is None or not support.available:
            where = rel(fp.path) if fp.path is not None else "-"
            why = "no image" if fp.image is None else support.note
            cap += [(f"  ·  {why}  ·  {where}  ·  o opens it", V.ROLE_DIM)]
            pane.caption(lines_text(self.app, [cap]))
            pane.put(None)
            return
        box = pane.content_size
        if box.width <= 0 or box.height <= 1:
            self.call_after_refresh(self._draw)
            return
        h, w = fp.image.shape[:2]
        cols, rows = IMG.fit_cells(w, h, box.width - 2, box.height - 1, support.px_per_cell)
        pane.caption(lines_text(self.app, [cap]))
        lines_drawn = IMG.draws_all_lines(rows, support.px_per_cell)
        note: V.Line = []
        if fp.boxes_drawn:
            note = [("outlines: regions in blue", V.ROLE_DIM)]
            if self._has_lines:
                note.append((", prescription lines in light blue" if lines_drawn else
                             "; at this resolution only the selected prescription "
                             "line is outlined", V.ROLE_DIM))
            note.append(("; magenta marks the selected row. o opens the page with "
                         "its boxes in the system viewer", V.ROLE_DIM))
        self.query_one("#fp-note", Static).update(lines_text(self.app, [note] if note else []))
        pane.put(IMG.render_full_page(fp, cols, rows, support.px_per_cell, self.selected),
                 cols, rows, indent=1 + (box.width - 2 - cols) // 2)

    def action_back(self) -> None:
        self.app.pop_screen()

    def action_open_image(self) -> None:
        fp = self.full
        if fp is None or fp.image is None:
            self.app.notify("no page image to open", severity="warning")
            return
        path = fp.path
        if fp.boxes_drawn or path is None:
            # The boxes exist only on screen; write them out where the TUI
            # writes its own output, then open that file.
            path = Path(self.app.ws.out_dir) / "page_views" / f"{self.page_id}_regions.png"
            try:
                IMG.write_png(path, IMG.full_resolution_overlay(fp, self.selected))
            except OSError as exc:
                self.app.notify(f"could not write {path.name}: {exc}", severity="warning")
                return
        ok, msg = IMG.open_in_viewer(self.app.ws, path)
        self.app.notify(msg, severity="information" if ok else "warning")


# ---------------------------------------------------------------------------
# run stages for one page
# ---------------------------------------------------------------------------

STAGES = ("preprocess", "segment", "extract")


def _group_blocked(blocked: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    """``[(reason, [crop labels])]`` from ``InferencePlan.blocked``, in order."""
    groups: dict[str, list[str]] = {}
    for label, why in blocked:
        groups.setdefault(why, []).append(label)
    return list(groups.items())


class RunScreen(Screen):
    BINDINGS = [
        Binding("1", "start('preprocess')", "preprocess"),
        Binding("2", "start('segment')", "segment"),
        Binding("3", "start('extract')", "extract (replay)"),
        Binding("a", "start('all')", "all stages"),
        Binding("X", "infer", "infer missing (Ollama)"),
        Binding("c", "cancel", "cancel inference"),
        Binding("escape", "back", "back"),
        Binding("q", "app.quit", "quit", show=False),
    ]

    def __init__(self, page_id: str) -> None:
        super().__init__()
        self.page_id = page_id
        self._cancel = threading.Event()
        self._sent = 0

    def compose(self) -> ComposeResult:
        yield TopBar(f"run {self.page_id}")
        yield Static("", markup=False, id="run-head")
        yield DataTable(id="stages", cursor_type="none")
        yield Static("", markup=False, id="run-progress")
        yield Log(id="run-log", highlight=False)
        yield DraftBar()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        app = self.app
        page = self._page()
        ws = app.ws
        head: list[V.Line] = [
            [(self.page_id, V.PLAIN),
             (f"   {page.source_label}" if page else "   (not in the page list)", V.ROLE_DIM)],
            [("preprocess ", V.ROLE_DIM), ("python -m src.preprocess run <file> --dump-intermediates", V.PLAIN),
             (f"  -> {rel(ws.dumps_root)}/{self.page_id}/", V.ROLE_DIM)],
            [("segment    ", V.ROLE_DIM), ("python -m src.segment run <file> --dump-crops", V.PLAIN),
             (f"  -> {rel(ws.segments_root)}/{self.page_id}/", V.ROLE_DIM)],
            [("extract    ", V.ROLE_DIM),
             ("python -m src.extract regions --page-id <id>, cache replay only", V.PLAIN),
             (f"  <- {rel(ws.cache_root)}/", V.ROLE_DIM)],
            [("infer (X)  ", V.ROLE_DIM),
             ("sends ONLY the passes missing from the cache, after showing the Ollama "
              "version and asking you to confirm; never re-sends a cached pass", V.ROLE_DIM)],
        ]
        if app.demo:
            head.append([("DEMO       ", V.ROLE_STRONG),
                         ("1 and 3 run for real on the demo page; 2 (segment) and X "
                          "(infer) are off: no letterhead templates are shipped and the "
                          "demo never contacts Ollama", V.ROLE_DIM)])
        self.query_one("#run-head", Static).update(lines_text(app, head))
        table = self.query_one("#stages", DataTable)
        for i, (label, right) in enumerate([("stage", False), ("status", False),
                                            ("time", True), ("result", False)]):
            table.add_column(Text(label, justify="right" if right else "left"), key=f"c{i}")
        for st in STAGES:
            table.add_row(*[cell_text(app, c) for c in self._initial_row(st)], key=st)
        self._log("ready. Nothing has been run on this screen yet.")

    def _page(self) -> PageRef | None:
        return next((p for p in self.app.pages if p.page_id == self.page_id), None)

    def _initial_row(self, stage: str) -> V.Row:
        app = self.app
        pid = self.page_id
        if stage == "preprocess":
            d = app.dumps.get(pid)
            if d is None or not d.present:
                return [V.text(stage), V.text("no dumps", V.ROLE_DIM), V.num(None), V.text("")]
            detail = f"{d.n_steps} steps" + (f", skew {d.skew}" if d.skew else "") + (
                f", fg {d.fg_ratio:.4f}" if d.fg_ratio is not None else "")
            return [V.text(stage), V.text("on disk", V.ROLE_DIM), V.num(d.total_s, ".2f"),
                    V.text(detail)]
        if stage == "segment":
            s = app.segs.get(pid)
            if s is None or (not s.present and not s.error):
                return [V.text(stage), V.text("no crops", V.ROLE_DIM), V.num(None), V.text("")]
            return [V.text(stage), V.text("on disk", V.ROLE_DIM), V.num(None),
                    V.segment_detail(s)]
        r = app.replays.get(pid)
        if r is None:
            return [V.text(stage), V.text("-", V.ROLE_DIM), V.num(None), V.text("")]
        if r.fully_refused:
            status = V.text("refused", V.ROLE_WITHHELD)
        elif not r.crops:
            status = V.text("no crops", V.ROLE_DIM)
        elif r.n_passes_present == 0:
            status = V.text("not cached", V.ROLE_DIM)
        else:
            status = V.text("in cache", V.ROLE_DIM)
        return [V.text(stage), status, V.num(None), V.text(summarise_replay(r).summary)]

    def _set_row(self, stage: str, row: V.Row) -> None:
        table = self.query_one("#stages", DataTable)
        for j, c in enumerate(row):
            table.update_cell(stage, f"c{j}", cell_text(self.app, c), update_width=True)

    def _log(self, message: str) -> None:
        log = self.query_one("#run-log", Log)
        for i, line in enumerate(message.splitlines() or [""]):
            log.write_line(f"{_now() if i == 0 else ' ' * 8} {line}")

    def _progress(self, text: str) -> None:
        self.query_one("#run-progress", Static).update(Text(text))

    def _safe(self, fn: Callable[..., Any], *args: Any) -> None:
        post(self.app, fn, *args)

    # -- stage runs ------------------------------------------------------
    def action_start(self, which: str) -> None:
        app = self.app
        if not self._can_start():
            return
        stages = list(STAGES) if which == "all" else [which]
        if app.demo and "segment" in stages:
            # No letterhead templates in demo mode: the segment stage would
            # fail, and its synthetic outputs are what the other screens show.
            self._log(DEMO_SEGMENT_UNAVAILABLE)
            stages = [st for st in stages if st != "segment"]
            if not stages:
                app.notify("segmentation is not available in demo mode (see the log)",
                           severity="warning")
                return
            self._log(f"running the rest: {', '.join(stages)}")
        if "segment" in stages:
            s = read_segment_status(app.ws, self.page_id)
            if s.present:
                body = lines_text(app, [
                    [(f"Overwrite {rel(s.seg_dir)}/ ?", V.PLAIN)],
                    [],
                    [("Segmentation rewrites the region crops, overlay and manifest for "
                      "this page. The extraction cache is keyed on each crop's exact bytes: "
                      "a crop that comes out different no longer matches its cached readings, "
                      "and the screen will say which ones changed.", V.ROLE_DIM)],
                ])
                app.push_screen(ConfirmScreen("re-run segmentation", body, "overwrite"),
                                callback=lambda ok: self._begin(stages) if ok else
                                self._log("segment: cancelled at the confirmation; nothing written."))
                return
        self._begin(stages)

    def _can_start(self) -> bool:
        app = self.app
        if self._page() is None:
            app.notify("this page is not in the page list (rescan)", severity="warning")
            return False
        if not app.scan_done:
            app.notify("the page list is still being scanned", severity="warning")
            return False
        if app.busy:
            app.notify(f"{app.busy} is already running", severity="warning")
            return False
        return True

    def _begin(self, stages: list[str]) -> None:
        self.app.busy = f"stage run ({', '.join(stages)})"
        self._run_stages(stages)

    @work(thread=True, exclusive=True, group="run")
    def _run_stages(self, stages: list[str]) -> None:
        app = self.app
        ws = app.ws
        page = self._page()
        for st in stages:
            self._safe(self._stage_started, st)
            if st == "preprocess":
                rep = run_preprocess_stage(ws, page)
            elif st == "segment":
                rep = run_segment_stage(ws, page)
            else:
                replay = replay_page(ws, self.page_id, write_output=True,
                                     progress=lambda n, t, c: self._safe(
                                         self._progress, f"extract: {n}/{t} {crop_label(c)}"))
                rep = summarise_replay(replay)
                self._safe(self._store_replay, replay)
            self._safe(self._stage_finished, rep)
            if st == "segment" and "extract" not in stages:
                # Crops may have changed under the cached readings; refresh the
                # in-memory replay (cache only, no writes) so every screen agrees.
                self._safe(self._store_replay, replay_page(ws, self.page_id))
            if rep.status == "failed":
                self._safe(self._log, f"{st}: failed, later stages not run.")
                break
        self._safe(self._run_done)

    def _stage_started(self, stage: str) -> None:
        self._set_row(stage, [V.text(stage), V.text(f"running{V.ELLIPSIS}"), V.num(None),
                              V.text("")])
        self._progress(f"{stage}: running{V.ELLIPSIS}")
        self._log(f"{stage}: started")

    def _stage_finished(self, rep: StageReport) -> None:
        app = self.app
        role = {"ok": V.PLAIN, "warn": V.ROLE_DIFF, "failed": V.ROLE_WITHHELD}[rep.status]
        label = {"ok": "done", "warn": "WARN", "failed": "FAILED"}[rep.status]
        self._set_row(rep.stage, [V.text(rep.stage), V.text(label, role),
                                  V.num(rep.duration_s, ".2f"),
                                  V.text(rep.error or rep.summary)])
        self._log(f"{rep.stage}: {label} in {rep.duration_s:.2f}s  {rep.error or rep.summary}")
        for line in rep.lines:
            self._log(f"  {line}")
        if rep.stage == "preprocess":
            app.dumps[self.page_id] = read_dump_status(app.ws, self.page_id)
        if rep.stage == "segment":
            app.segs[self.page_id] = read_segment_status(app.ws, self.page_id)

    def _store_replay(self, replay: PageReplay) -> None:
        self.app.replays[self.page_id] = replay

    def _run_done(self) -> None:
        self.app.busy = ""
        self._progress("")

    # -- explicit inference ----------------------------------------------
    def action_infer(self) -> None:
        if self.app.demo:
            # Before anything else, including the cache check: demo mode never
            # builds a client, let alone contacts Ollama.
            self._log(DEMO_INFER_UNAVAILABLE)
            self.app.notify("inference is not available in demo mode", severity="warning")
            return
        if not self._can_start():
            return
        self.app.busy = "inference check"
        self._log("infer: checking which passes are missing from the cache "
                  "(cache only, nothing sent)")
        self._infer_check()

    @work(thread=True, exclusive=True, group="run")
    def _infer_check(self) -> None:
        app = self.app
        ws = app.ws
        replay = replay_page(ws, self.page_id)  # cache only, writes nothing
        self._safe(self._store_replay, replay)
        plan = plan_inference(replay)
        seg = replay.segment
        if seg is not None and seg.present and not seg.anchored:
            self._safe(self._log, f"  Phase 2 frame {seg.frame_kind}: "
                                  f"{seg.frame_reason or 'no reason recorded'}")
        # One line per reason, naming the crops it blocks.
        for why, labels in _group_blocked(plan.blocked):
            self._safe(self._log, f"  cannot be extracted ({why}): {', '.join(labels)}; "
                                  f"inference cannot fix that")
        if not plan.missing:
            if replay.fully_refused:
                msg = ("infer: nothing to send -- the pipeline refuses to extract any "
                       "region of this page (bad geometry, above). Ollama was not contacted.")
            elif not replay.crops:
                msg = ("infer: nothing to send -- no region of this page can be extracted "
                       "(above). Ollama was not contacted.")
            elif plan.blocked:
                msg = ("infer: nothing to send -- every extractable pass is already cached; "
                       "the rest cannot be extracted (above). Ollama was not contacted.")
            else:
                msg = ("infer: nothing to send -- every extractable pass for this page is "
                       "already cached. Ollama was not contacted.")
            self._safe(self._log, msg)
            self._safe(self._run_done)
            return
        # The first request of the action, before anything is sent.
        try:
            version, url = ollama_version(ws)
        except Exception as exc:
            self._safe(self._log, f"infer: Ollama version check failed, nothing sent: {exc}")
            self._safe(self._set_ollama, "unreachable (version check failed)")
            self._safe(self._run_done)
            return
        self._safe(self._set_ollama, f"{version} (version checked, nothing sent)")
        self._safe(self._ask_infer, plan, version, url)

    def _set_ollama(self, state: str) -> None:
        self.app.ollama_state = state
        self.app.refresh_bars()

    def _ask_infer(self, plan: InferencePlan, version: str, url: str) -> None:
        app = self.app
        replay = app.replays.get(self.page_id)
        seg = replay.segment if replay is not None else None
        lines: list[V.Line] = [
            [("Ollama version ", V.ROLE_DIM), (version, V.ROLE_STRONG), (f"   at {url}", V.ROLE_DIM)],
            [("model          ", V.ROLE_DIM), (app.ws.model, V.PLAIN)],
            [("page           ", V.ROLE_DIM), (self.page_id, V.PLAIN)],
        ]
        if seg is not None and seg.present:
            # The frame the crops were cut with: a degraded one places them
            # less precisely, and the operator should know before sending.
            lines.append([("Phase 2 frame  ", V.ROLE_DIM), (seg.frame_kind, V.PLAIN)]
                         + ([("  degraded: ", V.ROLE_DIM), (seg.frame_reason, V.PLAIN)]
                            if seg.degraded else []))
        if plan.blocked:
            lines.append([("not sendable   ", V.ROLE_DIM),
                          ("; ".join(f"{why}: {', '.join(labels)}"
                                     for why, labels in _group_blocked(plan.blocked)),
                           V.ROLE_WITHHELD)])
        lines += [
            [],
            [(f"{len(plan.missing)} pass(es) have no cache entry and would be sent:", V.PLAIN)],
        ]
        for label, tag, version_name in plan.missing[:12]:
            lines.append([("  ", V.PLAIN), (f"{label} pass {tag}", V.PLAIN),
                          (f"  ({version_name})", V.ROLE_DIM)])
        if len(plan.missing) > 12:
            lines.append([(f"  {V.ELLIPSIS} and {len(plan.missing) - 12} more", V.ROLE_DIM)])
        lines += [
            [],
            [("Cached passes are reused, not re-sent (no refresh). The cache key does not "
              "include the Ollama version, so check the version above matches the one the "
              "cache was built with before mixing readings.", V.ROLE_DIM)],
        ]
        app.push_screen(ConfirmScreen("send inference requests to Ollama?",
                                      lines_text(app, lines), "send"),
                        callback=lambda ok: self._infer_answer(ok, plan, version))

    def _infer_answer(self, ok: bool, plan: InferencePlan, version: str) -> None:
        if not ok:
            self._log("infer: cancelled at the confirmation; nothing was sent.")
            self._run_done()
            return
        self.app.busy = "inference"
        self.app.inferring = True
        self.app.refresh_bars()
        self._cancel.clear()
        self._log(f"infer: sending {len(plan.missing)} pass(es) to Ollama {version} "
                  f"(press c to stop after the current crop)")
        self._infer_run(version)

    @work(thread=True, exclusive=True, group="run")
    def _infer_run(self, version: str) -> None:
        app = self.app
        ws = app.ws
        try:
            client = ws.client_factory(ws.extract_cfg)
            notes = client.preflight()
        except Exception as exc:
            self._safe(self._log, f"infer: preflight failed, nothing sent: {exc}")
            self._safe(self._infer_done, None, version)
            return
        for note in notes:
            self._safe(self._log, f"  preflight ok: {note}")
        replay = replay_page(
            ws, self.page_id, infer=True, client=client, write_output=True,
            cancel=self._cancel.is_set,
            progress=lambda n, t, c: self._safe(self._progress, f"infer: {n}/{t} {crop_label(c)}"),
        )
        self._safe(self._infer_done, replay, version)

    def _infer_done(self, replay: PageReplay | None, version: str) -> None:
        app = self.app
        if replay is not None:
            sent = sum(1 for c in replay.crops for _, pv in c.passes()
                       if pv.result is not None and not pv.result.from_cache)
            self._sent += sent
            app.requests_sent += sent
            self._store_replay(replay)
            self._stage_finished(summarise_replay(replay))
            self._log(f"infer: {sent} pass(es) inferred and cached"
                      + (f"; {replay.aborted}" if replay.aborted else ""))
        app.inferring = False
        app.ollama_state = f"{version}: {app.requests_sent} inference request(s) sent this session"
        app.refresh_bars()
        self._run_done()

    def action_cancel(self) -> None:
        if self.app.inferring:
            self._cancel.set()
            self._log("infer: cancel requested; stopping after the current crop.")
        else:
            self.app.notify("no inference run to cancel")

    def action_back(self) -> None:
        if self.app.busy:
            self.app.notify(f"{self.app.busy} is running; wait for it (c stops an "
                            f"inference run after the current crop)", severity="warning")
            return
        self.app.pop_screen()


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


class EvalScreen(Screen):
    BINDINGS = [
        Binding("1", "tab('tab-vitals')", "vitals"),
        Binding("2", "tab('tab-regions')", "regions"),
        Binding("3", "tab('tab-report')", "report"),
        Binding("r", "rerun", "re-run (cache)"),
        Binding("escape", "back", "back"),
        Binding("q", "app.quit", "quit", show=False),
    ]

    def compose(self) -> ComposeResult:
        yield TopBar("eval")
        yield Static("", markup=False, id="eval-head")
        with TabbedContent(initial="tab-vitals", id="eval-tabs"):
            with TabPane("vitals", id="tab-vitals"):
                with ScrollableContainer(classes="evalpane"):
                    yield Static("[5] per-field exact-match accuracy, vitals_column, pass A",
                                 markup=False, classes="section")
                    yield DataTable(id="v-fields", classes="evaltable")
                    yield Static("[6] overall", markup=False, classes="section")
                    yield DataTable(id="v-overall", classes="evaltable")
                    yield Static("[3] outcome per page and field", markup=False, classes="section")
                    yield DataTable(id="v-grid", classes="evaltable")
            with TabPane("regions", id="tab-regions"):
                with ScrollableContainer(classes="evalpane"):
                    yield Static("[3] pass A vs pass B, per region", markup=False,
                                 classes="section")
                    yield DataTable(id="r-ab", classes="evaltable")
                    yield Static("[2] per-field accuracy and character error rate, pass A",
                                 markup=False, classes="section")
                    yield DataTable(id="r-fields", classes="evaltable")
                    yield Static("[5] two-pass agreement -- a signal, not a flag",
                                 markup=False, classes="section")
                    yield DataTable(id="r-agree", classes="evaltable")
                    yield Static("", markup=False, id="r-agree-overall")
                    yield Static("[4] prescription line alignment", markup=False,
                                 classes="section")
                    yield DataTable(id="r-align", classes="evaltable")
            with TabPane("report", id="tab-report"):
                yield Log(id="eval-report", highlight=False, auto_scroll=False)
        yield DraftBar()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        for table in self.query(".evaltable").results(DataTable):
            table.cursor_type = "none"
            table.can_focus = False
        runs = self.app.eval_runs
        if all(k in runs for k in EVAL_KINDS):
            for k in EVAL_KINDS:
                self._show_run(runs[k])
            self._head()
        else:
            self._start()

    def on_screen_resume(self) -> None:
        self.query_one(TopBar).refresh_bar()

    def _start(self) -> None:
        if self.app.busy:
            self.app.notify(f"{self.app.busy} is running; re-run the eval when it finishes",
                            severity="warning")
            return
        self.app.busy = "eval"
        self.query_one("#eval-report", Log).clear()
        self._head(f"running python -m src.eval vitals, then extract -- cache replay, "
                   f"run_extraction_if_missing=false{V.ELLIPSIS}")
        self._eval_worker()

    @work(thread=True, exclusive=True, group="eval")
    def _eval_worker(self) -> None:
        app = self.app
        for kind in EVAL_KINDS:
            run = run_eval(app.ws, kind)
            if app.demo:
                run.output = relabel_eval_output(run.output)
            if not post(app, self._show_run, run):
                return
        post(app, self._eval_done)

    def _eval_done(self) -> None:
        self.app.busy = ""
        self._head()

    def _head(self, running: str = "") -> None:
        app = self.app
        lines: list[V.Line] = []
        if running:
            lines.append([(running, V.ROLE_DIM)])
        if app.pages:
            # app.gt was read from the extract config's fixtures dir.
            lines.append(V.eval_coverage(app.pages, app.gt, rel(app.ws.fixtures_root)))
            if app.ws.fixtures_disagree():
                lines.append([("! ", V.ROLE_DIFF),
                              (f"the eval scores {rel(app.ws.eval_fixtures_root)} "
                               f"([fixtures].dir in {rel(app.ws.eval_config_path)}), not "
                               f"{rel(app.ws.fixtures_root)}", V.PLAIN)])
        for kind in EVAL_KINDS:
            run = app.eval_runs.get(kind)
            if run is None:
                continue
            if run.ok:
                lines.append([
                    (f"{kind:<8}", V.PLAIN), (V.eval_summary_line(kind, run.metrics), V.PLAIN),
                    (f"   exit 0 in {run.duration_s:.1f}s  ·  {rel(run.json_path)}", V.ROLE_DIM),
                ])
            else:
                lines.append([(f"{kind:<8}", V.PLAIN), ("FAILED ", V.ROLE_WITHHELD),
                              (run.error or f"exit {run.exit_code}", V.PLAIN)])
        if not running and app.eval_runs:
            lines.append([("cache replay of the eval CLI: no Ollama preflight, no inference; "
                           "a cache miss fails the run instead of re-inferring. "
                           "Config used: ", V.ROLE_DIM),
                          (rel(app.ws.out_dir / "eval_cache_only.toml"), V.ROLE_DIM)])
        self.query_one("#eval-head", Static).update(lines_text(app, lines))

    def _show_run(self, run: EvalRun) -> None:
        app = self.app
        app.eval_runs[run.kind] = run
        log = self.query_one("#eval-report", Log)
        log.write_line(f"$ {run.command}")
        log.write_line(f"  exit {run.exit_code}  ·  {run.duration_s:.1f}s"
                       + (f"  ·  {run.error}" if run.error else ""))
        log.write_line("")
        log.write_lines(run.output.splitlines())
        log.write_line("")
        m = run.metrics or {}
        if run.kind == "vitals":
            self._fill("#v-fields", V.vitals_field_table(m))
            self._fill("#v-overall", V.vitals_overall_table(m))
            self._fill("#v-grid", V.vitals_outcome_grid(m))
        else:
            self._fill("#r-ab", V.extract_ab_table(m))
            self._fill("#r-fields", V.extract_field_table(m))
            self._fill("#r-agree", V.extract_agreement_table(m))
            self.query_one("#r-agree-overall", Static).update(
                lines_text(app, V.extract_agreement_overall(m)) if m else Text(""))
            self._fill("#r-align", V.extract_alignment_table(m))
        self._head("" if run.kind == EVAL_KINDS[-1] else
                   f"running python -m src.eval extract{V.ELLIPSIS}")

    def _fill(self, selector: str, table_spec: V.Table) -> None:
        cols, rows = table_spec
        fill_table(self.app, self.query_one(selector, DataTable), cols, rows)

    def action_tab(self, tab_id: str) -> None:
        self.query_one(TabbedContent).active = tab_id

    def action_rerun(self) -> None:
        self._start()

    def action_back(self) -> None:
        self.app.pop_screen()


# ---------------------------------------------------------------------------
# the app
# ---------------------------------------------------------------------------

APP_CSS = """
Screen { background: $background; color: $foreground; }
.topbar { height: 1; padding: 0 1; background: $panel; }
.draftbar { height: 1; padding: 0 1; background: $panel; color: $text-muted; }
#pages-info, #page-head, #run-head, #eval-head { height: auto; padding: 0 1; }
#pages { height: 1fr; }
#pages-status { height: auto; max-height: 8; padding: 0 1; }
#page-body { height: 1fr; }
#regions { width: auto; max-width: 60; height: 1fr; }
#page-right { width: 1fr; height: 1fr; }
#region-head { height: 1; padding: 0 1; }
#page-lower { height: 1fr; }
#page-fields { width: 1fr; height: 1fr; }
#fields { height: auto; max-height: 14; }
#detail-box { height: 1fr; border-top: solid $panel; }
.imagepane { height: auto; }
.imgcap { height: 1; padding: 0 1; }
.img { margin: 0 0 0 1; }
#crop-side { width: 40; height: 1fr; border-left: solid $panel; }
#fp-head { height: auto; padding: 0 1; }
#fp-body { height: 1fr; }
#fp-image { width: 1fr; height: 1fr; }
#fp-side { width: 40; height: 1fr; border-left: solid $panel; }
#fp-boxes { height: auto; max-height: 70%; }
#fp-note { height: auto; padding: 1 1 0 1; }
#detail { padding: 0 1; }
#stages { height: auto; }
#run-progress { height: 1; padding: 0 1; }
#run-log { height: 1fr; border-top: solid $panel; }
#eval-tabs { height: 1fr; }
#eval-tabs > ContentSwitcher { height: 1fr; }
#eval-tabs TabPane { height: 1fr; padding: 0; }
.evalpane { height: 1fr; }
.section { height: auto; padding: 1 1 0 1; color: $text-muted; }
.evaltable { width: auto; height: auto; max-height: 100%; }
#r-agree-overall { height: auto; padding: 1 1 0 1; }
#eval-report { height: 1fr; }
ConfirmScreen { align: center middle; background: $background 70%; }
#dialog { width: 96; max-width: 96%; height: auto; padding: 1 2; background: $surface;
          border: solid $primary; }
#dialog-title { height: auto; text-style: bold; padding: 0 0 1 0; }
#dialog-body { height: auto; }
#dialog-keys { height: auto; padding: 1 0 0 0; }
"""


class MedScribeTUI(App[None]):
    """``python -m src.tui``. See the package docstring for the network posture."""

    TITLE = "MedScribe Local"
    CSS = APP_CSS
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+q", "quit", "quit", show=False)]

    def __init__(self, ws: Workspace, theme: str = "light", demo: bool = False,
                 images: IMG.ImageSupport | None = None) -> None:
        super().__init__()
        #: How slip images are drawn. ``__main__`` asks the terminal (before
        #: the app takes it over); without that, half-blocks, which need no
        #: terminal query and are what a headless test renders.
        self.images = images if images is not None else IMG.init_images("halfcell")
        #: ``i`` on the page screen; kept across pages. On by default: with no
        #: renderer the pane is one line naming the crop file.
        self.show_crop_image = True
        # Textual's only socket code is its devtools client, created above when
        # TEXTUAL=devtools is set and the separate textual-dev package is
        # installed. Drop it unconditionally so it can never connect.
        self.devtools = None
        self._devtools_redirector = None
        self.ws = ws
        #: ``python -m src.tui --demo``: demo workspace, marked as such on
        #: every screen; segmentation and the inference action are refused.
        self.demo = bool(demo)
        self._theme_name = THEMES.get(theme, LIGHT).name
        for t in THEMES.values():
            self.register_theme(t)
        self.pages: list[PageRef] = []
        self.page_problems: list[str] = []
        self.gt: dict[str, str] = {}
        self.gt_problem = ""
        self.dumps: dict[str, Any] = {}
        self.segs: dict[str, Any] = {}
        self.replays: dict[str, PageReplay] = {}
        self.eval_runs: dict[str, EvalRun] = {}
        self.scan_done = False
        self.scan_seconds = 0.0
        #: "" when idle, else what is running (one run at a time).
        self.busy = ""
        self.inferring = False
        self.ollama_state = "not contacted"
        self.requests_sent = 0

    def on_mount(self) -> None:
        self.theme = self._theme_name

    def get_default_screen(self) -> Screen:
        return PagesScreen()

    def refresh_bars(self) -> None:
        for screen in self.screen_stack:
            for bar in screen.query(TopBar):
                bar.refresh_bar()

    async def action_quit(self) -> None:
        if not self.busy:
            self.exit()
            return
        body = Text(f"{self.busy} is still running. Quitting now may leave this page's "
                    f"outputs half-written (and waits for an in-flight Ollama request).")
        self.push_screen(ConfirmScreen("quit while a run is in progress?", body, "quit"),
                         callback=lambda ok: self.exit() if ok else None)


__all__ = ["MedScribeTUI", "THEMES"]
