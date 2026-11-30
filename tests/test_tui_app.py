"""The Textual app, driven headlessly with Textual's Pilot. Synthetic data only.

Each test runs the real app over the synthetic workspace from conftest.py and
presses keys the way an operator would.
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

from conftest import build_synth, needs_templates, outbound
from src.extract.config import prompt_spec
from src.tui import app as A
from src.tui.app import ConfirmScreen, EvalScreen, MedScribeTUI, PageScreen, RunScreen
from textual.widgets import DataTable, Log, Static

SIZE = (160, 48)


def run(coro):
    return asyncio.run(coro)


async def settle(app, pilot, timeout: float = 60.0, until=None) -> None:
    """Wait until the scan is done, nothing is running and ``until()`` holds."""
    waited = 0.0
    while waited < timeout:
        await pilot.pause(0.05)
        waited += 0.05
        if app.scan_done and not app.busy and (until is None or until()):
            await app.workers.wait_for_complete()
            await pilot.pause(0.05)
            return
    raise AssertionError("the app did not settle")


async def wait_for(pilot, cond, timeout: float = 30.0) -> None:
    """Wait for ``cond()`` alone -- e.g. a modal, while the app is (rightly)
    still busy waiting for the answer."""
    waited = 0.0
    while waited < timeout:
        await pilot.pause(0.05)
        waited += 0.05
        if cond():
            await pilot.pause(0.05)
            return
    raise AssertionError("condition not reached")


def row_text(table: DataTable, i: int) -> list[str]:
    return [getattr(c, "plain", str(c)) for c in table.get_row_at(i)]


def static_text(widget: Static) -> str:
    content = widget.content
    return getattr(content, "plain", str(content))


def log_text(app) -> str:
    return "\n".join(app.screen.query_one(Log).lines)


# ---------------------------------------------------------------------------


def test_pages_screen_lists_every_page_with_its_stage_status(synth, network):
    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            table = app.screen.query_one("#pages", DataTable)
            assert table.row_count == 2
            good, bare = row_text(table, 0), row_text(table, 1)
            assert good[1] == synth.good and bare[1] == synth.bare
            # gt, dumps, segment, lines, passes, agree, diff, null, withheld
            assert good[3:] == ["complete", "-", "2-anchor 7/7", "2", "16/16",
                                "11", "7", "3", "6"]
            # no fixture, never segmented: said in words, and no counts to show
            assert bare[3] == "no fixture" and bare[5] == "-"
            assert bare[7:] == ["-", "-", "-", "-", "-"]
            status = static_text(app.screen.query_one("#pages-status", Static))
            assert "nothing was sent to Ollama" in status
            assert "1 with a ground-truth fixture, 1 with none" in status
            assert "ollama: not contacted" in static_text(app.screen.query_one(A.TopBar))
    run(go())
    assert synth.clients == [] and outbound(network) == []


def test_page_screen_browses_regions_values_status_and_reasons(synth, network):
    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("enter")
            await pilot.pause(0.2)
            screen = app.screen
            assert isinstance(screen, PageScreen) and screen.page_id == synth.good
            regions = screen.query_one("#regions", DataTable)
            labels = [row_text(regions, i)[0] for i in range(regions.row_count)]
            assert labels == ["header", "date", "vitals", "complaints", "diagnosis",
                              "investigations", "rx L0", "rx L1"]
            await pilot.press("down", "down")  # -> vitals
            await pilot.pause(0.1)
            fields = screen.query_one("#fields", DataTable)
            rows = {row_text(fields, i)[0]: row_text(fields, i) for i in range(fields.row_count)}
            assert list(rows) == ["wt_kg", "temp_f", "spo2_pct", "hr", "mac_cm", "abd_cm"]
            assert rows["wt_kg"][1:] == ["10.25", "ok", "10.25", "ok", "agree"]
            assert rows["temp_f"][3:] == ["", "OUT-OF-RANGE", "DIFF"]
            assert rows["hr"][4] == "UNPARSEABLE"
            assert rows["abd_cm"][4:] == ["MISSING-KEY", "both null"]
            # into the fields table, down to temp_f: the reason is shown
            await pilot.press("tab", "down")
            await pilot.pause(0.1)
            detail = static_text(screen.query_one("#detail", Static))
            assert "temp_f" in detail and "outside the plausible range" in detail
            assert "raw replies" not in detail
            await pilot.press("v")
            await pilot.pause(0.1)
            detail = static_text(screen.query_one("#detail", Static))
            assert "raw replies" in detail and '"temp_f": 991' in detail
            # next / previous page
            await pilot.press("n")
            await pilot.pause(0.3)
            assert isinstance(app.screen, PageScreen) and app.screen.page_id == synth.bare
            await pilot.press("p")
            await pilot.pause(0.3)
            assert app.screen.page_id == synth.good
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "PagesScreen"
    run(go())
    assert outbound(network) == []


def test_eval_screen_shows_the_eval_clis_tables(synth, network):
    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("e")
            await pilot.pause(0.2)
            assert isinstance(app.screen, EvalScreen)
            await settle(app, pilot, until=lambda: len(app.eval_runs) == 2)
            assert all(r.ok for r in app.eval_runs.values())
            overall = app.screen.query_one("#v-overall", DataTable)
            assert row_text(overall, 0)[1:] == ["0.833", "5/6"]
            ab = app.screen.query_one("#r-ab", DataTable)
            assert ab.row_count == 7
            head = static_text(app.screen.query_one("#eval-head", Static))
            assert "exact-match 5/6" in head and "two-pass agreement 14/21" in head
            await pilot.press("3")
            await pilot.pause(0.1)
            report = "\n".join(app.screen.query_one("#eval-report", Log).lines)
            assert "[6] Overall" in report and "eval_cache_only.toml" in report
            assert "--refresh" not in report.split("\n", 1)[0]
    run(go())
    assert synth.clients == [] and outbound(network) == []


def test_inference_needs_the_version_check_and_an_explicit_yes(synth):
    synth.drop_cache("vitals", "B")

    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("r")
            await pilot.pause(0.2)
            assert isinstance(app.screen, RunScreen) and app.screen.page_id == synth.good

            modal = lambda: isinstance(app.screen, ConfirmScreen)  # noqa: E731

            # 1. X: version first, then a confirmation; answering n sends nothing
            await pilot.press("X")
            await wait_for(pilot, modal)
            body = static_text(app.screen.query_one("#dialog-body", Static))
            assert "9.9.9-test" in body and "vitals pass B" in body
            assert synth.events == ["version"]
            assert app.busy  # nothing else may start while the question is open
            await pilot.press("n")
            await settle(app, pilot)
            assert synth.events == ["version"]
            assert "nothing was sent" in log_text(app)

            # 2. any key other than y does not confirm either
            await pilot.press("X")
            await wait_for(pilot, modal)
            await pilot.press("enter", "space", "a", "1")
            await pilot.pause(0.1)
            assert modal()
            await pilot.press("escape")
            await settle(app, pilot)
            assert "generate" not in synth.events

            # 3. y: preflight, then exactly the one missing pass
            await pilot.press("X")
            await wait_for(pilot, modal)
            await pilot.press("y")
            await settle(app, pilot, until=lambda: "generate" in synth.events)
            assert synth.events == ["version", "version", "version", "preflight", "generate"]
            assert synth.prompts == [str(prompt_spec(synth.cfg, "vitals_v2")["text"]).strip()]
            assert "1 inference request(s) sent" in static_text(app.screen.query_one(A.TopBar))
            assert synth.cache_path("vitals", "B").is_file()
            replay = app.replays[synth.good]
            assert replay.n_passes_present == replay.n_passes
    run(go())


def test_inference_on_a_fully_cached_page_contacts_nothing(synth, network):
    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("r")
            await pilot.pause(0.2)
            await pilot.press("X")
            await settle(app, pilot)
            assert not isinstance(app.screen, ConfirmScreen)
            assert "Ollama was not contacted" in log_text(app)
    run(go())
    assert synth.clients == [] and synth.events == [] and outbound(network) == []


def test_a_failed_version_check_sends_nothing(tmp_path):
    synth = build_synth(tmp_path / "ws", fail_version=True)
    synth.drop_cache("vitals", "B")

    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("r")
            await pilot.pause(0.2)
            await pilot.press("X")
            await settle(app, pilot)
            assert not isinstance(app.screen, ConfirmScreen)
            assert "version check failed, nothing sent" in log_text(app)
    run(go())
    assert synth.events == ["version"]


@needs_templates
def test_run_screen_runs_the_real_stages_on_an_unsegmented_page(synth):
    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("down", "r")
            await pilot.pause(0.2)
            assert app.screen.page_id == synth.bare
            await pilot.press("a")  # no crops on disk yet: no overwrite prompt
            await settle(app, pilot, timeout=120)
            stages = app.screen.query_one("#stages", DataTable)
            status = {row_text(stages, i)[0]: row_text(stages, i)[1] for i in range(3)}
            assert status == {"preprocess": "done", "segment": "WARN", "extract": "WARN"}
            text = log_text(app)
            assert "frame=unanchored: NOT ANCHORED" in text and "not anchored" in text
            # the extract stage names the refusal instead of "no crop"
            assert "the pipeline refused every region (not anchored)" in text
            assert "no crop" not in text
            assert (synth.ws.dumps_root / synth.bare / "manifest.json").is_file()
            await pilot.press("escape")
            await pilot.pause(0.2)
            pages = app.screen.query_one("#pages", DataTable)
            assert row_text(pages, 1)[4:6] == ["5 steps", "UNANCHORED"]
    run(go())
    assert synth.clients == []


def test_re_segmenting_asks_before_overwriting_the_crops(synth):
    manifest = synth.ws.segments_root / synth.good / "manifest.json"
    before = manifest.read_bytes()

    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("r")
            await pilot.pause(0.2)
            await pilot.press("2")
            await pilot.pause(0.2)
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.press("n")
            await settle(app, pilot)
            assert "cancelled at the confirmation; nothing written" in log_text(app)
    run(go())
    assert manifest.read_bytes() == before


def test_back_is_refused_while_a_stage_runs(synth, monkeypatch):
    import threading

    gate = threading.Event()
    real = A.run_preprocess_stage

    def slow(ws, page):
        gate.wait(10)
        return real(ws, page)

    monkeypatch.setattr(A, "run_preprocess_stage", slow)

    async def go():
        app = MedScribeTUI(synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("down", "r")
            await pilot.pause(0.2)
            await pilot.press("1")
            await pilot.pause(0.2)
            assert app.busy
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert isinstance(app.screen, RunScreen)
            gate.set()
            await settle(app, pilot, timeout=120)
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert not isinstance(app.screen, RunScreen)
    run(go())


def test_devtools_client_is_disabled_even_if_requested(synth, monkeypatch):
    class FakeDevtools:
        def __init__(self, *a, **k):
            pass

    client_mod = types.ModuleType("textual_dev.client")
    client_mod.DevtoolsClient = FakeDevtools
    client_mod.DevtoolsLog = object
    redirect_mod = types.ModuleType("textual_dev.redirect_output")
    redirect_mod.StdoutRedirector = FakeDevtools
    monkeypatch.setitem(sys.modules, "textual_dev", types.ModuleType("textual_dev"))
    monkeypatch.setitem(sys.modules, "textual_dev.client", client_mod)
    monkeypatch.setitem(sys.modules, "textual_dev.redirect_output", redirect_mod)
    monkeypatch.setenv("TEXTUAL", "devtools")
    app = MedScribeTUI(synth.ws)
    assert "devtools" in app.features  # Textual did try to enable it ...
    assert app.devtools is None  # ... and the app dropped it


def test_dark_theme_renders(synth):
    async def go():
        app = MedScribeTUI(synth.ws, theme="dark")
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            assert app.theme == "medscribe-dark"
            assert app.screen.query_one("#pages", DataTable).row_count == 2
    run(go())


def test_entry_point_reports_config_errors_before_starting(tmp_path, capsys):
    from src.tui.__main__ import main

    assert main(["--extract-config", str(tmp_path / "missing.toml"), str(tmp_path)]) == 2
    assert "config error" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
