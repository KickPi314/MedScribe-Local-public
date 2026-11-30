"""``python -m src.tui --demo``: the synthetic workspace and the app over it.

The demo is what a reviewer of the public copy sees (it ships no scans,
fixtures, cache or templates). These tests drive it headlessly, check it
contacts nothing, and check that it writes only inside its own temp dir.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from conftest import PROJECT_ROOT, outbound
from src.tui import app as A
from src.tui.app import ConfirmScreen, EvalScreen, MedScribeTUI, PageScreen, RunScreen
from src.tui.demo import FRAMES, build_demo
from textual.widgets import DataTable, Log, Static

SIZE = (160, 48)


async def settle(app, pilot, timeout: float = 60.0, until=None) -> None:
    waited = 0.0
    while waited < timeout:
        await pilot.pause(0.05)
        waited += 0.05
        if app.scan_done and not app.busy and (until is None or until()):
            await app.workers.wait_for_complete()
            await pilot.pause(0.05)
            return
    raise AssertionError("the app did not settle")


def text_of(widget) -> str:
    c = widget.content if isinstance(widget, Static) else widget
    return getattr(c, "plain", str(c))


def row_text(table: DataTable, i: int) -> list[str]:
    return [getattr(c, "plain", str(c)) for c in table.get_row_at(i)]


def log_text(app) -> str:
    return "\n".join(app.screen.query_one(Log).lines)


async def tour(app: MedScribeTUI, pilot, demo_pages: dict[str, str]) -> None:
    """Pages list -> a page -> the refused page -> the run screen -> eval."""
    await settle(app, pilot)
    bar = text_of(app.screen.query_one(A.TopBar))
    assert "DEMO · synthetic data" in bar and "ollama: not contacted" in bar
    assert "DRAFT" in text_of(app.screen.query_one(A.DraftBar))
    table = app.screen.query_one("#pages", DataTable)
    ids = list(demo_pages.values())
    assert table.row_count == len(ids) == 6
    assert [row_text(table, i)[1] for i in range(table.row_count)] == ids
    gt = [row_text(table, i)[3] for i in range(table.row_count)]
    assert gt == ["complete", "complete"] + ["no fixture"] * 4
    status = text_of(app.screen.query_one("#pages-status", Static))
    assert "nothing was sent to Ollama" in status

    # one page, region by region: agree / diff / withheld, and why
    await pilot.press("enter")
    await pilot.pause(0.3)
    screen = app.screen
    assert isinstance(screen, PageScreen) and screen.page_id == demo_pages["mixed"]
    assert screen.query_one("#regions", DataTable).row_count == 8
    await pilot.press("down", "down", "tab", "down")  # vitals -> temp_f
    await pilot.pause(0.2)
    detail = text_of(screen.query_one("#detail", Static))
    assert "outside the plausible range" in detail
    await pilot.press("v")
    await pilot.pause(0.1)
    assert "raw replies" in text_of(screen.query_one("#detail", Static))

    # the page segmentation refused, with its reason
    for _ in range(3):
        await pilot.press("n")
        await pilot.pause(0.3)
    assert app.screen.page_id == demo_pages["rejected"]
    head = text_of(app.screen.query_one("#page-head", Static))
    assert f"frame REJECTED: {FRAMES['rejected']['reason']}" in head
    assert "ground truth no fixture" in head

    # run screen: 2 and X explain themselves; 3 replays the cache
    await pilot.press("p", "p", "p")
    await pilot.pause(0.3)
    await pilot.press("r")
    await pilot.pause(0.2)
    assert isinstance(app.screen, RunScreen)
    await pilot.press("X")
    await pilot.pause(0.2)
    assert not isinstance(app.screen, ConfirmScreen)
    assert "not available in demo mode" in log_text(app) and "Nothing was sent" in log_text(app)
    await pilot.press("2")
    await pilot.pause(0.2)
    assert not isinstance(app.screen, ConfirmScreen)
    assert "segment: not available in demo mode" in log_text(app)
    await pilot.press("3")
    await settle(app, pilot)
    stages = app.screen.query_one("#stages", DataTable)
    assert row_text(stages, 2)[:2] == ["extract", "done"]
    assert "16/16 passes from cache" in log_text(app)
    await pilot.press("a")  # all stages: preprocess and extract run, segment is skipped
    await settle(app, pilot)
    assert "running the rest: preprocess, extract" in log_text(app)
    assert row_text(stages, 0)[:2] == ["preprocess", "done"]
    await pilot.press("escape", "escape")
    await pilot.pause(0.2)

    # eval, from the cache only
    await pilot.press("e")
    await pilot.pause(0.2)
    assert isinstance(app.screen, EvalScreen)
    await settle(app, pilot, until=lambda: len(app.eval_runs) == 2)
    assert all(r.ok for r in app.eval_runs.values()), [r.error for r in app.eval_runs.values()]
    for r in app.eval_runs.values():  # the CLI's real-patient-data note is replaced
        assert "NOTE: the tables below contain" not in r.output
        assert "NOTE (demo)" in r.output
    overall = app.screen.query_one("#v-overall", DataTable)
    assert overall.row_count >= 1
    assert app.screen.query_one("#r-ab", DataTable).row_count >= 1
    assert "ollama: not contacted" in text_of(app.screen.query_one(A.TopBar))


def test_demo_tour_of_every_screen(tmp_path, network):
    demo = build_demo(tmp_path / "demo")

    async def go():
        app = MedScribeTUI(demo.ws, demo=True)
        async with app.run_test(size=SIZE) as pilot:
            await tour(app, pilot, demo.pages)
            assert app.requests_sent == 0
    asyncio.run(go())
    assert outbound(network) == []


def _repo_snapshot() -> dict[str, tuple[int, int]]:
    """Every file in the repo with (size, mtime), skipping caches and the
    real-data folders (which the guard forbids listing)."""
    skip = {".git", "__pycache__", ".pytest_cache", "samples", "data", ".venv"}
    out: dict[str, tuple[int, int]] = {}
    for top, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            p = os.path.join(top, f)
            st = os.stat(p)
            out[os.path.relpath(p, PROJECT_ROOT)] = (st.st_size, st.st_mtime_ns)
    return out


def test_demo_entry_point_uses_a_fresh_temp_dir_and_leaves_the_repo_alone(
        monkeypatch, network):
    """``main(["--demo"])`` end to end, twice: each run gets a new temp dir
    outside the repo, removed afterwards, and the repo is unchanged."""
    from src.tui.__main__ import main

    roots: list[Path] = []

    def fake_run(self: MedScribeTUI) -> None:
        assert self.demo
        root = Path(self.ws.inputs[0]).parent
        roots.append(root)
        assert root.is_dir() and not root.resolve().is_relative_to(PROJECT_ROOT.resolve())
        pages = {p.stem: p for p in sorted(self.ws.inputs[0].iterdir())}
        assert len(pages) == 6

        async def go():
            async with self.run_test(size=SIZE) as pilot:
                await settle(self, pilot)
                await pilot.press("e")
                await settle(self, pilot, until=lambda: len(self.eval_runs) == 2)
                assert all(r.ok for r in self.eval_runs.values())
        asyncio.run(go())

    monkeypatch.setattr(MedScribeTUI, "run", fake_run)
    before = _repo_snapshot()
    assert main(["--demo"]) == 0
    assert main(["--demo", "--theme", "dark"]) == 0
    assert _repo_snapshot() == before
    assert len(roots) == 2 and roots[0] != roots[1]
    assert not any(r.exists() for r in roots)
    assert outbound(network) == []


def test_demo_takes_no_inputs(capsys):
    from src.tui.__main__ import main

    with pytest.raises(SystemExit) as exc:
        main(["--demo", "somewhere"])
    assert exc.value.code == 2
    assert "--demo builds its own synthetic workspace" in capsys.readouterr().err


def test_demo_values_are_marked_synthetic(tmp_path):
    """Every patient name/ID in the demo is an obvious placeholder."""
    demo = build_demo(tmp_path / "demo", preprocess=False)
    for fx in demo.ws.fixtures_root.glob("*.json"):
        fields = json.loads(fx.read_text(encoding="utf-8"))["fields"]
        assert fields["patient_name"].startswith("Synthetic Patient")
        assert fields["patient_id"].startswith("SYN-")
        assert all(p["product"].startswith("SYNTH-") for p in fields["prescriptions"])
