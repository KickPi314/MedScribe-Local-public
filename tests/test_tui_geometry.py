"""Pages with bad or unusual geometry, pages with no ground truth, multi-page
PDFs -- on synthetic data only (see conftest.build_geo).

The rules under test:

* a page Phase 2 could not anchor is shown as refused, with the frame kind and
  the reason, and the pipeline's own refusal text -- never as "no crop", an
  "untrusted split", or an empty table;
* nothing is read or sent for refused geometry, even when an earlier
  segmentation left crops and cached readings behind;
* frame kinds are an open set: an unknown kind is shown as itself, and
  whether it is usable is decided by ``frame.ok`` and the pipeline's gate;
* a page without a fixture is listed, reachable and marked, and the eval
  (which scores fixture pages only) is unaffected by it.
"""

from __future__ import annotations

import asyncio
import types

from conftest import FRAMES, N_LINES, build_geo, outbound
from src.segment.pipeline import SegmentResult
from src.tui import views as V
from src.tui import workspace as W
from src.tui.app import ConfirmScreen, EvalScreen, MedScribeTUI, PageScreen, RunScreen
from textual.widgets import DataTable, Log, Static

SIZE = (180, 50)
N_REGIONS = 7


def flat(lines) -> str:
    return "\n".join("".join(s for s, _ in line) for line in lines)


# ---------------------------------------------------------------------------
# workspace + views
# ---------------------------------------------------------------------------


def test_frame_kinds_are_shown_verbatim_and_judged_by_ok(geo):
    ws = geo.synth.ws
    cells = {k: V.segment_cell(W.read_segment_status(ws, pid)).text
             for k, pid in geo.ids.items()}
    assert cells == {
        "rejected": "REJECTED",
        "unanchored": "UNANCHORED",
        "single": "1-anchor logo 7/7",
        "new_ok": "four_point_homography 7/7",  # unknown kind: itself, not "2-anchor"
        "new_bad": "PERSPECTIVE_TOO_STEEP",
        "null": "NO FRAME",
        "bad_region": "2-anchor 6/7",
    }
    s = W.read_segment_status(ws, geo.ids["new_bad"])
    assert (s.present, s.anchored, s.frame_source) == (True, False, "perspective_too_steep")
    assert s.frame_reason == FRAMES["new_bad"]["reason"]
    assert W.read_segment_status(ws, geo.ids["single"]).degraded
    assert not W.read_segment_status(ws, geo.ids["new_ok"]).degraded
    null = W.read_segment_status(ws, geo.ids["null"])
    assert null.present and not null.frame_present and null.frame_kind == "no frame"


def test_a_page_phase2_could_not_anchor_is_refused_with_the_pipelines_reason(geo, network):
    ws = geo.synth.ws
    for pid in geo.refused:
        r = W.replay_page(ws, pid)
        assert r.fully_refused and r.crops == [], pid
        assert [rv.error_label for rv in r.regions] == ["not anchored"] * N_REGIONS
        # the pipeline's words, not the TUI's -- and never "no crop" or a
        # prescription "untrusted split", which is what a crop-first check reports
        for rv in r.regions:
            assert "was not anchored by Phase 2" in rv.error
            assert "Refusing to extract" in rv.error
            assert not rv.excluded
        plan = W.plan_inference(r)
        assert plan.missing == []
        assert {why for _, why in plan.blocked} == {"not anchored"}
        assert V.passes_cell(r) == V.Cell("refused", V.ROLE_WITHHELD, True)
    reason = FRAMES["rejected"]["reason"]
    r = W.replay_page(ws, geo.ids["rejected"])
    assert all(reason in rv.error for rv in r.regions)
    rep = W.summarise_replay(r)
    assert rep.status == "warn"
    assert rep.summary == "nothing extracted: the pipeline refused every region (not anchored)"
    assert sum(reason in line for line in rep.lines) == 1  # said once, not seven times
    assert any(line.startswith("! the same (not anchored) for: date") for line in rep.lines)
    assert outbound(network) == []


def test_stale_crops_and_readings_of_a_refused_page_are_never_read(geo, monkeypatch):
    # geo's "rejected" page still has crops AND cached readings on disk from an
    # earlier segmentation that anchored. The gate must stop them being shown.
    calls = []
    real = W.extract_region
    monkeypatch.setattr(W, "extract_region",
                        lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    monkeypatch.setattr(W, "run_two_pass",
                        lambda *a, **k: calls.append(a[0]) or None)
    seg_dir = geo.synth.ws.segments_root / geo.ids["rejected"]
    assert (seg_dir / "vitals_column.png").is_file()
    r = W.replay_page(geo.synth.ws, geo.ids["rejected"])
    assert r.n_passes == 0 and calls == []


def test_inference_is_never_attempted_on_bad_geometry(geo):
    s = geo.synth
    client = s.ws.client_factory(s.cfg)
    for pid in geo.refused:
        W.replay_page(s.ws, pid, infer=True, client=client, write_output=True)
    assert s.events == []
    # one region of an otherwise sound page is unsound: everything else is
    # sent (nothing is cached for this page), that region is not
    r = W.replay_page(s.ws, geo.ids["bad_region"], infer=True, client=client,
                      write_output=True)
    assert s.events == ["generate"] * 2 * (N_REGIONS - 2 + N_LINES)
    vitals = next(rv for rv in r.regions if rv.region == "vitals")
    assert vitals.error_label == "bad geometry" and vitals.refused and not vitals.crops
    assert "geometry as unsound" in vitals.error
    assert r.refused_regions == [vitals] and not r.fully_refused
    assert "refused: vitals" in W.summarise_replay(r).summary


def test_usable_frames_of_any_kind_extract_normally(geo):
    ws = geo.synth.ws
    for label in ("single", "new_ok"):
        r = W.replay_page(ws, geo.ids[label])
        assert r.n_passes == 2 * (N_REGIONS - 1 + N_LINES)
        assert r.n_passes_present == r.n_passes and not r.region_problems, label
    single = W.replay_page(ws, geo.ids["single"])
    notes = [w for c in single.crops for w in c.a.result.warnings]
    assert any("degraded single-anchor frame" in w for w in notes)  # the pipeline's note
    lines = flat(V.phase2_lines(single.segment, single, True))
    assert "frame single_anchor:logo" in lines
    assert "degraded: " + FRAMES["single"]["reason"] in lines
    assert "frame-check landmark 'synthetic_mark'" in lines
    assert lines.count(FRAMES["single"]["reason"]) == 1  # not repeated from warnings


def test_the_gate_follows_require_manifest_geometry_ok(tmp_path):
    # Switched off (only ever to test extraction on bad geometry), the
    # pipeline reads the stale crops and says so; the TUI follows it.
    g = build_geo(tmp_path / "ws",
                  extra_overrides=("inputs.require_manifest_geometry_ok=false",))
    assert not W.requires_sound_geometry(g.synth.cfg)
    r = W.replay_page(g.synth.ws, g.ids["rejected"])
    assert not r.refused_regions and r.n_passes_present == r.n_passes > 0
    footer = flat(V.crop_footer(r.crops[0]))
    assert "require_manifest_geometry_ok is false" in footer


def test_page_and_region_text_for_a_refused_page(geo):
    ws = geo.synth.ws
    r = W.replay_page(ws, geo.ids["rejected"])
    head = flat(V.page_head(r.page_id, "geo.png", None, r, True))
    assert "ground truth no fixture (this page is not scored by the eval)" in head
    assert "passes refused" in head
    assert f"frame REJECTED: {FRAMES['rejected']['reason']}" in head
    assert "extraction refused for every region by the pipeline's geometry gate" in head
    assert "require_manifest_geometry_ok = true" in head
    assert head.count(FRAMES["rejected"]["reason"]) == 1
    detail = flat(V.region_problem_detail(r.regions[0], r.segment, True))
    assert "refused (not anchored)" in detail and "was not anchored by Phase 2" in detail
    assert f"frame  REJECTED: {FRAMES['rejected']['reason']}" in detail
    rows = V.region_rows(r)
    assert [row[-1].text for _, row in rows] == ["not anchored"] * N_REGIONS
    assert rows[-1][1][0].text == "rx"


def test_a_page_with_no_fixture_is_marked(geo):
    s = geo.synth
    assert V.gt_cell(None) == V.Cell(V.NO_FIXTURE, V.ROLE_DIM)
    assert V.gt_cell("complete") == V.Cell("complete", V.PLAIN)
    assert V.gt_cell("empty").role == V.ROLE_DIM
    pages, _ = W.discover_pages(s.ws.inputs)
    gt, _ = W.read_fixture_statuses(s.ws)
    line = "".join(t for t, _ in V.eval_coverage(pages, gt, "fx"))
    assert line.endswith(f"1 of {len(pages)} listed page(s) have a fixture; "
                         f"{len(pages) - 1} have none and are not in these tables")


def test_multi_page_pdf_pages_are_listed_and_reachable(geo):
    s = geo.synth
    pages, problems = W.discover_pages(s.ws.inputs)
    assert problems == []
    pdf_pages = [p for p in pages if p.source.suffix == ".pdf"]
    assert [p.page_id for p in pdf_pages] == geo.pdf
    assert [p.page_index for p in pdf_pages] == [0, 1, 2]
    assert [p.source_label for p in pdf_pages] == [f"geo_batch.pdf [p{i}]" for i in range(3)]
    assert len({p.page_id for p in pages}) == len(pages) == 2 + 7 + 3
    # each one decodes as itself, and replays as "not segmented yet"
    assert W.load_page_image(s.ws, pdf_pages[2]).page_id == geo.pdf[2]
    r = W.replay_page(s.ws, geo.pdf[1])
    assert r.region_problems == ["not segmented"] and not r.fully_refused


def test_the_segment_stage_tolerates_a_new_frame_kind(geo, monkeypatch):
    s = geo.synth
    page = next(p for p in W.discover_pages(s.ws.inputs)[0] if p.page_id == geo.pdf[0])
    monkeypatch.setattr(W, "load_templates", lambda cfg: {})
    monkeypatch.setattr(W, "run_pipeline", lambda *a, **k: None)
    anchor = types.SimpleNamespace(score=0.5, peak_ratio=None, found=True)

    def fake_segment(frame):
        def seg(img, presult, cfg, dump_dir=None, templates=None):
            return SegmentResult(page_id=img.page_id, source_shape_hw=[10, 10],
                                 effective_dpi=None, crop_source_stage="clahe",
                                 anchors={"logo": anchor}, frame=frame)
        return seg

    # usable, but with no scale (a kind that does not measure one)
    ok = types.SimpleNamespace(ok=True, source="mesh_warp", scale=None, reason=None)
    monkeypatch.setattr(W, "segment_page", fake_segment(ok))
    rep = W.run_segment_stage(s.ws, page)
    assert rep.status == "ok", rep.error
    assert "frame=mesh_warp scale=n/a" in rep.summary and "logo=0.500/n/a" in rep.summary
    # not usable, with its own reason
    bad = types.SimpleNamespace(ok=False, source="mesh_failed", scale=None,
                                reason="SYNTHETIC mesh did not converge")
    monkeypatch.setattr(W, "segment_page", fake_segment(bad))
    rep = W.run_segment_stage(s.ws, page)
    assert rep.status == "warn" and "frame=mesh_failed: NOT ANCHORED" in rep.summary
    assert "frame mesh_failed: SYNTHETIC mesh did not converge" in rep.lines


def test_the_eval_is_unaffected_by_pages_without_fixtures_and_writes_only_metrics(geo, network):
    s = geo.synth
    for kind in W.EVAL_KINDS:
        run = W.run_eval(s.ws, kind)
        assert run.ok, run.error
        for o in W.EVAL_READ_ONLY_OVERRIDES:
            assert o in run.argv
    m = W.run_eval(s.ws, "vitals").metrics
    assert [p["page_id"] for p in m["pages"]] == [s.good]
    # scoring rewrote no per-page or agreement JSON
    assert not (s.root / "out" / "extract").exists()
    assert not (s.root / "out" / "agreement").exists()
    assert sorted(p.name for p in s.ws.out_dir.iterdir()) == [
        "eval_cache_only.toml", "eval_extract.json", "eval_vitals.json"]
    assert s.clients == [] and outbound(network) == []


# ---------------------------------------------------------------------------
# the app
# ---------------------------------------------------------------------------


def run(coro):
    return asyncio.run(coro)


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


async def wait_for(pilot, cond, timeout: float = 30.0) -> None:
    waited = 0.0
    while waited < timeout:
        await pilot.pause(0.05)
        waited += 0.05
        if cond():
            await pilot.pause(0.05)
            return
    raise AssertionError("condition not reached")


def rows_by_id(table: DataTable) -> dict[str, list[str]]:
    out = {}
    for i in range(table.row_count):
        cells = [getattr(c, "plain", str(c)) for c in table.get_row_at(i)]
        out[cells[1]] = cells
    return out


def text_of(widget) -> str:
    c = widget.content
    return getattr(c, "plain", str(c))


async def open_page(app, pilot, page_id: str, key: str) -> None:
    ids = [p.page_id for p in app.pages]
    app.screen.query_one("#pages", DataTable).move_cursor(row=ids.index(page_id))
    await pilot.pause(0.1)
    await pilot.press(key)
    await pilot.pause(0.3)


def test_pages_screen_marks_refused_and_fixture_less_pages(geo, network):
    async def go():
        app = MedScribeTUI(geo.synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            rows = rows_by_id(app.screen.query_one("#pages", DataTable))
            assert len(rows) == 12
            # gt, dumps, segment, lines, passes, agree, diff, null, withheld
            for pid in geo.refused:
                assert rows[pid][3] == "no fixture"
                assert rows[pid][6:] == ["-", "refused", "-", "-", "-", "-"]
            assert rows[geo.ids["rejected"]][5] == "REJECTED"
            assert rows[geo.ids["new_bad"]][5] == "PERSPECTIVE_TOO_STEEP"
            assert rows[geo.ids["single"]][5:8] == ["1-anchor logo 7/7", "2", "16/16"]
            assert rows[geo.ids["new_ok"]][5] == "four_point_homography 7/7"
            assert rows[geo.ids["bad_region"]][5:8] == ["2-anchor 6/7", "2", "0/14"]
            for pid in geo.pdf:
                assert rows[pid][2].startswith("geo_batch.pdf [p")
                assert rows[pid][3:8] == ["no fixture", "-", "-", "-", "-"]
            status = text_of(app.screen.query_one("#pages-status", Static))
            assert "1 with a ground-truth fixture, 11 with none" in status
            assert "4 refused: Phase 2 could not anchor them" in status
    run(go())
    assert geo.synth.clients == [] and outbound(network) == []


def test_every_page_is_reachable_and_a_refused_one_says_why(geo, network):
    async def go():
        app = MedScribeTUI(geo.synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await open_page(app, pilot, geo.ids["rejected"], "enter")
            screen = app.screen
            assert isinstance(screen, PageScreen)
            head = text_of(screen.query_one("#page-head", Static))
            assert f"frame REJECTED: {FRAMES['rejected']['reason']}" in head
            assert "extraction refused for every region" in head
            assert "ground truth no fixture" in head
            regions = screen.query_one("#regions", DataTable)
            states = [getattr(regions.get_row_at(i)[-1], "plain", "")
                      for i in range(regions.row_count)]
            assert states == ["not anchored"] * N_REGIONS
            detail = text_of(screen.query_one("#detail", Static))
            assert "refused (not anchored)" in detail
            assert "was not anchored by Phase 2" in detail
            assert screen.query_one("#fields", DataTable).row_count == 0
            # n walks every page, PDF pages included, and wraps round
            seen = [screen.page_id]
            for _ in range(len(app.pages)):
                await pilot.press("n")
                await wait_for(pilot, lambda: isinstance(app.screen, PageScreen)
                               and app.screen.page_id != seen[-1]
                               and app.screen.replay is not None)
                seen.append(app.screen.page_id)
            assert sorted(set(seen)) == sorted(p.page_id for p in app.pages)
            assert seen[-1] == seen[0]
    run(go())
    assert outbound(network) == []


def test_run_screen_on_a_refused_page_sends_nothing_and_says_why(geo, network):
    async def go():
        app = MedScribeTUI(geo.synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await open_page(app, pilot, geo.ids["rejected"], "r")
            assert isinstance(app.screen, RunScreen)
            stages = app.screen.query_one("#stages", DataTable)
            seg = [getattr(c, "plain", "") for c in stages.get_row_at(1)]
            ext = [getattr(c, "plain", "") for c in stages.get_row_at(2)]
            assert seg[3] == f"REJECTED: {FRAMES['rejected']['reason']}"
            assert ext[1] == "refused" and "pipeline refused every region" in ext[3]
            await pilot.press("X")
            await settle(app, pilot)
            assert not isinstance(app.screen, ConfirmScreen)
            log = "\n".join(app.screen.query_one(Log).lines)
            assert f"Phase 2 frame rejected: {FRAMES['rejected']['reason']}" in log
            assert "cannot be extracted (not anchored): header, date, vitals" in log
            assert "nothing to send -- the pipeline refuses to extract any region" in log
            assert "Ollama was not contacted" in log
    run(go())
    assert geo.synth.clients == [] and outbound(network) == []


def test_the_inference_dialog_names_the_frame_and_what_cannot_be_sent(geo):
    s = geo.synth
    cache_files = sorted(s.ws.cache_root.rglob("*.json"))
    assert cache_files

    async def go():
        app = MedScribeTUI(s.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await open_page(app, pilot, geo.ids["bad_region"], "r")
            await pilot.press("X")
            await wait_for(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            body = text_of(app.screen.query_one("#dialog-body", Static))
            assert "Phase 2 frame  two_anchor" in body
            assert "not sendable   bad geometry: vitals" in body
            assert f"{2 * (N_REGIONS - 2 + N_LINES)} pass(es) have no cache entry" in body
            await pilot.press("n")
            await settle(app, pilot)
            await pilot.press("escape")
            await pilot.pause(0.3)
            await open_page(app, pilot, geo.ids["single"], "r")
            # make one pass of the single-anchor page missing, then ask
            for f in cache_files:
                if geo.ids["single"] in f.read_text(encoding="utf-8"):
                    f.unlink()
                    break
            await pilot.press("X")
            await wait_for(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            body = text_of(app.screen.query_one("#dialog-body", Static))
            assert "Phase 2 frame  single_anchor:logo" in body
            assert f"degraded: {FRAMES['single']['reason']}" in body
            await pilot.press("n")
            await settle(app, pilot)
    run(go())
    assert "generate" not in s.events and s.events == ["version", "version"]


def test_eval_screen_says_which_pages_it_covers(geo, network):
    async def go():
        app = MedScribeTUI(geo.synth.ws)
        async with app.run_test(size=SIZE) as pilot:
            await settle(app, pilot)
            await pilot.press("e")
            await pilot.pause(0.2)
            assert isinstance(app.screen, EvalScreen)
            await settle(app, pilot, until=lambda: len(app.eval_runs) == 2)
            assert all(r.ok for r in app.eval_runs.values())
            head = text_of(app.screen.query_one("#eval-head", Static))
            assert ("1 of 12 listed page(s) have a fixture; 11 have none and are not "
                    "in these tables") in head
            assert "exact-match 5/6" in head
    run(go())
    assert geo.synth.clients == [] and outbound(network) == []
