"""The demo workspace for ``python -m src.tui --demo``.

The real scans, ground-truth fixtures, extraction cache and letterhead
templates hold patient data, so none of them ship with the public copy of this
repo. This module builds a demo workspace in a directory you give it, so the
terminal UI has something to show. It holds two kinds of page:

* TWO REAL SLIPS, DE-IDENTIFIED (listed first, ``redacted_slip_A.png`` and
  ``redacted_slip_B.png``). They ship as package data under
  ``demo_data/redacted/``: the redacted page, its Phase 2 manifest and crops
  (cut from the redacted page), the real cached replies of both passes for the
  clinical regions, and the doctor's ground truth. The patient's name and ID,
  the visit date, and the clinic's and doctor's letterhead are blacked out with
  solid boxes; the slips are shared with the doctor's consent. The header and
  date are WITHHELD, not invented: their cached replies read null in both
  passes (marked ``withheld_placeholder``), and their fixture values are
  placeholders ("Redacted Patient A", "RED-0001", 2000-01-01), so the demo
  never shows the model "reading" a redacted field.
* SIX SYNTHETIC PAGES: synthetic "scans" (light paper with dark bars, no
  text), Phase 2 manifests and crops, extraction cache entries keyed with the
  real :mod:`src.extract.cache` key function, and ground-truth fixtures. The
  tests in ``tests/conftest.py`` build their workspaces from the same pieces.

Every synthetic value is an invented placeholder: patients are "Synthetic
Patient One/Two/...", IDs are "SYN-0001", products are "SYNTH-A", tests are
"TEST-1", reasons start with "SYNTHETIC". None of it is a real reading, drug,
dose, person or place, and the products and doses are not a formulary.

Nothing here opens a socket: the workspace's client factory is
:class:`~src.tui.workspace.ReplayOnlyClient`, which has no transport, and the
TUI's inference action is switched off in demo mode on top of that.
"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..extract import cache as cache_mod
from ..extract.agreement import agreement_dir
from ..extract.config import (
    EXTRACT_REGIONS,
    output_dir,
    prompt_spec,
    region_prompt_names,
    region_spec,
)
from ..preprocess.ingest import page_id_for
from ..segment.config import REGION_NAMES
from .workspace import ReplayOnlyClient, Workspace, discover_pages, run_preprocess_stage

# ---------------------------------------------------------------------------
# synthetic replies and ground truth
# ---------------------------------------------------------------------------

#: Synthetic model replies, per (region, pass) or (region, pass, line). Each is
#: chosen to exercise one parser outcome (the tests check the expected values).
REPLIES: dict[tuple, Any] = {
    ("header", "A"): {"patient_id": "SYN-0001", "patient_name": "Synthetic Patient One"},
    ("header", "B"): {"patient_id": "SYN-0001", "patient_name": "Synthetic Patient 0ne"},
    ("date", "A"): {"date": "03/02/2001"},
    ("date", "B"): {"date": "03/02/01"},  # two-digit year: UNPARSEABLE, never expanded
    ("vitals", "A"): {"wt_kg": 10.25, "temp_f": "99.1", "spo2_pct": 97, "hr": 110,
                      "mac_cm": None, "abd_cm": None},
    # wt with a unit (stripped), temp out of range, spo2 with %, hr not one
    # number, mac absent, abd omitted (MISSING_KEY).
    ("vitals", "B"): {"wt_kg": "10.25 kg", "temp_f": 991, "spo2_pct": "97 %",
                      "hr": "1 1 0", "mac_cm": None},
    ("complaints", "A"): {"complaints": [{"text": "symptom alpha", "duration": 2,
                                          "duration_unit": "days"}]},
    ("complaints", "B"): {"complaints": [{"text": "symptom alpha", "duration": 2,
                                          "duration_unit": "d"}]},
    ("diagnosis", "A"): {"diagnosis": "synthetic diagnosis", "clinical_notes": None},
    ("diagnosis", "B"): "the slip is not legible",  # not JSON at all: NO_JSON
    ("investigations", "A"): {"investigations": ["TEST-1", "TEST-2"]},
    ("investigations", "B"): {"investigations": ["TEST-1"]},
    ("prescription_line", "A", 0): {"form": "Sy", "product": "SYNTH-A", "dose": "5 ml",
                                    "frequency": "BD"},
    ("prescription_line", "B", 0): {"form": "Sy", "product": "SYNTH-A", "dose": "5 ml",
                                    "frequency": "BD"},
    ("prescription_line", "A", 1): {"form": "Tab", "product": "SYNTH-B", "dose": "1",
                                    "frequency": "OD"},
    ("prescription_line", "B", 1): {"form": "Tab", "product": "SYNTH-8", "dose": "1",
                                    "frequency": "OD"},
}

#: Synthetic ground truth for the page read with :data:`REPLIES`. hr differs
#: from pass A's 110 on purpose, so the vitals eval has exactly one WRONG
#: field: 5/6.
GROUND_TRUTH: dict[str, Any] = {
    "patient_id": "SYN-0001",
    "patient_name": "Synthetic Patient One",
    "date": "2001-02-03",
    "vitals": {"wt_kg": 10.25, "temp_f": 99.1, "spo2_pct": 97, "hr": 112,
               "mac_cm": None, "abd_cm": None},
    "complaints": [{"text": "symptom alpha", "duration": 2, "duration_unit": "days"}],
    "diagnosis": "synthetic diagnosis",
    "clinical_notes": None,
    "investigations": ["TEST-1", "TEST-2"],
    "prescriptions": [
        {"form": "Sy", "product": "SYNTH-A", "dose": "5 ml", "frequency": "BD",
         "gujarati_marginalia_crop": None},
        {"form": "Tab", "product": "SYNTH-B", "dose": "1", "frequency": "OD",
         "gujarati_marginalia_crop": None},
    ],
}

#: A second, cleaner synthetic page: the passes agree almost everywhere. Pass B
#: misreads the weight (a DIFF the ground truth settles for pass A), and line 1
#: is read as "not a medicine line" by both passes (all four fields null).
REPLIES_CLEAN: dict[tuple, Any] = {
    ("header", "A"): {"patient_id": "SYN-0002", "patient_name": "Synthetic Patient Two"},
    ("header", "B"): {"patient_id": "SYN-0002", "patient_name": "Synthetic Patient Two"},
    ("date", "A"): {"date": "14/05/2002"},
    ("date", "B"): {"date": "14/05/2002"},
    ("vitals", "A"): {"wt_kg": 12.4, "temp_f": 98.6, "spo2_pct": 98, "hr": 104,
                      "mac_cm": 14.5, "abd_cm": None},
    ("vitals", "B"): {"wt_kg": 12.9, "temp_f": 98.6, "spo2_pct": 98, "hr": 104,
                      "mac_cm": 14.5, "abd_cm": None},
    ("complaints", "A"): {"complaints": [
        {"text": "symptom beta", "duration": 3, "duration_unit": "days"},
        {"text": "symptom gamma", "duration": None, "duration_unit": None}]},
    ("complaints", "B"): {"complaints": [
        {"text": "symptom beta", "duration": 3, "duration_unit": "days"},
        {"text": "symptom gamma", "duration": None, "duration_unit": None}]},
    ("diagnosis", "A"): {"diagnosis": "synthetic diagnosis beta",
                         "clinical_notes": "synthetic note"},
    ("diagnosis", "B"): {"diagnosis": "synthetic diagnosis beta",
                         "clinical_notes": "synthetic note"},
    ("investigations", "A"): {"investigations": ["TEST-3"]},
    ("investigations", "B"): {"investigations": ["TEST-3"]},
    ("prescription_line", "A", 0): {"form": "Sy", "product": "SYNTH-C", "dose": "2.5 ml",
                                    "frequency": "TDS"},
    ("prescription_line", "B", 0): {"form": "Sy", "product": "SYNTH-C", "dose": "2.5 ml",
                                    "frequency": "TDS"},
    ("prescription_line", "A", 1): {"form": None, "product": None, "dose": None,
                                    "frequency": None},
    ("prescription_line", "B", 1): {"form": None, "product": None, "dose": None,
                                    "frequency": None},
}

GROUND_TRUTH_CLEAN: dict[str, Any] = {
    "patient_id": "SYN-0002",
    "patient_name": "Synthetic Patient Two",
    "date": "2002-05-14",
    "vitals": {"wt_kg": 12.4, "temp_f": 98.6, "spo2_pct": 98, "hr": 104,
               "mac_cm": 14.5, "abd_cm": None},
    "complaints": [{"text": "symptom beta", "duration": 3, "duration_unit": "days"},
                   {"text": "symptom gamma", "duration": None, "duration_unit": None}],
    "diagnosis": "synthetic diagnosis beta",
    "clinical_notes": "synthetic note",
    "investigations": ["TEST-3"],
    "prescriptions": [
        {"form": "Sy", "product": "SYNTH-C", "dose": "2.5 ml", "frequency": "TDS",
         "gujarati_marginalia_crop": None},
    ],
}

N_LINES = 2

#: Synthetic Phase 2 frames, shaped like src/segment/anchors.py's AnchorFrame.
#: Kinds are an open set: the last two are invented to stand for a kind added
#: to Phase 2 later, one usable and one not. The reasons are placeholders.
FRAMES: dict[str, dict[str, Any] | None] = {
    "rejected": {"ok": False, "source": "rejected", "scale": None,
                 "reason": "SYNTHETIC anchors disagree vertically by 81px"},
    "unanchored": {"ok": False, "source": "unanchored", "scale": None,
                   "reason": "SYNTHETIC no letterhead anchor cleared the floors"},
    "single": {"ok": True, "source": "single_anchor:logo", "scale": 0.95,
               "reason": "SYNTHETIC only the logo anchor cleared the floors"},
    "two": {"ok": True, "source": "two_anchor", "scale": 1.0, "reason": None},
    "new_ok": {"ok": True, "source": "four_point_homography", "scale": 1.02, "reason": None},
    "new_bad": {"ok": False, "source": "perspective_too_steep", "scale": None,
                "reason": "SYNTHETIC tilt beyond the configured limit"},
    "null": None,  # Phase 2 refused before building any frame
}


def with_header(replies: dict[tuple, Any], patient_id: str, name: str) -> dict[tuple, Any]:
    """``replies`` with both header passes reading another synthetic patient."""
    out = copy.deepcopy(replies)
    for tag in ("A", "B"):
        out[("header", tag)] = {"patient_id": patient_id, "patient_name": name}
    return out


# ---------------------------------------------------------------------------
# synthetic files
# ---------------------------------------------------------------------------


def toml_path(p: Path) -> str:
    """A path as a TOML string value, for ``SECTION.KEY=VALUE`` overrides."""
    return json.dumps(p.as_posix())


def random_png(rng: np.random.Generator, h: int, w: int, colour: bool = False) -> bytes:
    """A noise image standing in for a region crop."""
    shape = (h, w, 3) if colour else (h, w)
    ok, buf = cv2.imencode(".png", rng.integers(0, 255, shape, dtype=np.uint8))
    if not ok:  # pragma: no cover - cv2 always encodes a uint8 array
        raise RuntimeError("could not encode a synthetic PNG")
    return buf.tobytes()


def synthetic_scan(rng: np.random.Generator) -> bytes:
    """A synthetic page: light paper with dark bars. Not a real slip."""
    img = np.full((1100, 800, 3), 235, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, 700)), int(rng.integers(0, 1000))
        cv2.rectangle(img, (x, y), (x + 60, y + 8), (120, 60, 40), -1)
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise RuntimeError("could not encode a synthetic scan")
    return buf.tobytes()


def add_scan(scans_dir: Path, name: str, seed: int) -> tuple[Path, str]:
    """Write a synthetic single-page scan; returns ``(path, page_id)``."""
    scans_dir.mkdir(parents=True, exist_ok=True)
    path = scans_dir / f"{name}.png"
    path.write_bytes(synthetic_scan(np.random.default_rng(seed)))
    return path, page_id_for(path, 0)


def synthetic_workspace(root: Path, *, inputs: list[Path] | None = None,
                        client_factory: Callable[[Any], Any] = ReplayOnlyClient,
                        extra_overrides: tuple[str, ...] = ()) -> Workspace:
    """A :class:`Workspace` whose every read and write path is under ``root``.

    Uses the tracked config files as they are, with the extract config's
    segments/fixtures/cache/output directories and the eval config's fixtures
    directory pointed under ``root``. Raises if any path the app uses escapes.
    """
    ws = Workspace(
        inputs=inputs or [root / "scans"],
        extract_overrides=[
            f"inputs.segments_dir={toml_path(root / 'segments')}",
            f"inputs.fixtures_dir={toml_path(root / 'fixtures')}",
            f"cache.dir={toml_path(root / 'cache')}",
            f"output.dir={toml_path(root / 'out' / 'extract')}",
            f"output.agreement_dir={toml_path(root / 'out' / 'agreement')}",
            *extra_overrides,
        ],
        eval_overrides={"fixtures": {"dir": (root / "fixtures").as_posix()}},
        dumps_root=root / "dumps",
        out_dir=root / "out" / "tui",
        client_factory=client_factory,
    )
    check_inside(ws, root)
    return ws


def check_inside(ws: Workspace, root: Path) -> None:
    """Every path the app will read or write must be inside ``root``."""
    cfg = ws.extract_cfg
    used = [ws.segments_root, ws.fixtures_root, ws.eval_fixtures_root, ws.cache_root,
            ws.dumps_root, ws.out_dir, output_dir(cfg), agreement_dir(cfg), *ws.inputs]
    for p in used:
        if not Path(p).resolve().is_relative_to(Path(root).resolve()):
            raise RuntimeError(f"synthetic workspace path escapes {root}: {p}")


def store_both_passes(ws: Workspace, page_id: str, region: str, i: int | None,
                      data: bytes, replies: dict[tuple, Any] = REPLIES) -> None:
    """Cache entries for both passes over one crop, keyed exactly as
    ``extract_region`` keys them, holding the synthetic ``replies``."""
    cfg = ws.extract_cfg
    segment_region = str(region_spec(cfg, region)["segment_region"])
    for tag, prompt in zip(("A", "B"), region_prompt_names(cfg, region)):
        version = str(prompt_spec(cfg, prompt)["version"])
        reply = replies[(region, tag, i)] if i is not None else replies[(region, tag)]
        text = reply if isinstance(reply, str) else json.dumps(reply)
        key = cache_mod.make_key(data, segment_region, cfg, version)
        cache_mod.store(key, cfg, {
            "page_id": page_id, "region_key": region, "prompt_name": prompt,
            "line_index": i, "crop_path": f"synthetic/{region}", "crop_shape_hw": None,
            "raw_response": text, "raw_response_field": "response",
            "model_meta": {"model": ws.model, "done_reason": "stop",
                           "total_duration": 1_000_000_000, "load_duration": 0,
                           "prompt_eval_count": 300, "prompt_eval_duration": 200_000_000,
                           "eval_count": 20, "eval_duration": 500_000_000},
            "warnings": [],
        })


def write_reference_page(ws: Workspace, page_id: str, rng: np.random.Generator,
                         replies: dict[tuple, Any] = REPLIES
                         ) -> dict[tuple[str, int | None], bytes]:
    """Phase 2 output for a cleanly anchored page (every region, the
    prescription block and :data:`N_LINES` line crops) plus cache entries for
    both passes over every crop. Returns ``{(region, line): crop bytes}``."""
    cfg = ws.extract_cfg
    crops: dict[tuple[str, int | None], bytes] = {}
    seg_dir = ws.segments_root / page_id
    seg_dir.mkdir(parents=True)
    for region in EXTRACT_REGIONS:
        spec = region_spec(cfg, region)
        indices = list(range(N_LINES)) if spec.get("per_line") else [None]
        for i in indices:
            name = str(spec["crop_file"]).format(index=i) if i is not None else str(spec["crop_file"])
            data = random_png(rng, 40 + 3 * len(crops), 120)
            (seg_dir / name).write_bytes(data)
            crops[(region, i)] = data
    manifest = {
        "schema_version": 1, "phase": 2, "stage": "region_segmentation", "page_id": page_id,
        "frame": {"ok": True, "source": "two_anchor", "reason": None},
        "regions": [{"name": n, "enabled": True, "geometry_ok": True, "clamped": False,
                     "dump": f"{n}.png", "notes": []} for n in REGION_NAMES],
        "prescription_lines": {
            "info": {"split_ok": True, "lines": N_LINES},
            "bands": [],
            "dumps": [f"prescription_block_line_{i}.png" for i in range(N_LINES)],
        },
        "warnings": [],
    }
    (seg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (seg_dir / "prescription_block.png").write_bytes(random_png(rng, 60, 120))
    for (region, i), data in crops.items():
        store_both_passes(ws, page_id, region, i, data, replies)
    return crops


def write_phase2(ws: Workspace, page_id: str, frame: dict[str, Any] | None, *,
                 crops: bool, cache: bool, bad_regions: tuple[str, ...] = (),
                 seed: int = 7, replies: dict[tuple, Any] = REPLIES) -> None:
    """Write what Phase 2 would leave for ``page_id`` with this ``frame``.

    An anchored frame gets the full region list (``bad_regions`` marked
    ``geometry_ok: false``, with no crop, as src/segment/regions.py does). A
    frame that is not ok gets no regions and no line split, as
    src/segment/pipeline.py writes it. ``crops``/``cache`` add crop files and
    cache entries for every region not in ``bad_regions`` -- for a not-ok
    frame, that is the debris of an earlier segmentation that did anchor.
    """
    cfg = ws.extract_cfg
    rng = np.random.default_rng(seed)
    seg_dir = ws.segments_root / page_id
    seg_dir.mkdir(parents=True, exist_ok=True)
    anchored = bool(frame and frame.get("ok"))
    if crops:
        for region in EXTRACT_REGIONS:
            spec = region_spec(cfg, region)
            if spec["segment_region"] in bad_regions:
                continue
            for i in (list(range(N_LINES)) if spec.get("per_line") else [None]):
                name = str(spec["crop_file"])
                name = name.format(index=i) if i is not None else name
                data = random_png(rng, 30 + int(rng.integers(0, 40)), 100)
                (seg_dir / name).write_bytes(data)
                if cache:
                    store_both_passes(ws, page_id, region, i, data, replies)
    warnings: list[str] = []
    if frame is not None and not anchored:
        warnings.append(f"page not anchored: {frame['reason']}")
    if anchored and frame.get("reason"):
        warnings.append(f"degraded frame: {frame['reason']}")
        warnings.append("frame-check landmark 'synthetic_mark' sits 50px from where the "
                        "frame predicts it (SYNTHETIC)")
    manifest = {
        "schema_version": 1, "phase": 2, "stage": "region_segmentation", "page_id": page_id,
        "frame": frame,
        "regions": [
            {"name": n, "enabled": True, "geometry_ok": n not in bad_regions,
             "clamped": False, "dump": None if n in bad_regions else f"{n}.png",
             "notes": ["SYNTHETIC box outside the page"] if n in bad_regions else []}
            for n in REGION_NAMES
        ] if anchored else [],
        "prescription_lines": {
            "info": {"split_ok": True, "lines": N_LINES}, "bands": [],
            "dumps": [f"prescription_block_line_{i}.png" for i in range(N_LINES)],
        } if anchored else {"info": {}, "bands": [], "dumps": []},
        "warnings": warnings,
    }
    (seg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def write_fixture(ws: Workspace, page_id: str, source: Path, fields: dict[str, Any],
                  status: str = "complete", notes: str = "synthetic test fixture") -> None:
    """A ground-truth fixture for ``page_id`` in the workspace's fixtures dir."""
    fx_dir = ws.fixtures_root
    fx_dir.mkdir(parents=True, exist_ok=True)
    (fx_dir / f"{page_id}.json").write_text(json.dumps({
        "schema_version": 1, "page_id": page_id, "source_path": source.as_posix(),
        "page_index": 0, "ground_truth_status": status, "fields": fields,
        "notes": notes,
    }), encoding="utf-8")


# ---------------------------------------------------------------------------
# the demo workspace
# ---------------------------------------------------------------------------

#: Why the segment stage cannot run in demo mode, shown on the run screen.
SEGMENT_UNAVAILABLE = (
    "segment: not available in demo mode. Segmentation anchors on letterhead "
    "templates cropped from real clinic slips, which are not shipped; the crops "
    "and manifests on this page were shipped with the demo (the two redacted "
    "slips) or generated synthetically (src/tui/demo.py). Nothing was run or "
    "written."
)

#: Why the inference action is refused in demo mode.
INFER_UNAVAILABLE = (
    "infer: not available in demo mode. The demo has every readable pass "
    "already in its cache, and it never contacts Ollama. Nothing was sent."
)


#: Replaces the eval CLI's "real patient data" note in demo mode.
EVAL_NOTE = (
    "NOTE (demo): the first two pages are real slips, DE-IDENTIFIED: the patient's\n"
    "      name, ID and visit date and the clinic's letterhead are blacked out,\n"
    "      shared with the doctor's consent. Their clinical readings and ground\n"
    "      truth are real; their header and date are withheld (placeholder ground\n"
    "      truth, null replies), so those fields score as missed, not read. The\n"
    "      other pages are SYNTHETIC fixtures and cached replies generated by\n"
    "      src/tui/demo.py. Outside demo mode this report is real patient data.")


def relabel_eval_output(text: str) -> str:
    """Swap the eval CLI's patient-data NOTE block for the demo note.

    The block starts at a line beginning ``NOTE: the tables below contain`` and
    runs to the next blank line. Everything else is left exactly as printed.
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("NOTE: the tables below contain"):
            while i < len(lines) and lines[i].strip():
                i += 1
            out.extend(EVAL_NOTE.splitlines())
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


#: The shipped, de-identified real slips: package data, read-only.
REDACTED_DIR = Path(__file__).resolve().parent / "demo_data" / "redacted"

#: (label, content hash) of each redacted slip, in listing order. The page_id
#: is ``<hash>_p0``: the hash is the first 12 hex digits of the SHA-256 of the
#: redacted page PNG, so renaming the file keeps the page_id.
REDACTED_PAGES: tuple[tuple[str, str], ...] = (("A", "cdb8496ddcdb"), ("B", "1e25430735aa"))

#: Regions whose cached replies on the redacted slips are withheld placeholders.
WITHHELD_REGIONS = ("header", "date")


def add_redacted_page(ws: Workspace, scans_dir: Path, label: str, hash12: str) -> str:
    """Copy one shipped redacted slip into the workspace; returns its page_id.

    The scan goes in as ``redacted_slip_<label>.png``. Its Phase 2 output
    (manifest and every crop) is copied as is, so no segmentation runs; its
    cache entries are placed where :func:`src.extract.cache.path_for` puts
    their stored key; the fixture's ``source_path`` is pointed at the copied
    scan. Nothing under :data:`REDACTED_DIR` is modified.
    """
    cfg = ws.extract_cfg
    scans_dir.mkdir(parents=True, exist_ok=True)
    scan = scans_dir / f"redacted_slip_{label}.png"
    shutil.copyfile(REDACTED_DIR / "scans" / f"{hash12}.png", scan)
    page_id = page_id_for(scan, 0)
    if page_id != f"{hash12}_p0":
        raise RuntimeError(f"redacted slip {label}: page_id {page_id} != {hash12}_p0")
    shutil.copytree(REDACTED_DIR / "segments" / page_id, ws.segments_root / page_id)
    for src in sorted((REDACTED_DIR / "cache").rglob("*.json")):
        entry = json.loads(src.read_text(encoding="utf-8"))
        if entry.get("page_id") != page_id:
            continue
        key = cache_mod.CacheKey(**entry["key"])
        dst = cache_mod.path_for(key, cfg)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    fx = json.loads((REDACTED_DIR / "fixtures" / f"{page_id}.json").read_text(encoding="utf-8"))
    fx["source_path"] = scan.as_posix()
    ws.fixtures_root.mkdir(parents=True, exist_ok=True)
    (ws.fixtures_root / f"{page_id}.json").write_text(json.dumps(fx, indent=2),
                                                      encoding="utf-8")
    return page_id


@dataclass
class Demo:
    root: Path
    ws: Workspace
    #: label -> page_id, in the order the pages are listed
    pages: dict[str, str] = field(default_factory=dict)


def build_demo(root: Path, *, preprocess: bool = True) -> Demo:
    """Build the demo workspace under ``root`` (which should be empty or absent).

    First the two de-identified real slips (labels ``redacted_A`` and
    ``redacted_B``): fixture, cleanly anchored, real clinical readings, header
    and date withheld. Then six synthetic pages, each showing one state the UI
    distinguishes:

    01 fixture, cleanly anchored; the passes disagree, withhold and read null
       in many ways (the same page the tests use);
    02 fixture, cleanly anchored; the passes agree except one weight;
    03 no fixture, degraded single-anchor frame;
    04 no fixture, Phase 2 rejected the frame (stale crops and readings from an
       earlier run are on disk, and the pipeline refuses to read them);
    05 no fixture, unanchored: no crops at all;
    06 no fixture, anchored but the vitals box fell outside the page.

    With ``preprocess`` (the default), the real Phase 1 stage is then run on
    each synthetic scan, so the pages list shows real dumps; it needs no
    templates and takes well under a second per page.
    """
    root = Path(root)
    scans = root / "scans"
    ws = synthetic_workspace(root)
    demo = Demo(root=root, ws=ws)

    for label, hash12 in REDACTED_PAGES:
        demo.pages[f"redacted_{label}"] = add_redacted_page(ws, scans, label, hash12)

    path, pid = add_scan(scans, "synthetic_page_01", seed=101)
    write_reference_page(ws, pid, np.random.default_rng(201), REPLIES)
    write_fixture(ws, pid, path, GROUND_TRUTH, notes="SYNTHETIC demo fixture")
    demo.pages["mixed"] = pid

    path, pid = add_scan(scans, "synthetic_page_02", seed=102)
    write_phase2(ws, pid, FRAMES["two"], crops=True, cache=True, seed=202,
                 replies=REPLIES_CLEAN)
    write_fixture(ws, pid, path, GROUND_TRUTH_CLEAN, notes="SYNTHETIC demo fixture")
    demo.pages["clean"] = pid

    _, pid = add_scan(scans, "synthetic_page_03", seed=103)
    write_phase2(ws, pid, FRAMES["single"], crops=True, cache=True, seed=203,
                 replies=with_header(REPLIES_CLEAN, "SYN-0003", "Synthetic Patient Three"))
    demo.pages["single"] = pid

    _, pid = add_scan(scans, "synthetic_page_04", seed=104)
    write_phase2(ws, pid, FRAMES["rejected"], crops=True, cache=True, seed=204,
                 replies=with_header(REPLIES, "SYN-0004", "Synthetic Patient Four"))
    demo.pages["rejected"] = pid

    _, pid = add_scan(scans, "synthetic_page_05", seed=105)
    write_phase2(ws, pid, FRAMES["unanchored"], crops=False, cache=False, seed=205)
    demo.pages["unanchored"] = pid

    _, pid = add_scan(scans, "synthetic_page_06", seed=106)
    write_phase2(ws, pid, FRAMES["two"], crops=True, cache=True, seed=206,
                 bad_regions=("vitals_column",),
                 replies=with_header(REPLIES, "SYN-0006", "Synthetic Patient Six"))
    demo.pages["bad_region"] = pid

    if preprocess:
        pages, problems = discover_pages(ws.inputs)
        if problems:
            raise RuntimeError(f"demo scans: {problems}")
        for page in pages:
            rep = run_preprocess_stage(ws, page)
            if rep.status != "ok":
                raise RuntimeError(f"demo preprocess failed on {page.page_id}: {rep.error}")

    check_inside(ws, root)
    return demo


__all__ = [
    "Demo", "FRAMES", "GROUND_TRUTH", "GROUND_TRUTH_CLEAN", "INFER_UNAVAILABLE",
    "N_LINES", "REDACTED_DIR", "REDACTED_PAGES", "REPLIES", "REPLIES_CLEAN",
    "SEGMENT_UNAVAILABLE", "WITHHELD_REGIONS", "add_redacted_page", "add_scan",
    "build_demo", "check_inside", "random_png", "store_both_passes", "synthetic_scan",
    "synthetic_workspace", "toml_path", "with_header", "write_fixture", "write_phase2",
    "write_reference_page",
]
