"""What goes in each cell: text, a meaning, and an alignment. No Textual here.

Every screen's table is built from :class:`Cell` rows by these functions, and
``app.py`` only turns a cell's ``role`` into a colour. Keeping the two apart
means the content of every table is testable without a terminal, and the
colour rule is enforced in one place: a cell gets a colour only through a
role, and there are exactly three roles that carry one --

    OK        agreed (both passes read the same value) / scored correct
    DIFF      the passes disagree / a value was emitted that is wrong
    WITHHELD  extraction withheld the value (spec section 1.3) / the truth
              was lost without a false value being asserted

plus DIM for "nothing here" (absent, zero, not applicable), which is a
lightness, not a hue, and STRONG (bold, no colour) for the one value an
operator must read before confirming something. Numbers are right-aligned;
text is left-aligned.

Values are shown exactly as the parser stored them: no rounding, no padding
zeros, no unit added. An empty value always says why it is empty.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..eval.vitals_metrics import (
    _OUTCOME_MARK,
    CORRECT_OUTCOMES,
    EMITTED_WRONG_OUTCOMES,
    WITHHELD_OUTCOMES,
)
from ..extract.agreement import TwoPassField
from ..extract.config import TYPE_COMPLAINT_LIST, TYPE_NUMBER, field_spec, field_type
from ..extract.parse import ABSENT, OK, FieldRead
from ..preprocess.config import Config
from .workspace import (
    REFUSAL_LABELS,
    CropView,
    DumpStatus,
    PageRef,
    PageReplay,
    PassView,
    RegionView,
    SegmentStatus,
    classify_error,
    crop_label,
    rel,
)

# The roles. See the module docstring; app.py maps these and nothing else.
PLAIN = ""
ROLE_OK = "ok"
ROLE_DIFF = "diff"
ROLE_WITHHELD = "withheld"
ROLE_DIM = "dim"
ROLE_STRONG = "strong"

ELLIPSIS = "…"


@dataclass(frozen=True)
class Cell:
    text: str
    role: str = PLAIN
    right: bool = False


Row = list[Cell]
#: One line of a detail panel: a list of (text, role) spans.
Line = list[tuple[str, str]]


def text(s: Any, role: str = PLAIN) -> Cell:
    return Cell("" if s is None else str(s), role)


def num(value: Any, spec: str = "", role: str = PLAIN, dash: str = "-") -> Cell:
    """A right-aligned number; ``None`` is a dim dash, never a blank."""
    if value is None:
        return Cell(dash, ROLE_DIM, True)
    if isinstance(value, bool):
        return Cell("yes" if value else "no", role, True)
    s = format(value, spec) if spec else str(value)
    return Cell(s, role, True)


def count(n: int | None, role_if_nonzero: str = PLAIN) -> Cell:
    """A count: zero is dim, a non-zero count takes the role it signals."""
    if n is None:
        return Cell("-", ROLE_DIM, True)
    return Cell(str(n), role_if_nonzero if n else ROLE_DIM, True)


def frac(a: int | None, b: int | None, role: str = PLAIN) -> Cell:
    if a is None or b is None:
        return Cell("-", ROLE_DIM, True)
    return Cell(f"{a}/{b}", role, True)


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[: max(width - 1, 0)] + ELLIPSIS


# ---------------------------------------------------------------------------
# field values
# ---------------------------------------------------------------------------


def format_items(value: list[Any], ftype: str) -> list[str]:
    """Each item of a list value as text, unaltered."""
    if ftype != TYPE_COMPLAINT_LIST:
        return [str(v) for v in value]
    parts = []
    for item in value:
        if not isinstance(item, dict):
            parts.append(str(item))
            continue
        t = str(item.get("text", "?"))
        d, u = item.get("duration"), item.get("duration_unit")
        if d is None:
            parts.append(t)
        else:
            # "no unit" spelled out, as src/eval/region_metrics.py does: a
            # number without a unit is a different reading from days.
            parts.append(f"{t} [{d} {u}]" if u else f"{t} [{d}, no unit]")
    return parts


def format_value(value: Any, ftype: str) -> str:
    """A parsed value as text, unaltered. Lists are joined with `` | ``."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(format_items(value, ftype))
    return str(value)


def status_label(status: str) -> str:
    """The CLIs' spelling: failures upper-case (``OUT-OF-RANGE``)."""
    if status in (OK, ABSENT):
        return status
    return status.upper().replace("_", "-")


#: How a demo slip's blacked-out field is marked: its cached replies (null in
#: both passes, see src/tui/demo.py) carry a note starting with this.
DEMO_WITHHELD_PREFIX = "withheld for the demo:"


def demo_withheld(pv: PassView) -> bool:
    """True when this pass is a demo placeholder for a blacked-out field."""
    res = pv.result
    return res is not None and any(str(w).startswith(DEMO_WITHHELD_PREFIX)
                                   for w in res.warnings)


def status_cell(read: FieldRead | None, pv: PassView) -> Cell:
    if read is None:
        return Cell(classify_error(pv.error) or "no read", ROLE_WITHHELD)
    if read.ok:
        return Cell("ok", ROLE_DIM)
    if read.status == ABSENT and demo_withheld(pv):
        return Cell("not read", ROLE_WITHHELD)
    if read.status == ABSENT:
        return Cell("absent", ROLE_DIM)
    return Cell(status_label(read.status), ROLE_WITHHELD)


def value_cell(read: FieldRead | None, ftype: str, width: int = 34) -> Cell:
    """The value as parsed. Absent is ``.``; a withheld value renders EMPTY --
    spec section 4: flagged fields render empty, with the reason shown."""
    right = ftype == TYPE_NUMBER
    if read is None:
        return Cell("", PLAIN, right)
    if read.status == ABSENT:
        if isinstance(read.value, list):
            return Cell("[]", ROLE_DIM, right)
        return Cell(".", ROLE_DIM, right)
    if not read.ok:
        return Cell("", PLAIN, right)
    return Cell(clip(format_value(read.value, ftype), width), PLAIN, right)


def agree_cell(cmp: TwoPassField | None, a: PassView, b: PassView) -> Cell:
    if cmp is None:
        return Cell("one pass" if (a.ok or b.ok) else "-", ROLE_DIM)
    if not cmp.agree:
        return Cell("DIFF", ROLE_DIFF)
    if cmp.both_null:
        return Cell("both null", ROLE_DIM)
    return Cell("agree", ROLE_OK)


# ---------------------------------------------------------------------------
# pages screen
# ---------------------------------------------------------------------------

PAGE_COLUMNS = [
    ("#", True), ("page_id", False), ("source", False), ("gt", False),
    ("dumps", False), ("segment", False), ("lines", True), ("passes", True),
    ("agree", True), ("diff", True), ("null", True), ("withheld", True),
]

#: What the gt column says for a page with no ground-truth fixture.
NO_FIXTURE = "no fixture"


def gt_cell(status: str | None) -> Cell:
    """A fixture's ground_truth_status as written, or NO_FIXTURE. Only
    ``complete``/``partial`` fixtures can be scored, so the rest are dim."""
    if not status:
        return Cell(NO_FIXTURE, ROLE_DIM)
    return Cell(status, PLAIN if status in ("complete", "partial") else ROLE_DIM)


def frame_label(kind: str, ok: bool) -> str:
    """A short label for a Phase 2 frame kind.

    Kinds are an open set (anchoring is still changing): the two abbreviations
    here are for column width only, and any other kind is shown as itself.
    A frame that is not ok is upper-cased, like every failure label.
    """
    if kind == "two_anchor":
        short = "2-anchor"
    elif kind.startswith("single_anchor:"):
        which = kind.split(":", 1)[1]
        short = "1-anchor " + {"registration_block": "reg"}.get(which, which)
    else:
        short = kind or "no frame"
    return clip(short if ok else short.upper(), 24)


def segment_cell(s: SegmentStatus | None) -> Cell:
    if s is None:
        return Cell(ELLIPSIS, ROLE_DIM)
    if s.error:
        return Cell("unreadable", ROLE_WITHHELD)
    if not s.present:
        return Cell("-", ROLE_DIM)
    if not s.anchored:
        return Cell(frame_label(s.frame_kind, False), ROLE_WITHHELD)
    role = PLAIN if s.regions_ok == s.regions_total else ROLE_WITHHELD
    return Cell(f"{frame_label(s.frame_kind, True)} {s.regions_ok}/{s.regions_total}", role)


def segment_detail(s: SegmentStatus | None) -> Cell:
    """Phase 2's verdict in one line: the frame kind verbatim, and its reason."""
    if s is None or (not s.present and not s.error):
        return Cell("no crops", ROLE_DIM)
    if s.error:
        return Cell(s.error, ROLE_WITHHELD)
    if not s.anchored:
        return Cell(f"{s.frame_kind.upper()}: {s.frame_reason or 'no reason recorded'}",
                    ROLE_WITHHELD)
    out = (f"{s.frame_kind}, regions {s.regions_ok}/{s.regions_total}, "
           f"lines {s.n_lines if s.split_ok else 'UNSPLIT'}")
    if s.degraded:
        out += f"; degraded: {s.frame_reason}"
    return Cell(out, PLAIN if s.regions_ok == s.regions_total else ROLE_WITHHELD)


def dumps_cell(d: DumpStatus | None) -> Cell:
    if d is None:
        return Cell(ELLIPSIS, ROLE_DIM)
    if d.error:
        return Cell("unreadable", ROLE_WITHHELD)
    return Cell(f"{d.n_steps} steps", PLAIN) if d.present else Cell("-", ROLE_DIM)


def lines_cell(s: SegmentStatus | None) -> Cell:
    if s is None or not s.present or not s.anchored:
        return Cell("-", ROLE_DIM, True)
    if not s.split_ok:
        return Cell("UNSPLIT", ROLE_WITHHELD, True)
    return Cell(str(s.n_lines), PLAIN, True)


def passes_cell(replay: PageReplay | None) -> Cell:
    """Cached passes out of the passes the page's crops call for. A page whose
    every region the geometry gate refused says so: it has no crop to count,
    and "0/0" would read as an empty success."""
    if replay is None:
        return Cell(ELLIPSIS, ROLE_DIM, True)
    if replay.fully_refused:
        return Cell("refused", ROLE_WITHHELD, True)
    if replay.n_passes == 0:
        return Cell("-", ROLE_DIM, True)
    complete = replay.n_passes_present == replay.n_passes
    return frac(replay.n_passes_present, replay.n_passes,
                PLAIN if complete else ROLE_WITHHELD)


def page_row(i: int, page: PageRef, gt: str | None, dumps: DumpStatus | None,
             seg: SegmentStatus | None, replay: PageReplay | None) -> Row:
    if replay is None:
        rest = [Cell(ELLIPSIS, ROLE_DIM, True) for _ in range(5)]
    elif replay.n_passes_present == 0:
        # Nothing was read, so there is no count to show -- not a zero.
        rest = [passes_cell(replay)] + [count(None) for _ in range(4)]
    else:
        rest = [
            passes_cell(replay),
            count(replay.n_agree_read, ROLE_OK),
            count(replay.n_diff, ROLE_DIFF),
            count(replay.n_both_null),
            count(replay.n_withheld, ROLE_WITHHELD),
        ]
    return [
        num(i), text(page.page_id), text(clip(page.source_label, 44)), gt_cell(gt),
        dumps_cell(dumps), segment_cell(seg), lines_cell(seg), *rest,
    ]


def corpus_summary(pages: list[PageRef], gt: dict[str, str],
                   replays: dict[str, PageReplay]) -> Line:
    """Ground-truth coverage and refusals across the listed pages."""
    with_fx = sum(1 for p in pages if p.page_id in gt)
    refused = sum(1 for p in pages
                  if p.page_id in replays and replays[p.page_id].fully_refused)
    out: Line = [
        (f"{with_fx}", PLAIN), (" with a ground-truth fixture, ", ROLE_DIM),
        (f"{len(pages) - with_fx}", PLAIN),
        (" with none (not scored by the eval)", ROLE_DIM),
    ]
    if refused:
        out += [("  ·  ", ROLE_DIM), (f"{refused}", ROLE_WITHHELD),
                (" refused: Phase 2 could not anchor them, so nothing is extracted",
                 ROLE_DIM)]
    return out


# ---------------------------------------------------------------------------
# page screen: header
# ---------------------------------------------------------------------------

#: Phase 2 warnings that only repeat the frame reason shown just above them.
_REPEATS_FRAME_REASON = ("page not anchored:", "degraded frame:")
MAX_PHASE2_WARNINGS = 3


def phase2_lines(seg: SegmentStatus | None, replay: PageReplay | None,
                 requires_geometry: bool) -> list[Line]:
    """Phase 2's verdict for one page: frame kind and reason, the geometry
    gate's refusals, and the manifest's warnings."""
    if seg is None:
        return []
    head: Line = [("Phase 2  ", ROLE_DIM)]
    if seg.error:
        return [head + [("manifest unreadable", ROLE_WITHHELD), (f": {seg.error}", PLAIN)]]
    if not seg.present:
        return [head + [("not segmented", ROLE_WITHHELD),
                        (f": no manifest at {rel(seg.seg_dir)}/manifest.json -- run "
                         f"segmentation from the run screen (r, then 2)", ROLE_DIM)]]
    lines: list[Line] = []
    if not seg.anchored:
        lines.append(head + [("frame ", ROLE_DIM), (seg.frame_kind.upper(), ROLE_WITHHELD),
                             (f": {seg.frame_reason or 'no reason recorded'}", PLAIN)])
    else:
        lines.append(head + [
            ("frame ", ROLE_DIM), (seg.frame_kind, PLAIN),
            (f"  scale {seg.scale:.3f}" if seg.scale is not None else "", ROLE_DIM),
            ("  regions ", ROLE_DIM),
            (f"{seg.regions_ok}/{seg.regions_total}",
             PLAIN if seg.regions_ok == seg.regions_total else ROLE_WITHHELD),
            ("  lines ", ROLE_DIM),
            (str(seg.n_lines) if seg.split_ok else "UNSPLIT",
             PLAIN if seg.split_ok else ROLE_WITHHELD),
        ])
        if seg.degraded:
            lines.append([("         degraded: ", ROLE_DIM), (seg.frame_reason, PLAIN)])
    if replay is not None and replay.refused_regions:
        n, total = len(replay.refused_regions), len(replay.regions)
        lines.append([
            ("extraction refused ", ROLE_WITHHELD),
            ("for every region" if n == total else f"for {n} of {total} regions", PLAIN),
            (" by the pipeline's geometry gate" + (
                " ([inputs].require_manifest_geometry_ok = true)" if requires_geometry
                else ""), ROLE_DIM),
            (": nothing is read from a crop of an unknown part of the page", ROLE_DIM),
        ])
    extra = [w for w in seg.warnings if not w.startswith(_REPEATS_FRAME_REASON)]
    for w in extra[:MAX_PHASE2_WARNINGS]:
        lines.append([("  ! ", ROLE_DIFF), (w, ROLE_DIM)])
    if len(extra) > MAX_PHASE2_WARNINGS:
        lines.append([(f"  {ELLIPSIS} {len(extra) - MAX_PHASE2_WARNINGS} more Phase 2 "
                       f"warning(s) in {rel(seg.seg_dir)}/manifest.json", ROLE_DIM)])
    return lines


def page_head(page_id: str, source_label: str, gt: str | None, replay: PageReplay,
              requires_geometry: bool = True) -> list[Line]:
    """The page screen's header: identity, ground truth, totals, Phase 2."""
    head: Line = [(page_id, PLAIN)]
    if source_label:
        head.append((f"   {source_label}", ROLE_DIM))
    head.append(("   ground truth ", ROLE_DIM))
    if gt:
        head.append((gt, PLAIN))
    else:
        head.append((NO_FIXTURE, PLAIN))
        head.append((" (this page is not scored by the eval)", ROLE_DIM))
    pc = passes_cell(replay)
    head += [("   passes ", ROLE_DIM), (pc.text, pc.role)]
    if replay.n_passes_present:
        head += [
            ("  ·  agree ", ROLE_DIM), (str(replay.n_agree_read), ROLE_OK),
            ("  diff ", ROLE_DIM),
            (str(replay.n_diff), ROLE_DIFF if replay.n_diff else ROLE_DIM),
            ("  withheld ", ROLE_DIM),
            (str(replay.n_withheld), ROLE_WITHHELD if replay.n_withheld else ROLE_DIM),
        ]
    return [head] + phase2_lines(replay.segment, replay, requires_geometry)


# ---------------------------------------------------------------------------
# page screen
# ---------------------------------------------------------------------------

REGION_COLUMNS = [("region", False), ("agree", True), ("diff", True), ("wh A", True),
                  ("wh B", True), ("state", False)]
FIELD_COLUMNS = [("field", False), ("A", False), ("A status", False), ("B", False),
                 ("B status", False), ("agree", False)]


def region_label(crop: CropView) -> str:
    return crop.region if crop.line_index is None else f"rx L{crop.line_index}"


def region_rows(replay: PageReplay) -> list[tuple[str, Row]]:
    """``(key, row)`` per crop, plus one row per region that has no crops."""
    out: list[tuple[str, Row]] = []
    for rv in replay.regions:
        if rv.error or rv.excluded:
            label = "rx" if rv.per_line else rv.region
            state = classify_error(rv.error) if rv.error else "excluded"
            out.append((f"{rv.region}:none", [
                text(label), count(None), count(None), count(None), count(None),
                Cell(state, ROLE_WITHHELD)]))
            continue
        if rv.per_line and not rv.crops:
            out.append((f"{rv.region}:none", [
                text("rx"), count(None), count(None), count(None), count(None),
                Cell("no lines", ROLE_DIM)]))
        for crop in rv.crops:
            have = crop.comparison is not None
            out.append((crop_key(crop), [
                text(region_label(crop)),
                count(crop.n_agree_read, ROLE_OK) if have else count(None),
                count(crop.n_diff, ROLE_DIFF) if have else count(None),
                count(crop.n_withheld("A"), ROLE_WITHHELD) if crop.a.ok else count(None),
                count(crop.n_withheld("B"), ROLE_WITHHELD) if crop.b.ok else count(None),
                Cell(crop.state, ROLE_WITHHELD) if crop.state else Cell("", PLAIN),
            ]))
    return out


def crop_key(crop: CropView) -> str:
    return f"{crop.region}:{'' if crop.line_index is None else crop.line_index}"


def field_rows(crop: CropView, cfg: Config) -> list[tuple[str, Row]]:
    out: list[tuple[str, Row]] = []
    for name in crop.fields:
        ftype = field_type(cfg, name)
        ra, rb = crop.a.read(name), crop.b.read(name)
        cmp = None if crop.comparison is None else crop.comparison.get(name)
        out.append((name, [
            text(name),
            value_cell(ra, ftype), status_cell(ra, crop.a),
            value_cell(rb, ftype), status_cell(rb, crop.b),
            agree_cell(cmp, crop.a, crop.b),
        ]))
    return out


def _raw_repr(v: Any) -> str:
    try:
        return json.dumps(v, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(v)


def field_detail(crop: CropView, name: str, cfg: Config, show_raw: bool) -> list[Line]:
    """The detail panel for one field: both passes in full, and every reason."""
    spec = field_spec(cfg, name)
    ftype = field_type(cfg, name)
    cmp = None if crop.comparison is None else crop.comparison.get(name)
    agree = agree_cell(cmp, crop.a, crop.b)
    lines: list[Line] = [[
        (f"{crop_label(crop)} · {name}", PLAIN),
        (f"  ({spec.get('label', name)}, {ftype})", ROLE_DIM),
        ("   ", PLAIN),
        (agree.text, agree.role),
    ]]
    if cmp is not None and not cmp.status_agree and cmp.agree:
        lines.append([("    same value, different reason: ", ROLE_DIM),
                      (f"A {cmp.status_a} / B {cmp.status_b}", ROLE_DIM)])
    for tag, pv in crop.passes():
        lines.append([])
        lines.append([(f"{tag}  ", PLAIN), (f"{pv.prompt_name} ({pv.prompt_version})", ROLE_DIM)])
        read = pv.read(name)
        if read is None:
            lines.append([("   no result: ", ROLE_WITHHELD), (pv.error or "-", PLAIN)])
            continue
        sc = status_cell(read, pv)
        if read.ok:
            if isinstance(read.value, list):
                lines.append([("   value  ", ROLE_DIM), (f"{len(read.value)} item(s)", PLAIN),
                              ("   ", PLAIN), (sc.text, sc.role)])
                for item in format_items(read.value, ftype):
                    lines.append([("     - ", ROLE_DIM), (item, PLAIN)])
            else:
                lines.append([("   value  ", ROLE_DIM), (format_value(read.value, ftype), PLAIN),
                              ("   ", PLAIN), (sc.text, sc.role)])
        elif read.status == ABSENT and demo_withheld(pv):
            lines.append([("   value  ", ROLE_DIM), ("(not read)", ROLE_WITHHELD),
                          ("   withheld: blacked out on this slip; no model reading "
                           "is shown", ROLE_DIM)])
        elif read.status == ABSENT:
            lines.append([("   value  ", ROLE_DIM), ("[]" if isinstance(read.value, list) else ".",
                                                     ROLE_DIM),
                          ("   absent: the model reported nothing written there", ROLE_DIM)])
        else:
            lines.append([("   value  ", ROLE_DIM), ("(withheld)", ROLE_WITHHELD), ("   ", PLAIN),
                          (sc.text, sc.role)])
        if read.reason:
            lines.append([("   why    ", ROLE_DIM),
                          (read.reason, ROLE_WITHHELD if read.failed else ROLE_DIM)])
        if read.source_key is not None or read.raw_value is not None:
            lines.append([("   raw    ", ROLE_DIM), (_raw_repr(read.raw_value), PLAIN),
                          (f"   under key {read.source_key!r}" if read.source_key else "",
                           ROLE_DIM)])
    lines.append([])
    lines.extend(crop_footer(crop))
    if show_raw:
        lines.extend(raw_replies(crop))
    return lines


def crop_footer(crop: CropView) -> list[Line]:
    shape = ""
    res = crop.a.result or crop.b.result
    if res is not None and res.crop_shape_hw:
        h, w = res.crop_shape_hw
        shape = f"  {w}x{h}px"
    out: list[Line] = [[
        ("crop   ", ROLE_DIM),
        (rel(crop.crop_path) if crop.crop_path else "-", PLAIN),
        (shape, ROLE_DIM),
        ("" if crop.crop_exists or crop.crop_path is None else "  (no such file)",
         ROLE_WITHHELD),
    ]]
    cached = []
    for tag, pv in crop.passes():
        if pv.result is not None:
            cached.append(f"{tag} {'cached' if pv.result.from_cache else 'inferred now'}")
        else:
            cached.append(f"{tag} {classify_error(pv.error)}")
    out.append([("cache  ", ROLE_DIM), (" · ".join(cached), PLAIN)])
    # A crop's geometry notes (e.g. a clamped box) are attached to BOTH passes'
    # results; show such a note once, and prefix only the pass-specific ones.
    per_pass = {tag: list(pv.result.warnings) for tag, pv in crop.passes()
                if pv.result is not None}
    shared = [w for w in per_pass.get("A", []) if w in per_pass.get("B", [])] \
        if len(per_pass) == 2 else []
    for w in dict.fromkeys(shared):
        out.append([("note   ", ROLE_DIM), (w, ROLE_DIM)])
    for tag, ws in per_pass.items():
        for w in dict.fromkeys(ws):
            if w not in shared:
                out.append([("note   ", ROLE_DIM), (f"{tag}: {w}", ROLE_DIM)])
    return out


def raw_replies(crop: CropView) -> list[Line]:
    """The model's replies: evidence for debugging, never a fallback value."""
    out: list[Line] = [[], [("raw replies (evidence only, never used as a value)", ROLE_DIM)]]
    for tag, pv in crop.passes():
        if pv.result is None:
            out.append([(f"--- {tag}: no reply ({classify_error(pv.error)})", ROLE_DIM)])
            continue
        r = pv.result
        out.append([(f"--- {tag} {pv.prompt_version} (field {r.raw_text_field or '-'}, "
                     f"json {'ok' if r.json_ok else 'FAILED'}"
                     f"{', salvaged' if r.json_salvaged else ''})", ROLE_DIM)])
        body = (r.raw_text or "").strip() or "(empty)"
        out.extend([[(ln, PLAIN)] for ln in body.splitlines()])
    return out


def region_head(rv: RegionView, crop: CropView | None) -> Line:
    label = rv.region if crop is None else crop_label(crop)
    return [
        (label, PLAIN),
        (f"  {rv.segment_region}", ROLE_DIM),
        (f"   A {rv.versions[0]}  ·  B {rv.versions[1]}", ROLE_DIM),
    ]


def region_problem_detail(rv: RegionView, seg: SegmentStatus | None = None,
                          requires_geometry: bool = True) -> list[Line]:
    """Why a region has no crop to show -- in the pipeline's own words."""
    if rv.excluded:
        return [[("excluded", ROLE_WITHHELD),
                 (": Phase 2 did not trust the prescription line split, so it wrote no "
                  "line crops and nothing was extracted", PLAIN)],
                [("why    ", ROLE_DIM), (rv.excluded, PLAIN)]]
    if rv.error:
        label = classify_error(rv.error)
        if label in REFUSAL_LABELS:
            out: list[Line] = [
                [("refused", ROLE_WITHHELD), (f" ({label}): the extraction pipeline does "
                                              f"not read this region of this page", PLAIN)],
                [("why    ", ROLE_DIM), (rv.error, PLAIN)],
            ]
            if seg is not None and seg.present and not seg.anchored:
                out.append([("frame  ", ROLE_DIM), (seg.frame_kind.upper(), ROLE_WITHHELD),
                            (f": {seg.frame_reason or 'no reason recorded'}", PLAIN)])
            if requires_geometry:
                out.append([("gate   ", ROLE_DIM),
                            ("[inputs].require_manifest_geometry_ok = true in the extract "
                             "config (spec section 1.3); nothing was read from the cache "
                             "or sent", ROLE_DIM)])
            return out
        out = [[(label, ROLE_WITHHELD)], [(rv.error, PLAIN)]]
        if label == "not segmented":
            out.append([("run segmentation for this page from the run screen (r, then 2)",
                         ROLE_DIM)])
        return out
    return [[("no prescription line crops for this page", ROLE_DIM)]]


# ---------------------------------------------------------------------------
# eval screen (from the metrics JSON the eval CLI writes)
# ---------------------------------------------------------------------------


def _outcome_role(outcome: str) -> str:
    if outcome in CORRECT_OUTCOMES:
        return ROLE_OK
    if outcome in EMITTED_WRONG_OUTCOMES:
        return ROLE_DIFF
    if outcome in WITHHELD_OUTCOMES:
        return ROLE_WITHHELD
    return PLAIN


def outcome_cell(outcome: str) -> Cell:
    """The vitals report's own marks (``ok``, ``WRONG``, ``MISSED-wh``...)."""
    return Cell(_OUTCOME_MARK.get(outcome, outcome), _outcome_role(outcome))


Table = tuple[list[tuple[str, bool]], list[Row]]


def vitals_field_table(m: dict[str, Any]) -> Table:
    """Table [5] of ``python -m src.eval vitals``."""
    cols = [("field", False), ("acc", True), ("n_ok", True), ("n", True), ("rec_acc", True),
            ("rec_ok", True), ("n_rec", True), ("wrong", True), ("spur", True),
            ("miss_abs", True), ("miss_wh", True)]
    rows = []
    for f in m.get("per_field") or []:
        o = f.get("outcomes") or {}
        rows.append([
            text(f.get("field")), num(f.get("exact_match_accuracy"), ".3f"),
            num(f.get("n_correct")), num(f.get("n_scored")),
            num(f.get("recorded_field_accuracy"), ".3f"),
            num(f.get("n_recorded_correct")), num(f.get("n_recorded_on_slip")),
            count(o.get("wrong"), ROLE_DIFF), count(o.get("spurious"), ROLE_DIFF),
            count(o.get("missed_absent"), ROLE_WITHHELD),
            count(o.get("missed_withheld"), ROLE_WITHHELD),
        ])
    return cols, rows


def vitals_overall_table(m: dict[str, Any]) -> Table:
    """Table [6] of ``python -m src.eval vitals``."""
    o = m.get("overall") or {}
    cols = [("measure", False), ("value", True), ("n", True)]
    rows = [
        [text("exact-match accuracy (all fields)"),
         num(o.get("exact_match_accuracy"), ".3f"),
         frac(o.get("n_correct"), o.get("n_fields_scored"))],
        [text("exact-match accuracy (recorded fields only)"),
         num(o.get("recorded_field_accuracy"), ".3f"),
         frac(o.get("n_recorded_correct"), o.get("n_recorded_on_slip"))],
        [text("emitted a wrong value (no warning to the reviewer)"),
         num(o.get("emitted_wrong_rate"), ".3f", ROLE_DIFF if o.get("n_emitted_wrong") else ROLE_DIM),
         frac(o.get("n_emitted_wrong"), o.get("n_fields_scored"))],
        [text("withheld (truth lost, nothing false asserted)"),
         num(o.get("withheld_rate"), ".3f", ROLE_WITHHELD if o.get("n_withheld") else ROLE_DIM),
         frac(o.get("n_withheld"), o.get("n_fields_scored"))],
    ]
    return cols, rows


def vitals_outcome_grid(m: dict[str, Any]) -> Table:
    """Table [3] of ``python -m src.eval vitals``: outcome per page and field."""
    pages = m.get("pages") or []
    names: list[str] = []
    for p in pages:
        for f in p.get("fields") or []:
            if f.get("field") not in names:
                names.append(str(f.get("field")))
    cols = [("page_id", False)] + [(n, False) for n in names] + [("correct", True)]
    rows = []
    for p in pages:
        by = {f.get("field"): f for f in p.get("fields") or []}
        pid = str(p.get("page_id")) + (" ~" if p.get("partial_ground_truth") else "")
        rows.append([text(pid)] + [
            outcome_cell(str(by[n].get("outcome"))) if n in by else text("-", ROLE_DIM)
            for n in names
        ] + [frac(p.get("n_correct"), p.get("n_fields"))])
    return cols, rows


def extract_ab_table(m: dict[str, Any]) -> Table:
    """Table [3] of ``python -m src.eval extract``: pass A vs pass B per region."""
    cols = [("region", False), ("A acc", True), ("A n_ok/n", True), ("A cer", True),
            ("B acc", True), ("B n_ok/n", True), ("B cer", True)]
    rows = []
    per = m.get("per_region_overall") or {}
    for region in m.get("regions") or list(per):
        r = per.get(region) or {}
        a, b = r.get("pass_a") or {}, r.get("pass_b") or {}
        rows.append([
            text(region),
            num(a.get("exact_match_accuracy"), ".3f"),
            frac(a.get("n_correct"), a.get("n_fields_scored")),
            num(a.get("mean_cer"), ".3f"),
            num(b.get("exact_match_accuracy"), ".3f"),
            frac(b.get("n_correct"), b.get("n_fields_scored")),
            num(b.get("mean_cer"), ".3f"),
        ])
    return cols, rows


def extract_field_table(m: dict[str, Any]) -> Table:
    """Table [2] of ``python -m src.eval extract``: per field, pass A."""
    cols = [("region", False), ("field", False), ("acc", True), ("n_ok/n", True),
            ("rec_acc", True), ("rec_ok/n_rec", True), ("cer_mean", True),
            ("cer_charw", True), ("n_cer", True), ("wrong", True), ("withheld", True)]
    rows = []
    for f in m.get("per_field_pass_a") or []:
        rows.append([
            text(f.get("region")), text(f.get("field")),
            num(f.get("exact_match_accuracy"), ".3f"),
            frac(f.get("n_correct"), f.get("n_scored")),
            num(f.get("recorded_field_accuracy"), ".3f"),
            frac(f.get("n_recorded_correct"), f.get("n_recorded_on_slip")),
            num(f.get("mean_cer"), ".3f"), num(f.get("char_weighted_cer"), ".3f"),
            num(f.get("n_cer_scored")),
            count(f.get("n_emitted_wrong"), ROLE_DIFF),
            count(f.get("n_withheld"), ROLE_WITHHELD),
        ])
    return cols, rows


def extract_agreement_table(m: dict[str, Any]) -> Table:
    """Table [5] of ``python -m src.eval extract``: two-pass agreement per field."""
    cols = [("region", False), ("field", False), ("n", True), ("agree", True),
            ("both_read", True), ("agree|read", True), ("both_null", True),
            ("agr+ok", True), ("agr+BAD", True), ("dis+ok", True), ("dis+bad", True)]
    rows = []
    for a in (m.get("two_pass_agreement") or {}).get("per_field") or []:
        x = a.get("crossed_with_pass_a_correctness") or {}
        rows.append([
            text(a.get("region")), text(a.get("field")), num(a.get("n_compared")),
            num(a.get("agreement_rate"), ".3f"),
            frac(a.get("n_agree_both_read"), a.get("n_both_passes_read_a_value")),
            num(a.get("agreement_rate_both_read"), ".3f"),
            count(a.get("n_both_null")),
            count(x.get("agree_and_correct"), ROLE_OK),
            count(x.get("agree_and_incorrect"), ROLE_DIFF),
            count(x.get("disagree_and_correct")),
            count(x.get("disagree_and_incorrect")),
        ])
    return cols, rows


def extract_agreement_overall(m: dict[str, Any]) -> list[Line]:
    o = (m.get("two_pass_agreement") or {}).get("overall") or {}

    def rate(n, d) -> str:
        return f"{n}/{d} = {n / d:.3f}" if isinstance(n, int) and d else "-"

    return [
        [("OVERALL two-pass agreement: ", PLAIN),
         (rate(o.get("n_agree"), o.get("n_compared")), PLAIN)],
        [("  restricted to fields where BOTH passes read a value: ", ROLE_DIM),
         (rate(o.get("n_agree_both_read"), o.get("n_both_read")), PLAIN)],
        [("  agreed and still wrong: ", ROLE_DIM),
         (str(o.get("n_agreed_and_wrong", "-")), ROLE_DIFF if o.get("n_agreed_and_wrong") else ROLE_DIM),
         ("   disagreed while pass A was right: ", ROLE_DIM),
         (str(o.get("n_disagreed_and_pass_a_right", "-")), PLAIN)],
        [("  a signal, not a flag: nothing in this codebase resolves a disagreement "
          "(phase 5)", ROLE_DIM)],
    ]


def extract_alignment_table(m: dict[str, Any]) -> Table:
    """Table [4] of ``python -m src.eval extract``: prescription line alignment."""
    cols = [("page_id", False), ("crops", True), ("gt", True), ("split_ok", False),
            ("positional?", False), ("matched", True), ("gt_unmatched", True),
            ("extra", True), ("declined", True), ("reason", False)]
    rows = []
    for a in m.get("prescription_alignment") or []:
        c = a.get("content_anchored") or {}
        rows.append([
            text(a.get("page_id")), num(a.get("n_line_crops")),
            num(a.get("n_ground_truth_prescriptions")),
            text("yes" if a.get("phase2_split_trusted") else "NO"),
            text("yes" if a.get("positional_scoring_eligible") else "no",
                 PLAIN if a.get("positional_scoring_eligible") else ROLE_DIM),
            num(c.get("n_matched")), count(c.get("n_ground_truth_unmatched"), ROLE_WITHHELD),
            count(c.get("n_extracted_unmatched"), ROLE_DIFF),
            count(a.get("n_lines_reported_not_a_medicine")),
            text(a.get("exclusion_reason") or "-", ROLE_DIM if not a.get("exclusion_reason") else PLAIN),
        ])
    return cols, rows


def eval_coverage(pages: list[PageRef], gt: dict[str, str], fixtures_dir: str) -> Line:
    """Which pages the eval tables can cover. The eval CLI scores fixture pages
    only (and only those with transcribed ground truth); a listed page without
    a fixture is not in these tables, by design, rather than scored as empty."""
    listed = {p.page_id for p in pages}
    with_fx = len(listed & set(gt))
    out: Line = [("scores fixture pages only (", ROLE_DIM), (fixtures_dir, ROLE_DIM),
                 ("): ", ROLE_DIM),
                 (f"{with_fx} of {len(listed)}", PLAIN),
                 (" listed page(s) have a fixture; ", ROLE_DIM),
                 (f"{len(listed) - with_fx}", PLAIN),
                 (" have none and are not in these tables", ROLE_DIM)]
    unlisted = len(set(gt) - listed)
    if unlisted and listed:
        out.append((f"; {unlisted} fixture(s) are for pages not in the input list", ROLE_DIM))
    return out


def eval_summary_line(kind: str, m: dict[str, Any] | None) -> str:
    """One line for the eval screen's header -- the headline number."""
    if not m:
        return "-"
    if kind == "vitals":
        o = m.get("overall") or {}
        acc = o.get("exact_match_accuracy")
        return (f"exact-match {o.get('n_correct')}/{o.get('n_fields_scored')}"
                + (f" = {acc:.3f}" if isinstance(acc, float) else ""))
    o = (m.get("two_pass_agreement") or {}).get("overall") or {}
    return (f"two-pass agreement {o.get('n_agree')}/{o.get('n_compared')}, "
            f"both read {o.get('n_agree_both_read')}/{o.get('n_both_read')}")
