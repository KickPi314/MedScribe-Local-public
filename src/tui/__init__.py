"""Terminal UI over the existing pipeline (``python -m src.tui``).

A keyboard-driven, full-screen front end for the stages that exist today
(spec section 9 phases 1-4): see the input pages and their page_ids, run or
replay preprocess -> segment -> extract for one page, browse one page's
extraction region by region (both passes, each field's parse status, the
withholding reason), and view the eval tables ``python -m src.eval`` computes.

It is a FRONT END, not a second pipeline. Every number on screen comes from
calling the existing modules -- ``src.preprocess``, ``src.segment``,
``src.extract`` (including ``agreement.py``'s two-pass comparison) and the
``src.eval`` CLI itself -- and nothing here re-derives what they compute.
``workspace.py`` is the non-UI half (paths, discovery, cache replay, stage
runs, the eval runner) and is testable without a terminal; ``views.py`` says
what each table cell contains and what it means; ``app.py`` is the Textual UI
and the only place a meaning is turned into a colour.

NETWORK POSTURE (spec section 1.1). By default the TUI opens no socket at all:

* extraction is a pure replay of the spec section 3.5 cache. The client handed
  to ``extract_region`` in replay mode is :class:`workspace.ReplayOnlyClient`,
  which raises instead of sending anything, and ``allow_inference`` is false;
* the eval screen runs ``python -m src.eval`` in-process against a generated
  copy of config/eval.toml whose only change is
  ``run_extraction_if_missing = false``, so it neither preflights Ollama nor
  re-infers a cache miss (a miss fails loudly instead). It also switches off
  the per-page/agreement JSON writes the eval CLI makes as a side effect, so
  viewing scores writes only the TUI's own metrics JSON;
* ``--refresh`` and every refresh-style option are never passed, anywhere;
* Textual's devtools client (the only socket code in Textual, and only when
  ``TEXTUAL=devtools`` and the separate ``textual-dev`` package are both
  present) is disabled when the app is constructed;
* slip images are drawn by ``textual-image`` (Pillow decodes, the terminal
  draws; no network code). ``o`` hands a file inside the workspace to the
  OS's default image viewer (``os.startfile`` / ``open`` / ``xdg-open``) --
  a local file path, never a URL. See ``images.py``.

The one exception is an explicit, confirmed action on the run screen that
infers the passes missing from the cache. It first calls Ollama's
``/api/version`` through the existing loopback-only client and shows the
version (a silent Ollama auto-update has changed model outputs before), and
only sends inference requests after the operator confirms on that screen.
Cached passes are reused, never re-sent.

BAD GEOMETRY IS NEVER EXTRACTED. Before any region is read -- from the cache
or by inference -- the extraction pipeline's own manifest gate (the check
``[inputs].require_manifest_geometry_ok`` in config/extract.toml switches on)
is asked whether it would read it. A page Phase 2 could not anchor, or a
region it marked unsound, is shown as refused with the pipeline's reason and
the frame kind; nothing is read or sent for it. Phase 2's frame kinds are an
open set and are displayed verbatim; decisions use ``frame.ok`` and the gate.
Pages without a ground-truth fixture are listed and browsable like any other
and marked "no fixture"; the eval scores fixture pages only.

NOT HERE, deliberately: formulary matching, flagging and the field state
machine (phase 5), the real review UI (phase 6; the page screen's crop and
full-page views here are a prototype of its image side), export and
the audit log (phase 7), packaging (phase 8). No passes' disagreement is
resolved and no value is picked or corrected; both readings are shown.

DEMO MODE (``python -m src.tui --demo``, built by ``demo.py``) runs the same
screens over a demo workspace in a fresh temporary directory, removed on
exit: first two real slips with their identifiers blacked out (shared with
consent; shipped in ``demo_data/redacted/``, header and date withheld), then
made-up scans, Phase 2 manifests and crops, cached replies and fixtures, from
the same generators the tests use. The header says so; segmentation (no
letterhead templates are shipped) and the inference action are refused.

PHI: the screens show patient data at runtime (that is their purpose), but
this package writes nothing patient-derived outside ``data/out/`` (the
derived eval config and the eval metrics JSON go to ``data/out/tui/``, and
``o`` on the full-page view writes the page with its boxes to
``data/out/tui/page_views/`` before opening it) and keeps no log file.
"""

__all__ = ["app", "demo", "images", "views", "workspace"]
