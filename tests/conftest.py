"""Shared fixtures for the TUI tests. SYNTHETIC DATA ONLY.

Everything a test touches is generated under pytest's ``tmp_path`` by the
synthetic writers in ``src/tui/demo.py`` (shared with ``python -m src.tui
--demo``): two synthetic "scans", Phase 2 crops and manifests, extraction cache
entries built with the real ``src.extract.cache`` key function, and a
ground-truth fixture. No value here or there comes from a real slip -- the
names, IDs, products and readings are invented placeholders ("SYN-0001",
"SYNTH-A", ...).

Two guards run for every test, through a Python audit hook:

* ``no_phi_reads`` fails the test if anything opens or lists a file under
  ``samples/`` or ``data/`` -- the folders that hold real patient data;
* ``network`` records every socket connect, name lookup and urllib request,
  so a test can assert that the default flows send nothing.

The tracked config files (config/*.toml, config/templates/*.png) are read as
they are by the app: they are configuration, not patient data.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.extract import cache as cache_mod  # noqa: E402
from src.extract.config import prompt_spec, region_prompt_names, region_spec  # noqa: E402
from src.preprocess.ingest import page_id_for  # noqa: E402
from src.tui import demo  # noqa: E402
from src.tui.demo import FRAMES, GROUND_TRUTH, N_LINES, REPLIES  # noqa: E402,F401
from src.tui.workspace import Workspace  # noqa: E402

# ---------------------------------------------------------------------------
# audit-hook guards
# ---------------------------------------------------------------------------

_PHI_ROOTS = tuple(os.path.normcase(str(p)) for p in (PROJECT_ROOT / "samples",
                                                      PROJECT_ROOT / "data"))
_STATE: dict[str, Any] = {"phi": None, "net": None}


def _audit(event: str, args: tuple) -> None:
    phi, net = _STATE["phi"], _STATE["net"]
    if phi is not None and event in ("open", "os.scandir", "os.listdir"):
        target = args[0] if args else None
        if isinstance(target, (str, bytes, os.PathLike)):
            try:
                path = os.path.normcase(os.path.abspath(os.fsdecode(target)))
            except (TypeError, ValueError):
                path = ""
            if any(path == r or path.startswith(r + os.sep) for r in _PHI_ROOTS):
                phi.append((event, path))
    if net is not None and event in ("socket.connect", "socket.getaddrinfo",
                                     "urllib.Request", "socket.sendto"):
        net.append((event, args[1:] if event == "socket.connect" else args[:2]))


sys.addaudithook(_audit)


@pytest.fixture(autouse=True)
def no_phi_reads():
    """Every test: nothing may open or list a file in the real-data folders."""
    seen: list[tuple[str, str]] = []
    _STATE["phi"] = seen
    try:
        yield seen
    finally:
        _STATE["phi"] = None
    assert not seen, f"a test touched the patient-data folders: {seen[:5]}"


@pytest.fixture
def network():
    """Records connect / getaddrinfo / urllib.Request events during the test."""
    events: list[tuple[str, Any]] = []
    _STATE["net"] = events
    try:
        yield events
    finally:
        _STATE["net"] = None


def _templates_available() -> bool:
    """True when the letterhead template PNGs Phase 2 anchors on are present.

    They are clinic letterhead crops, so the public copy of this repo does not
    ship them; a test that runs the real segment stage needs them.
    """
    from src.preprocess.config import ConfigError
    from src.segment.anchors import load_templates
    from src.segment.config import load_segment_config

    try:
        load_templates(load_segment_config())
    except ConfigError:
        return False
    return True


needs_templates = pytest.mark.skipif(
    not _templates_available(),
    reason="needs the letterhead templates in config/templates/ (not shipped in "
           "the public copy; regenerate with `python -m src.segment make-templates`)",
)


OLLAMA_PORT = 11434


def outbound(events: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Events that would be a request to Ollama or to anywhere off this machine.

    asyncio on Windows builds its event-loop wake-up pipe from a loopback
    socket pair, which connects to 127.0.0.1 on an ephemeral port; that is
    process-internal plumbing, not a request, and is the only thing allowed.
    """
    bad = []
    for event, args in events:
        if event == "socket.connect":
            addr = args[0] if args else None
            host, port = (addr[0], addr[1]) if isinstance(addr, tuple) and len(addr) >= 2 else (addr, None)
            if host not in ("127.0.0.1", "::1") or port == OLLAMA_PORT:
                bad.append((event, args))
        else:
            bad.append((event, args))
    return bad


# ---------------------------------------------------------------------------
# synthetic workspace
# ---------------------------------------------------------------------------

# The synthetic replies, ground truth, frames and file writers live in
# src/tui/demo.py, shared with ``python -m src.tui --demo``; REPLIES,
# GROUND_TRUTH, N_LINES and FRAMES are re-exported here for the tests.


class FakeOllama:
    """Stands in for OllamaClient. Records calls, in order, into ``events``
    (shared by every instance a workspace builds); opens no socket."""

    def __init__(self, cfg, events: list[str], prompts: list[str], *,
                 version: str = "9.9.9-test", fail_version: bool = False) -> None:
        self.base_url = "http://127.0.0.1:11434"
        self.model = str(cfg.get("model", "name"))
        self.events = events
        self.prompts = prompts
        self._version = version
        self._fail_version = fail_version

    def version(self) -> str:
        self.events.append("version")
        if self._fail_version:
            from src.extract.client import OllamaError
            raise OllamaError("cannot reach Ollama (test)")
        return self._version

    def preflight(self) -> list[str]:
        self.events.append("preflight")
        return [f"ollama {self._version} (fake)"]

    def generate(self, prompt: str, image_bytes: bytes, options=None):
        from src.extract.client import ModelReply

        self.events.append("generate")
        self.prompts.append(prompt)
        text = json.dumps({"wt_kg": 10.25, "temp_f": 99.1, "spo2_pct": 97, "hr": 110,
                           "mac_cm": None, "abd_cm": None})
        return ModelReply(text=text, text_field="response",
                          raw={"done_reason": "stop", "model": self.model})


@dataclass
class Synth:
    root: Path
    ws: Workspace
    good: str
    bare: str
    crops: dict[tuple[str, int | None], bytes] = field(default_factory=dict)
    #: Every client the workspace built for the explicit inference action.
    clients: list[FakeOllama] = field(default_factory=list)
    #: Ordered log of every call made on any of those clients.
    events: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    @property
    def cfg(self):
        return self.ws.extract_cfg

    def cache_path(self, region: str, tag: str, line_index: int | None = None) -> Path:
        cfg = self.cfg
        segment_region = str(region_spec(cfg, region)["segment_region"])
        prompt = region_prompt_names(cfg, region)[0 if tag == "A" else 1]
        version = str(prompt_spec(cfg, prompt)["version"])
        key = cache_mod.make_key(self.crops[(region, line_index)], segment_region, cfg, version)
        return cache_mod.path_for(key, cfg)

    def drop_cache(self, region: str, tag: str, line_index: int | None = None) -> Path:
        p = self.cache_path(region, tag, line_index)
        p.unlink()
        return p


def build_synth(root: Path, *, extra_overrides: tuple[str, ...] = (),
                **fake_kwargs: Any) -> Synth:
    """``fake_kwargs`` go to every :class:`FakeOllama` the workspace builds;
    ``extra_overrides`` are further ``SECTION.KEY=VALUE`` extract overrides."""
    rng = np.random.default_rng(20260101)
    scans = root / "scans"
    scans.mkdir(parents=True)
    (scans / "synthetic_a.png").write_bytes(demo.synthetic_scan(rng))
    (scans / "synthetic_b.png").write_bytes(demo.synthetic_scan(rng))
    good = page_id_for(scans / "synthetic_a.png", 0)
    bare = page_id_for(scans / "synthetic_b.png", 0)

    synth_holder: dict[str, Synth] = {}

    def factory(cfg):
        s = synth_holder["s"]
        c = FakeOllama(cfg, s.events, s.prompts, **fake_kwargs)
        s.clients.append(c)
        return c

    # Raises if any path the app will use is outside the temporary directory.
    ws = demo.synthetic_workspace(root, inputs=[scans], client_factory=factory,
                                  extra_overrides=extra_overrides)
    synth = Synth(root=root, ws=ws, good=good, bare=bare)
    synth_holder["s"] = synth

    # Phase 2 output and both passes' cache entries for the good page, and
    # ground truth for the good page only.
    synth.crops = demo.write_reference_page(ws, good, rng, REPLIES)
    demo.write_fixture(ws, good, scans / "synthetic_a.png", GROUND_TRUTH)
    demo.check_inside(ws, root)
    return synth


@pytest.fixture
def synth(tmp_path: Path) -> Synth:
    return build_synth(tmp_path / "ws")


# ---------------------------------------------------------------------------
# more synthetic pages: any Phase 2 frame kind, multi-page PDFs
# ---------------------------------------------------------------------------

def add_scan(synth: Synth, name: str, seed: int) -> str:
    """A further synthetic single-page scan; returns its page_id."""
    return demo.add_scan(synth.root / "scans", name, seed)[1]


def add_pdf(synth: Synth, name: str, n_pages: int) -> list[str]:
    """A synthetic multi-page PDF (vector boxes, no text); returns its page_ids."""
    from src.preprocess import ingest

    doc = ingest.fitz.open()
    for i in range(n_pages):
        page = doc.new_page(width=420, height=595)
        page.draw_rect(ingest.fitz.Rect(30 + 25 * i, 40, 300, 70),
                       color=(0, 0, 0), fill=(0.3, 0.3, 0.3))
    path = synth.root / "scans" / f"{name}.pdf"
    doc.save(str(path))
    doc.close()
    return [page_id_for(path, i) for i in range(n_pages)]


def write_phase2(synth: Synth, page_id: str, frame: dict[str, Any] | None, *,
                 crops: bool, cache: bool, bad_regions: tuple[str, ...] = (),
                 seed: int = 7) -> None:
    """:func:`src.tui.demo.write_phase2` on the synthetic workspace."""
    demo.write_phase2(synth.ws, page_id, frame, crops=crops, cache=cache,
                      bad_regions=bad_regions, seed=seed)


@dataclass
class Geo:
    """The synthetic workspace plus one page per frame kind and a 3-page PDF."""

    synth: Synth
    #: frame label (a FRAMES key, or "bad_region") -> page_id
    ids: dict[str, str]
    pdf: list[str]

    @property
    def refused(self) -> list[str]:
        return [self.ids[k] for k in ("rejected", "unanchored", "new_bad", "null")]


def build_geo(root: Path, **kwargs: Any) -> Geo:
    synth = build_synth(root, **kwargs)
    ids: dict[str, str] = {}
    layout = {
        # label: (frame, crops, cache, bad regions)
        "rejected": (FRAMES["rejected"], True, True, ()),  # stale crops AND readings
        "unanchored": (FRAMES["unanchored"], False, False, ()),
        "single": (FRAMES["single"], True, True, ()),
        "new_ok": (FRAMES["new_ok"], True, True, ()),
        "new_bad": (FRAMES["new_bad"], False, False, ()),
        "null": (FRAMES["null"], False, False, ()),
        "bad_region": (FRAMES["two"], True, False, ("vitals_column",)),
    }
    for n, (label, (frame, crops, cache, bad)) in enumerate(layout.items()):
        pid = add_scan(synth, f"geo_{n}_{label}", seed=1000 + n)
        write_phase2(synth, pid, frame, crops=crops, cache=cache, bad_regions=bad,
                     seed=2000 + n)
        ids[label] = pid
    pdf = add_pdf(synth, "geo_batch", 3)
    return Geo(synth=synth, ids=ids, pdf=pdf)


@pytest.fixture
def geo(tmp_path: Path) -> Geo:
    return build_geo(tmp_path / "ws")
