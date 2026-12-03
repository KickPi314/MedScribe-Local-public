"""Launch the terminal UI.

    python -m src.tui                      # pages from samples/
    python -m src.tui path/to/scans        # or any file(s)/directories
    python -m src.tui --theme dark
    python -m src.tui --demo               # demo pages; no scans or Ollama needed
    python -m src.tui --images halfcell    # slip images as half-blocks (or: off)

Keys are listed in the footer of every screen. The UI replays the extraction
cache and never refreshes it; see src/tui/__init__.py for the network posture.
Configuration errors are reported here, before the screen is taken over.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from ..extract.config import DEFAULT_EXTRACT_CONFIG_PATH
from ..preprocess.config import DEFAULT_CONFIG_PATH, ConfigError
from ..preprocess.pipeline import DEFAULT_DUMP_ROOT
from ..segment.config import DEFAULT_SEGMENT_CONFIG_PATH
from .workspace import (
    DEFAULT_EVAL_CONFIG_PATH,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUT_DIR,
    Workspace,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.tui",
        description="MedScribe Local terminal UI: input pages, per-page stage runs, "
        "both extraction passes region by region, and the eval tables. Replays the "
        "extraction cache; never refreshes it. Offline (an explicit, confirmed action "
        "is the only thing that can contact the local Ollama).",
    )
    p.add_argument("inputs", nargs="*",
                   help=f"PDF/image file(s) or directories (default: {DEFAULT_INPUT_DIR})")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                   help="Phase 1 preprocess config TOML")
    p.add_argument("--segment-config", default=str(DEFAULT_SEGMENT_CONFIG_PATH),
                   help="Phase 2 segmentation config TOML")
    p.add_argument("--extract-config", default=str(DEFAULT_EXTRACT_CONFIG_PATH),
                   help="extraction config TOML")
    p.add_argument("--set-extract", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override one EXTRACT config value (repeatable, TOML values), "
                   "exactly as python -m src.eval --set-extract; forwarded to the eval")
    p.add_argument("--eval-config", default=str(DEFAULT_EVAL_CONFIG_PATH),
                   help="eval config TOML (the TUI runs the eval against a cache-only copy)")
    p.add_argument("--dumps-root", default=str(DEFAULT_DUMP_ROOT),
                   help="where the preprocess stage writes per-page dumps")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                   help="where the TUI writes its eval metrics JSON and the cache-only "
                   "eval config (keep it under data/out/: the metrics hold ground truth)")
    p.add_argument("--theme", choices=["light", "dark"], default="light")
    p.add_argument("--images", choices=["auto", "halfcell", "off"], default="auto",
                   help="how the page screen draws slip images: auto asks the terminal "
                   "once at start-up and uses Sixel or the Kitty graphics protocol if "
                   "it has one, else a one-line note (o still opens the file); halfcell "
                   "never asks and draws coarse coloured half-blocks; off shows the "
                   "file path only (default: auto)")
    p.add_argument("--demo", action="store_true",
                   help="show the UI on a demo workspace (two real slips with their "
                   "identifiers blacked out, shared with consent, then made-up pages, "
                   "crops, cached replies and fixtures) built in a new temporary "
                   "directory and removed on exit; needs no scans, templates or Ollama, and writes "
                   "nothing in the repo. Segmentation and inference are off. Takes no "
                   "inputs and ignores the path options above")
    return p


def run_demo(theme: str, images: str = "auto") -> int:
    """``--demo``: build the synthetic workspace in a fresh temp dir, run the
    UI on it, and remove the directory when the UI exits."""
    from .demo import build_demo

    with tempfile.TemporaryDirectory(prefix="medscribe-demo-",
                                     ignore_cleanup_errors=True) as tmp:
        try:
            ws = build_demo(Path(tmp)).ws
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
        try:
            from .app import MedScribeTUI
        except ImportError as exc:  # pragma: no cover - depends on the environment
            print(f"cannot start the TUI ({exc}). Install the dependencies with:\n"
                  f"  .venv/Scripts/python.exe -m pip install -r requirements.txt",
                  file=sys.stderr)
            return 2
        from .images import init_images

        # Asks the terminal what it can draw; must run before Textual starts.
        MedScribeTUI(ws, theme=theme, demo=True, images=init_images(images)).run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.inputs or args.set_extract:
            parser.error("--demo builds its own demo workspace; it takes no "
                         "inputs and no --set-extract")
        return run_demo(args.theme, args.images)
    try:
        ws = Workspace(
            inputs=[Path(i) for i in args.inputs] or [DEFAULT_INPUT_DIR],
            preprocess_config_path=Path(args.config),
            segment_config_path=Path(args.segment_config),
            extract_config_path=Path(args.extract_config),
            extract_overrides=list(args.set_extract),
            eval_config_path=Path(args.eval_config),
            dumps_root=Path(args.dumps_root),
            out_dir=Path(args.out_dir),
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        from .app import MedScribeTUI
    except ImportError as exc:  # pragma: no cover - depends on the environment
        print(f"cannot start the TUI ({exc}). Install the dependencies with:\n"
              f"  .venv/Scripts/python.exe -m pip install -r requirements.txt",
              file=sys.stderr)
        return 2
    from .images import init_images

    # Asks the terminal what it can draw; must run before Textual starts.
    MedScribeTUI(ws, theme=args.theme, images=init_images(args.images)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
