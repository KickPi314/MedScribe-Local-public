"""A missing input folder gets a one-line error, not a traceback.

A fresh clone has no samples/, so this is the first thing a newcomer who
follows the README past setup runs into. Uses a folder under tmp_path that
doesn't exist, so no real samples/ is touched.
"""

from __future__ import annotations

import pytest

from src.eval import __main__ as eval_cli
from src.preprocess import __main__ as preprocess_cli
from src.preprocess.ingest import MissingInputError, discover_inputs
from src.segment import __main__ as segment_cli


def test_discover_inputs_raises_a_readable_error(tmp_path):
    missing = tmp_path / "samples"
    with pytest.raises(MissingInputError) as info:
        discover_inputs(missing)
    assert isinstance(info.value, FileNotFoundError)  # existing callers still catch it
    assert "src.tui --demo" in str(info.value)


@pytest.mark.parametrize("main, argv", [
    (eval_cli.main, ["init-fixtures"]),
    (preprocess_cli.main, ["run"]),
    (preprocess_cli.main, ["probe"]),
    (segment_cli.main, ["run"]),
    (segment_cli.main, ["make-templates"]),
])
def test_clis_report_a_missing_input_in_one_line(main, argv, tmp_path, capsys):
    missing = tmp_path / "samples"
    assert main([*argv, str(missing)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: input not found:")
    assert "Traceback" not in err
