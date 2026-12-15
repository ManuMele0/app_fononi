import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics.selfcheck import environment_report  # noqa: E402


def test_environment_report_ok():
    ok, lines = environment_report()
    assert ok, lines
    assert any(l.startswith("numpy") for l in lines)
