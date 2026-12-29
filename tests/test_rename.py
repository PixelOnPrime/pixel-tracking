"""Names given while the app was running are used at its next start."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub  # noqa: E402


def test_new_names_are_used_once_and_nothing_else_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(ub, "CONFIG_PATH", tmp_path / "config.json")
    (tmp_path / "config.json").write_text(json.dumps({"names": {"A": "Tracker 1", "B": "Tracker 2"}, "trackers": {"A": 20}}))
    (tmp_path / "rename.json").write_text(json.dumps({"A": "Spare tracker"}))
    cfg = ub.load_config()
    assert cfg["names"] == {"A": "Spare tracker", "B": "Tracker 2"} and cfg["trackers"] == {"A": 20}
    assert not (tmp_path / "rename.json").exists()
    assert ub.load_config()["names"]["A"] == "Spare tracker"
