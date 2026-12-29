"""Hand trackers: ContactGlove follows the tracker, a controller gets its
tracking from the tracker, and switching back restores the old setup."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openvr  # noqa: E402
import utk_bridge as ub  # noqa: E402

GLOVE_L = "contactglove_tracker_0001_LEFT"
GLOVE_R = "contactglove_tracker_0001_RIGHT"


class FakeSettings:
    def __init__(self, data):
        self.data = data

    def getString(self, section, key):
        if key not in self.data.get(section, {}):
            raise KeyError(key)
        return self.data[section][key]

    def setString(self, section, key, value):
        self.data.setdefault(section, {})[key] = value

    def removeKeyInSection(self, section, key):
        self.data.get(section, {}).pop(key, None)


def test_sync(tmp_path, monkeypatch):
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    data = {"driver_diver-x_settings": {GLOVE_L: "CTRL-PIMAX-L", GLOVE_R: "CTRL-PIMAX-R"}}
    f = tmp_path / "steamvr.vrsettings"
    f.write_text(json.dumps(data))
    monkeypatch.setattr(ub, "steamvr_settings_file", lambda: f)
    fake = FakeSettings(data)
    monkeypatch.setattr(openvr, "VRSettings", lambda: fake)

    cfg = {"trackers": {"SN1": 20, "SN2": 21},
           "roles": {"SN1": "hand:left", "SN2": "hand:right"},
           "hand_use": {"SN1": "glove", "SN2": "controller"}}
    changed = ub.sync_hand_settings(cfg)
    print(changed)
    gl = data["driver_diver-x_settings"]
    assert gl[GLOVE_L] == "VMT_20" and gl[GLOVE_R] == "CTRL-PIMAX-R"
    assert data["TrackingOverrides"] == {"/devices/vmt/VMT_21": "/user/hand/right"}
    assert ub.sync_hand_settings(cfg) == []  # nothing left to change

    cfg["hand_use"] = {"SN1": "tracker", "SN2": "tracker"}
    ub.sync_hand_settings(cfg)
    assert gl[GLOVE_L] == "CTRL-PIMAX-L"  # glove back on the Pimax controller
    assert data["TrackingOverrides"] == {}
