"""The app notices when the driver that shows the trackers in SteamVR isn't there."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tracker_look  # noqa: E402


def test_it_tells_whether_the_driver_is_installed(tmp_path):
    f = tmp_path / "openvrpaths.vrpath"
    assert not tracker_look.has_vmt(f)  # no SteamVR at all
    f.write_text(json.dumps({"external_drivers": None, "runtime": []}))
    assert not tracker_look.has_vmt(f)
    (tmp_path / "vmt/resources/rendermodels/vmt_rendermodel").mkdir(parents=True)
    f.write_text(json.dumps({"external_drivers": [str(tmp_path / "other"), str(tmp_path / "vmt")], "runtime": []}))
    assert tracker_look.has_vmt(f)
