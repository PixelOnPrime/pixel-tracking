"""Old covers on the wall are not taken for a tracker."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import markers  # noqa: E402
import utk_bridge as u  # noqa: E402


def watch(monkeypatch, cfg):
    monkeypatch.setattr(markers, "MarkerCameras", lambda **k: NS(start=lambda: None))
    e = NS(auto=NS(markers=None, recorder=1), cfg=cfg, _watch_slimevr=lambda: None)
    u.Engine._watch_markers(e)
    assert e.auto.markers is not None
    got = set(markers.IGNORE)
    markers.IGNORE.clear()
    return got


def test_only_with_the_snug_covers(monkeypatch):
    assert watch(monkeypatch, {"cover_of": {"A": "marker8"}, "cover_fit": {"marker6": {}}}) == markers.OLD
    assert watch(monkeypatch, {}) == set()
    assert watch(monkeypatch, {"cover_of": {"A": "marker8", "B": "marker3"}}) == set()
