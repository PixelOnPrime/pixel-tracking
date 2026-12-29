"""The 3D model switch, and that only the app's own window can talk to the app."""
import http.client
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tracker_look
import utk_web

OBJ = "mtllib Vive_Ultimate_Tracker.mtl\nusemtl Skin:A\nv 0.010000 0.020000 0.030000\nvn 0 1 0\nf 1 1 1\n"


def _pc(tmp_path, hub=True):
    vmt, htc = tmp_path / "vmt", tmp_path / "htc"
    a = vmt / "resources/rendermodels/vmt_rendermodel"
    b = htc / "resources/rendermodels/vive_ultimate_tracker"
    a.mkdir(parents=True)
    (a / "vmt_rendermodel.obj").write_text("old")
    (a / "vmt_rendermodel.mtl").write_text("old mtl")
    if hub:
        b.mkdir(parents=True)
        (b / "Vive_Ultimate_Tracker.obj").write_text(OBJ)
        (b / "Vive_Ultimate_Tracker.mtl").write_text("newmtl x\nmap_Kd tracker.png\n")  # as in some VIVE Hub versions: not there
        (b / "Vive_Ultimate_Tracker_BaseColor.png").write_bytes(b"png")
    f = tmp_path / "openvrpaths.vrpath"
    f.write_text(json.dumps({"external_drivers": [str(htc), str(vmt)], "runtime": []}))
    return a, f


def test_model_is_swapped_and_comes_back(tmp_path):
    a, f = _pc(tmp_path)
    assert tracker_look.show_as_ultimate_tracker(True, f) == "changed"
    text = (a / "vmt_rendermodel.obj").read_text()
    assert "mtllib vmt_rendermodel.mtl" in text and "v -0.005500 0.013950 0.016000" in text and "vn 0 1 0" in text
    material = (a / "vmt_rendermodel.mtl").read_text()
    picture = material.split("map_Kd ")[1].strip()
    assert "newmtl Skin:A" in material and (a / picture).read_bytes() == b"png"
    assert tracker_look.show_as_ultimate_tracker(True, f) == "same"
    (a / "vmt_rendermodel.mtl").write_text("map_Kd tracker.png")  # what 1.10.0 left behind
    assert tracker_look.show_as_ultimate_tracker(True, f) == "changed"
    assert tracker_look.show_as_ultimate_tracker(False, f) == "changed"
    assert (a / "vmt_rendermodel.obj").read_text() == "old" and (a / "vmt_rendermodel.mtl").read_text() == "old mtl"
    assert tracker_look.show_as_ultimate_tracker(False, f) == "same"


def test_without_vive_hub_nothing_changes(tmp_path):
    a, f = _pc(tmp_path, hub=False)
    assert tracker_look.show_as_ultimate_tracker(True, f) == "no model"
    assert (a / "vmt_rendermodel.obj").read_text() == "old"


def test_only_the_own_window_can_talk_to_the_app(monkeypatch):
    got = []
    monkeypatch.setattr(utk_web, "PORT", 39586)
    srv = utk_web.start_server(SimpleNamespace(state=lambda: {"ok": 1}, request=got.append))
    try:
        def ask(method, path, headers, body=None):
            c = http.client.HTTPConnection("127.0.0.1", 39586, timeout=5)
            c.request(method, path, body, headers)
            return c.getresponse().status

        good, js = "127.0.0.1:39586", {"Content-Type": "application/json"}
        body = json.dumps({"action": "quit"})
        assert ask("GET", "/api/state", {"Host": good}) == 200
        c = http.client.HTTPConnection("127.0.0.1", 39586, timeout=5)
        c.request("GET", "/", None, {"Host": good})
        assert b"Made by Pixel" in c.getresponse().read() and utk_web.by_its_maker()
        assert ask("GET", "/api/state", {"Host": "evil.example:39586"}) == 403
        assert ask("GET", "/../utk_web.py", {"Host": good}) == 404
        assert ask("POST", "/api/action", {"Host": good, "Origin": "http://evil.example", **js}, body) == 403
        assert ask("POST", "/api/action", {"Host": good, "Content-Type": "text/plain"}, body) == 403
        assert not got
        assert ask("POST", "/api/action", {"Host": good, "Origin": f"http://{good}", **js}, body) == 200
        assert got == [{"action": "quit"}]
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_window_look_keeps_only_what_makes_sense():
    import utk_bridge as ub
    old = {"hue": 295, "back": "tinted", "size": "normal"}
    assert ub.clean_look({"hue": "215", "back": "black"}, old) == {"hue": 215, "back": "black", "size": "normal"}
    assert ub.clean_look({"hue": "x", "back": "<b>", "size": 9}, old) == old
    assert ub.clean_look({"hue": float("inf")}, None) == old


def test_a_thigh_counts_as_the_knee_unless_that_knee_has_its_own(monkeypatch):
    import sys, types
    import utk_bridge as ub
    said = {}

    class Settings:
        def setString(self, section, path, role): said[path] = role
        def removeKeyInSection(self, section, path): said[path] = None

    monkeypatch.setitem(sys.modules, "openvr", types.SimpleNamespace(VRSettings=Settings))
    cfg = {"trackers": {"a": 20, "b": 21}, "roles": {"a": "thigh:left", "b": "thigh:right"}}
    ub.apply_role(cfg, "a")
    assert said["/devices/vmt/VMT_20"] == "TrackerRole_LeftKnee"
    cfg["roles"]["b"] = "TrackerRole_LeftKnee"
    ub.apply_role(cfg, "a")
    assert said["/devices/vmt/VMT_20"] is None
