"""The desktop shortcut gets the app's new icon."""
import types

import utk_bridge as ub


def test_the_desktop_icon_follows_the_apps_icon(tmp_path, monkeypatch):
    (tmp_path / "ui").mkdir()
    ico = tmp_path / "ui" / "icon.ico"
    ico.write_bytes(b"one")
    ran = []
    monkeypatch.setattr(ub, "HERE", tmp_path)
    monkeypatch.setattr(ub, "gui_python", lambda: "py")
    monkeypatch.setattr(ub, "log", lambda *a: None)
    monkeypatch.setattr(ub.subprocess, "run", lambda c, **k: ran.append(c[-1]) or types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(ub.os, "name", "nt")
    cfg = {}
    ub.ensure_shortcuts(cfg)
    ub.ensure_shortcuts(cfg)
    assert len(ran) == 1 and "continue" not in ran[0]  # new: made in both places
    ico.write_bytes(b"two")
    ub.ensure_shortcuts(cfg)
    assert len(ran) == 2 and "continue" in ran[1]  # one that was thrown away stays away
    icons = [p.name for p in (tmp_path / "ui").glob("icon-*.ico")]
    assert len(icons) == 1 and icons[0] in ran[1] and icons[0] not in ran[0]
    ub.ensure_shortcuts({"shortcuts_made": ub.APP_NAME})  # from an earlier version
    assert icons[0] in ran[2]
