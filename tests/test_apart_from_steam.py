"""Started by SteamVR, the app hands over to a copy of its own, so Steam
doesn't count it as a part of SteamVR."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub
import utk_web


def _app(monkeypatch, autostarted, apart, starts=True, comes_up=True):
    done, state = [], {"up": False}
    monkeypatch.setattr(ub.os, "name", "nt")
    monkeypatch.setattr(ub.time, "sleep", lambda s: None)
    monkeypatch.setattr(ub, "redirect_output_if_no_console", lambda: None)
    monkeypatch.setattr(ub, "remove_obsolete_files", lambda: None)
    monkeypatch.setattr(ub, "ensure_shortcuts", lambda cfg: None)
    monkeypatch.setattr(ub, "app_is_running", lambda: state["up"])
    monkeypatch.setattr(ub, "single_instance", lambda: object())
    monkeypatch.setattr(utk_web, "start_server", lambda e: NS(shutdown=lambda: None))
    monkeypatch.setattr(ub, "Engine", lambda args, send: NS(cfg={}, start=lambda: None, run=lambda: done.append("ran here")))

    def outside(arguments):
        done.append(arguments)
        state["up"] = starts and comes_up
        return starts

    monkeypatch.setattr(ub, "start_outside_steam", outside)
    ub.cmd_app(NS(autostarted=autostarted, apart=apart, no_window=True))
    return done


def test_hands_over_once(monkeypatch):
    assert _app(monkeypatch, True, False) == ["app --autostarted --no-window --apart"]


def test_copy_and_desktop_start_just_run(monkeypatch):
    assert _app(monkeypatch, True, True) == ["ran here"]
    assert _app(monkeypatch, False, False) == ["ran here"]


def test_carries_on_when_the_copy_does_not_start(monkeypatch):
    assert _app(monkeypatch, True, False, starts=False)[-1] == "ran here"
    assert _app(monkeypatch, True, False, comes_up=False)[-1] == "ran here"


def test_paths_with_quotes_stay_whole(monkeypatch):
    got = []
    monkeypatch.setattr(ub, "HERE", Path("/home/o'neil/My App"))
    assert ub.start_outside_steam("app --apart", run=lambda c, **k: got.append(c) or NS(returncode=0, stderr=b""))
    assert "'/home/o''neil/My App'" in got[0][-1] and '"/home/o\'\'neil/My App/utk_bridge.py" app --apart' in got[0][-1]
