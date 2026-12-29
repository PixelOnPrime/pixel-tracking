"""The tools for finding out what happened: summaries, marked moments, and the
SlimeVR plates being remembered until the next day."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import record  # noqa: E402
import session  # noqa: E402
import slimevr_link as sl  # noqa: E402


def test_summary(tmp_path):
    s = session.Session(tmp_path, "9.9", 1000.0)
    for k in range(1, 61):
        #        name, own place, cover seen, matched, off
        s.tick(1000.0 + k, [("Tracker 2", k != 30, k > 10, k > 12, 9 if k > 12 else None)], {"left thigh": (k > 50, 1)})
    s.mark("Tracker 2", 1040.0)
    s.close()
    d = json.loads((tmp_path / "sessions.jsonl").read_text())
    r = d["trackers"]["Tracker 2"]
    assert r["on_s"] == 60 and r["own_place_s"] == 59 and r["lost"] == 1 and r["cover_seen_s"] == 50
    assert r["lined_up_after_s"] == 2.0 and r["mm_usual"] == 9
    assert d["plates"]["left thigh"] == {"seen_s": 10, "set_straight": 1} and len(d["marks"]) == 1
    assert not (tmp_path / "session_now.json").exists()


def test_a_crash_loses_no_summary_and_an_empty_one_is_not_kept(tmp_path):
    s = session.Session(tmp_path, "9.9", 1000.0)
    for k in range(1, 40):
        s.tick(1000.0 + k, [("A", True, False, False, None)], {})
    session.Session(tmp_path, "9.9", 2000.0).close()  # (the first one never closed)
    assert len((tmp_path / "sessions.jsonl").read_text().splitlines()) == 1


def test_a_marked_moment_keeps_what_came_before(tmp_path):
    r = record.Recorder(tmp_path)
    tick = lambda t: r.tick(t, [], {}, {}, {}, dict)
    for k in range(600):
        tick(1000 + k * 0.1)
    assert not r.path.exists()  # nothing going on: nothing written
    r.mark(1060.0, "Tracker 2")
    for k in range(600, 1200):
        tick(1000 + k * 0.1)
    r._close()
    rows = [json.loads(x) for x in r.path.read_text().splitlines()]
    t = [x["t"] for x in rows if "t" in x]
    assert 1039 < t[0] < 1041 and 1089 < t[-1] < 1091 and t == sorted(t)
    assert [x["mark"] for x in rows if "mark" in x] == [[[1060.0, "Tracker 2"]]]


def test_plates_are_remembered_until_the_next_day():
    kept = {}
    link = type("L", (), {"resets": [], "turned": {}})()
    a = sl.Legs(link, lambda m: None, kept)
    way, fit = sl.about_up(20), sl.about_up(-50)
    a._found(a._leg(sl.LEFT_THIGH, 0), sl.LEFT_THIGH, (way, fit), "lined up")
    kept = json.loads(json.dumps(kept))
    leg = sl.Legs(link, lambda m: None, kept)._leg(sl.LEFT_THIGH, 0)
    assert leg.earlier and leg.sits is None and np.allclose(leg.old[1], fit)
    # damaged: as if there was nothing
    assert sl.Legs(link, print, {str(sl.LEFT_THIGH): [1, "x"]})._leg(sl.LEFT_THIGH, 0).old is None
