"""The app restarts while the trackers stay on: each one keeps its own name."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub  # noqa: E402

MAC4 = bytes([0x23, 0x34, 0x31, 0x27, 0x6C, 0x66])
POSE = {"mac": MAC4, "tracking_status": 2, "position": [0, 0, 0], "rotation": [1, 0, 0, 0]}


def source(monkeypatch, last, serials=None):
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    src = ub.TrackerSource()
    src.group = SimpleNamespace(comms=SimpleNamespace(
        tracker_serial=serials or [None] * 5, map_id=[None] * 5, pair_state=[0] * 5,
        tracker_initialized=[False] * 5, init_time=[0.0] * 5))
    src.recall(last, clock[0])
    return src, clock


def test_same_name_right_after_a_restart(monkeypatch):
    src, clock = source(monkeypatch, {"4": ["SN-B", 900.0]})
    src._on_sample(POSE)
    assert list(src.latest) == ["SN-B"]
    # its own answer always wins
    src.group.comms.tracker_serial[4] = "SN-C"
    clock[0] += 1
    src._on_sample(POSE)
    assert "SN-C" in src.latest


def test_not_when_it_could_be_another_one(monkeypatch):
    for last, wait, serials in (({"4": ["SN-B", 100.0]}, 1, None),  # too long ago
                                ({"4": ["SN-B", 900.0]}, 60, None),  # it was switched on later
                                ({"4": ["SN-B", 900.0]}, 1, ["SN-B", None, None, None, None]),  # on another slot now
                                ({"4": ["SN-B"], "x": 3}, 1, None)):  # damaged config
        src, clock = source(monkeypatch, last, serials)
        clock[0] += wait
        src._on_sample(POSE)
        assert not src.latest


def test_forgotten_once_it_went_away(monkeypatch):
    src, clock = source(monkeypatch, {"4": ["SN-B", 900.0]})
    src._on_sample(POSE)
    clock[0] += 30
    src.latest.clear()
    src._on_sample(POSE)
    assert not src.latest


def test_one_that_was_already_on_is_asked(monkeypatch):
    src, clock = source(monkeypatch, {})
    sent = []
    src.send_ack = lambda slot, ack, delay=0.0: sent.append((slot, ack))
    cfg = {}
    care = ub.Caretaker(src, cfg, None)
    src._on_sample(POSE)
    care.tick(clock[0])
    assert sent == [(4, "ADS")]
    src.group.comms.tracker_serial[4] = "SN-B"
    clock[0] += 1
    src._on_sample(POSE)
    care.tick(clock[0])
    assert cfg["last_slots"] == {"4": ["SN-B", 1001]}
