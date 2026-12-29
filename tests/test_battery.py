"""The trackers' battery: read from the byte it shares with the buttons."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub  # noqa: E402
from pyvut.tracker_core import ViveTrackerGroup  # noqa: E402


def feed(src, value, t0, seconds, key="SN-A"):
    for i in range(int(seconds * 10)):
        src._read_battery(key, value, t0 + i / 10)


def test_steady_value_is_shown_and_nonsense_is_not():
    src = ub.TrackerSource()
    feed(src, 80, 100, 3)
    assert not src.battery
    feed(src, 80, 103, 3)
    assert src.battery == {"SN-A": 80}
    feed(src, 79, 300, 6)
    assert src.battery == {"SN-A": 79}
    feed(src, 12, 310, 6)  # no battery falls like this
    assert not src.battery
    feed(src, 79, 330, 6)
    assert not src.battery
    feed(src, 0, 100, 10, "SN-B")
    feed(src, 127, 120, 10, "SN-B")
    assert not src.battery


def test_the_byte_is_split_right():
    g = ViveTrackerGroup.__new__(ViveTrackerGroup)
    for name in ("poses_recvd", "pose_quat", "pose_pos", "pose_time", "pose_tracking_status", "pose_btns", "last_pose_btns"):
        setattr(g, name, [0] * 5)
    got = []
    g._emit_pose_event = lambda **k: got.append(k["buttons"])
    pose = lambda b: bytes([0, b]) + np.zeros(3, np.float32).tobytes() + np.array([1, 0, 0, 0], np.float16).tobytes() + bytes(14) + b"\x02"
    for b in (0x80, 57, 0x81, 57, 0x80):  # a press in between
        g.parse_pose_data(None, bytes([0x23, 0x31, 1, 2, 3, 4]), pose(b))
    assert [b & 0x7F for b in got] == [0, 57, 57, 57, 57] and [bool(b & 0x100) for b in got] == [False, False, True, True, False]


def test_low_battery_is_said_once_per_step():
    said = []
    a = ub.Announcer({"names": {"SN-A": "Tracker 2"}}, SimpleNamespace(say=lambda text, **k: said.append(text)))
    for left in (60, 21, 20, 19, 15, 10, 9, 3):
        a.battery = {"SN-A": left}
        a._battery("SN-A", "Tracker 2")
    assert said == ["Tracker 2 battery is low. 20 percent.", "Tracker 2 battery is low. 10 percent."]
    a.battery = {"SN-A": 90}  # charged
    a._battery("SN-A", "Tracker 2")
    a.battery = {"SN-A": 8}
    a._battery("SN-A", "Tracker 2")
    assert said[-1] == "Tracker 2 battery is low. 8 percent." and len(said) == 3


def test_charging_is_seen_and_silences_the_warning(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    src, said = ub.TrackerSource(), []
    a = ub.Announcer({"names": {"SN-A": "Left tracker"}}, SimpleNamespace(say=lambda text, **k: said.append(text)))
    a.battery, a.power = src.battery, lambda k: src.power(k, clock[0])

    def go(seconds, value):
        for _ in range(int(seconds)):
            clock[0] += 1
            src._read_battery("SN-A", value, clock[0])
            a._battery("SN-A", "Left tracker")
    go(500, 38)
    go(500, 36)
    assert src.power("SN-A", clock[0]) is None and not said
    go(1000, 36)  # nothing lost for a quarter of an hour
    assert src.power("SN-A", clock[0]) == "holding" and said == ["Left tracker is on the cable. It holds its battery."]
    go(20, 34)
    assert src.power("SN-A", clock[0]) is None
    src.charging["SN-A"] = True
    go(20, 18)
    assert said[-1] == "Left tracker is charging." and len(said) == 2
