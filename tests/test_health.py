"""health.log: written line by line, never in the way; and a restart leaves running trackers alone."""
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import health  # noqa: E402
from pyvut import tracker_core as tc  # noqa: E402


def test_lines_and_a_full_card(tmp_path, monkeypatch):
    h = health.Health(tmp_path, lambda: "app held up 12 ms")
    answer = "11800, 11943, 99, 71, 210.5\n"
    monkeypatch.setattr(health, "graphics", lambda run=lambda *a, **k: NS(stdout=answer), g=health.graphics: g(run))
    monkeypatch.setattr(health, "memory", lambda: (93, 2.1, 0.4))
    h.write(h.line())
    text = h.path.read_text()
    assert h.tight and "FULL" in text and "memory 93%" in text and "app held up 12 ms" in text
    monkeypatch.setattr(health, "graphics", lambda: None)  # another make of card
    assert "graphics" not in h.line() and not h.tight
    h.MAX_BYTES = 10
    h.write("new")
    assert (tmp_path / "health_before.log").exists() and h.path.read_text().endswith("new\n")


def test_no_tool_no_error():
    def missing(*a, **k):
        raise FileNotFoundError

    assert health.graphics(missing) is None


def dongle(monkeypatch, now):
    monkeypatch.setattr(tc.time, "time", lambda: now[0])
    d = object.__new__(tc.DongleHID)
    d.pair_state, d.tracker_initialized, d.host_slots, d.current_host_id = [0] * 5, [False] * 5, set(), -1
    d.keep_rooms = False
    d.init_time, d.pose_at, d.opened_at, d.wifi_info = [0.0] * 5, [0.0] * 5, now[0], {"independent_maps": True, "country": "DE"}
    sent = []
    d.send_ack_to = lambda i, a: sent.append((i, a))
    d.handle_disconnected = lambda i: None
    return d, sent


def test_a_running_tracker_is_left_alone(monkeypatch):
    now = [1000.0]
    d, sent = dongle(monkeypatch, now)
    status = struct.pack("<BB", 0, 23) + b"\0" + struct.pack("<HLLLLL", 0, 0x320fa008, 0x320fa008, 0, 0, 0)
    d.parse_tracker_status(status)
    assert not sent  # nothing known yet: wait a moment
    now[0] += 0.5
    d.pose_at[0] = now[0]
    d.parse_tracker_status(status)
    assert sent == [(0, tc.ACK_DEVICE_SN)] and d.tracker_initialized[0] and 0 in d.host_slots
    now[0] += 4
    d.parse_tracker_status(status)
    assert d.tracker_initialized[1] and len([a for i, a in sent if i == 1]) > 3  # silent: the whole setup
    assert len([a for i, a in sent if i == 0]) == 1


def test_a_saved_room_is_not_thrown_away_on_connecting(monkeypatch):
    now = [1000.0]
    d, sent = dongle(monkeypatch, now)
    d.init_tracker(1, full=False)
    gentle = [a for _, a in sent]
    assert f"{tc.ACK_TRACKING_MODE}-1" not in gentle and not any(a.startswith(tc.ACK_NEW_ID) for a in gentle)
    assert gentle[-1] == f"{tc.ACK_TRACKING_MODE}{tc.TRACKING_MODE_SLAM_HOST}"
    sent.clear()
    d.init_tracker(1)  # silent: all of it
    assert f"{tc.ACK_TRACKING_MODE}-1" in [a for _, a in sent]


def test_pairs_only_when_nobody_runs(monkeypatch):
    now, sent = [1000.0], []
    d, _ = dongle(monkeypatch, now)
    d.send_cmd = lambda *a: sent.append(now[0]) or b""
    d.pair_after = 1002.0
    for n in range(300):
        now[0] += 0.1
        if now[0] < 1015:
            d.pose_at[1] = now[0]
        d.pair_if_alone()
    assert len(sent) == 1 and 1022 < sent[0] < 1026  # only once they are all off
