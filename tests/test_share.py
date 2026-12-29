"""One room for all: linked first, one tracker carried around, the others fetch its map."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import share  # noqa: E402
import sweep  # noqa: E402
from pyvut import hub_way  # noqa: E402


landed = []


class Trackers(hub_way.HubWay):
    """The dongle, and trackers that behave as in the recordings."""

    def __init__(self, clock, shares=True):
        self.clock, self.shares, self.log, self.later = clock, shares, [], []
        self.wifi_info = {"country": "DE"}
        self.current_host_id, self.host_slots, self.host_ssid, self.host_passwd, self.host_freq = -1, set(), "", "", ""
        self.tracker_serial = ["FA0", "FA1", "FA2", None, None]
        self.pose_at, self.init_time = [clock[0]] * 3 + [0, 0], [0.0] * 5
        self.tracker_initialized, self.connected_to_host, self.has_host_map = [False] * 5, [False] * 5, [False] * 5
        self.mode, self.map = [21] * 5, [self.states] * 5
        self.begin_hub_way()

    deaf, states = False, "MAP_REUSE_OK"

    def send_ack_to(self, i, text):
        self.log.append((i, text))
        at = self.clock[0]
        if text.startswith("ATM"):
            self.mode[i] = int(text[3:])
            if text == "ATM21":
                self.deaf = False
                self.later += [(at + 4.9, i, "WE")]
            elif text == "ATM11":
                self.map[i] = "MAP_NOT_CHECKED"
                self.later += [(at + 0.35, i, "WS")]
                if self.shares and self.map[self.current_host_id] == self.states:
                    self.later += [(at + 20, i, "P61:3,1")]
            else:
                self.map[i] = "MAP_REBUILT"
        elif text == "WH" and not self.deaf:
            self.later += [(at + 0.3, i, "WHtracker-net-1,secretpw,5240")]
        elif text == "FW1":
            assert any(j == i and t.startswith("Wp") for j, t in self.log)
            self.later += [(at + 0.7, i, "WC1")]
        elif text == "ALE":
            self.map[i] = "MAP_EXIST"
            if self.shares:
                for j in range(3):
                    if self.mode[j] == 11 and self.connected_to_host[j]:
                        self.later += [(at + 18, j, "P61:3,1")]

    def step(self):
        for at, i, text in [x for x in self.later if x[0] <= self.clock[0]]:
            self.later.remove((at, i, text))
            if text.startswith("WC"):
                self.connected_to_host[i] = text == "WC1"
            elif text == "P61:3,1":  # (the map is there, without a word about it)
                self.map[i] = "MAP_REUSE_OK"
            else:
                self.heard(i, text)


def run(monkeypatch, shares=True, walk=True, knew=lambda k: False):
    clock, logs, kept, done = [1000.0], [], [], []
    landed.clear()
    for m in (share, sweep, hub_way):
        monkeypatch.setattr(m.time, "time", lambda: clock[0])
    c = Trackers(clock, shares)

    def snapshot():
        t = clock[0] - 1000
        a = t * 0.3
        out = {}
        for i in range(3):
            moving = c.mode[i] != 11 or c.map[i] == "MAP_REUSE_OK"
            out[f"FA{i}"] = NS(slot=i, t=clock[0], status=2 if moving else 3, quat_wxyz=np.array([np.cos(a / 2), 0, np.sin(a / 2), 0]),
                               position=np.array([1.5 * np.sin(t / 9), 1.0, 1.5 * np.cos(t / 7)]))
        return out

    queue = []
    src = NS(comms=lambda: c, do=lambda f: f(c), battery={"FA0": 36, "FA1": 88, "FA2": 60}, map_state=lambda i: c.map[i], snapshot=snapshot,
             send_ack=lambda i, a, delay=0.0: queue.append((clock[0] + delay, i, a)))
    job = share.OneRoom(src, lambda k: k, logs.append, None, kept.append, done.append, walk=walk)
    job.knew = knew
    job.landed = lambda k, h: landed.append((k, h))
    while job.active and clock[0] < 2000:
        clock[0] += 0.05
        c.pose_at = [clock[0]] * 3 + [0, 0]
        for q in [q for q in queue if q[0] <= clock[0]]:
            queue.remove(q)
            c.send_ack_to(q[1], q[2])
        c.step()
        job.tick(None, clock[0])
        assert job.info(clock[0])["kind"] == "sweep"
    return job, c, logs, kept, done


def test_everybody_gets_the_room_of_one(monkeypatch):
    job, c, logs, kept, done = run(monkeypatch)
    assert job.phase == "done" and done == [["FA0", "FA1", "FA2"]] and c.one_room, logs
    assert sorted(landed) == [("FA0", "FA1"), ("FA2", "FA1")]
    assert job.host == 1 and [i for i, t in c.log if t == "ATM20"] == [1]  # the fullest one is carried around
    told = [t for i, t in c.log if i == 0]
    assert told[-1] == "FW1" and "ATM11" in told and "Wstracker-" in told and "Wtnet-1" in told
    marks = [t for i, t in c.log if t.startswith("pMS") or t == "ALE"]
    assert marks == ["pMS_SC", "pMS_ILA", "pMS_IHA", "pMS_ES", "ALE"], marks
    assert not any(t in ("ATM-1", "FW0", "P64:3") for _, t in c.log)


def test_a_room_that_is_there_is_just_given_away(monkeypatch):
    job, c, logs, kept, done = run(monkeypatch, walk=False)
    assert job.phase == "done" and done == [["FA0", "FA1", "FA2"]], logs
    assert not any(t in ("ATM20", "ALE", "P64:3") for _, t in c.log)
    assert not [t for i, t in c.log if i == job.host and t.startswith("ATM")]  # it is not interrupted


def test_one_that_does_not_answer_is_started_again(monkeypatch):
    monkeypatch.setattr(Trackers, "deaf", True)  # tells its Wi-Fi only after it was started
    job, c, logs, kept, done = run(monkeypatch, walk=False)
    assert job.phase == "done" and done == [["FA0", "FA1", "FA2"]], logs
    assert [t for i, t in c.log if i == job.host and t.startswith("ATM")] == ["ATM21"]


def test_no_map_state_after_a_restart(monkeypatch):
    monkeypatch.setattr(Trackers, "states", "MAP_NOT_CHECKED")
    job, c, logs, kept, done = run(monkeypatch, walk=False, knew=lambda k: k == "FA2")
    assert job.phase == "done" and job.host == 2, logs
    job, c, logs, kept, done = run(monkeypatch, walk=False)
    assert job.phase == "failed" and not c.log and not c.one_room  # nobody was touched


def test_without_sharing_they_keep_their_own(monkeypatch):
    job, c, logs, kept, done = run(monkeypatch, shares=False)
    assert job.phase == "done" and not c.one_room and done == [[]] and kept == ["FA1"]
    assert c.mode == [21, 20, 21, 21, 21]


def test_one_switched_on_later_joins(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(hub_way.time, "time", lambda: clock[0])
    c = Trackers(clock)
    c.one_room, c.has_room = True, {"FA0"}
    c.start_tracker(0)
    assert c.mode[0] == 21 and c.current_host_id == 0
    c.due[2] = clock[0] + 2
    c.heard(2, "NAZZ")
    assert c.mode[2] == 11 and not c.due
    for _ in range(200):
        clock[0] += 0.05
        c.pose_at[0] = clock[0]
        c.step()
    assert c.connected_to_host[2]
    # the one with the room is off: another one that has it takes over, without a new room
    c.pose_at[0], c.current_host_id, c.has_room = 0.0, -1, {"FA0", "FA2"}
    c.pose_at[2] = clock[0]
    c.start_tracker(1)
    assert c.mode[2] == 21 and c.mode[1] == 11 and "ATM20" not in [t for _, t in c.log]


def test_nothing_secret_in_the_log(tmp_path):
    log = share.LinkLog(tmp_path / "link.log")
    for text in ("Wpsecretpw", "WHnet,secretpw,5240", "ATM21", "ATM21"):
        log.note("to", 1, text)
    text = (tmp_path / "link.log").read_text()
    assert "secret" not in text and "net" not in text and text.count("ATM21") == 1


def test_the_dongles_places(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(hub_way.time, "time", lambda: clock[0])
    c = Trackers(clock)
    words = np.array([0x320fa008, 0x0a0fa005 & ~0x08000000, 0x03000005, 0x01000003, 0x01000003], dtype="<u4").tobytes()
    c.device_hid1 = NS(send_feature_report=lambda b: None, get_feature_report=lambda *a: bytes([0, 0x1E]) + bytes(7) + words + bytes(35))
    sent = []
    c.send_cmd = lambda cmd, data: sent.append((cmd, list(data)))
    c.tend()
    assert sent == [(0x1D, [2, 1, 0, 1, 1, 0, 0]), (0x1D, [0, 1, 0, 0, 0, 1, 1])]  # the running one is left alone
    c.heard(0, "APF")
    assert sent[-1] == (0x1D, [2, 1, 1, 0, 0, 0, 0])
    c.tend()
    assert len(sent) == 3


def later(monkeypatch, one_room=("FA0",)):
    clock = [1000.0]
    monkeypatch.setattr(hub_way.time, "time", lambda: clock[0])
    c = Trackers(clock)
    c.pose_at = [0.0] * 5
    c.look = lambda: None
    c.one_room, c.has_room = True, set(one_room)

    def go(seconds, on):
        for _ in range(int(seconds * 20)):
            clock[0] += 0.05
            for i in on:
                c.pose_at[i] = clock[0]
            c.step()
            c.tend()
    return c, go, clock


def test_the_spare_alone_first_then_the_others(monkeypatch):
    c, go, _ = later(monkeypatch)
    c.start_tracker(2)
    go(30, [2])
    assert c.mode[2] == 21  # nobody there to get it from
    c.start_tracker(0)
    go(40, [0, 2])
    assert c.mode[0] == 21 and c.mode[2] == 11 and c.connected_to_host[2]
    assert [t for i, t in c.log if i == 2].count("ATM11") == 1


def test_after_a_restart_the_open_wifi_is_found(monkeypatch):
    c, go, _ = later(monkeypatch, ("FA0", "FA1"))
    c.host_slots, c.current_host_id = {0, 1}, 0  # both were running already; it is 1 whose Wi-Fi is open
    monkeypatch.setattr(Trackers, "deaf", False)
    plain = c.send_ack_to
    c.send_ack_to = lambda i, t: plain(i, t) if (i, t) != (0, "WH") else None
    c.pose_at[0] = c.pose_at[1] = 1000.0
    c.start_tracker(2)
    go(15, [0, 1, 2])
    assert c.mode[2] == 11 and c.connected_to_host[2] and c.current_host_id == 1
    assert not [t for i, t in c.log if i in (0, 1) and t.startswith("ATM")]  # nobody was interrupted


def test_both_off_and_on_again_in_any_order(monkeypatch):
    for first, second in ((0, 1), (1, 0)):
        c, go, clock = later(monkeypatch, ("FA0", "FA1"))
        c.start_tracker(first)
        go(5, [first])
        c.start_tracker(second)
        go(30, [first, second])
        assert c.mode[first] == 21 and c.mode[second] == 11 and c.connected_to_host[second]
        go(60, [second])  # the one with the Wi-Fi goes off in the middle of the game: the other isn't touched
        n = len(c.log)
        go(60, [second])
        assert not [t for i, t in c.log[n:] if t.startswith("ATM")]
        c.start_tracker(first)  # and it comes back
        go(30, [first, second])
        assert not [t for _, t in c.log if t == "ATM20"]
        assert c.map[first] != "MAP_REBUILT" and c.map[second] != "MAP_REBUILT"
        assert sorted((c.mode[first], c.mode[second])) in ([11, 21], [21, 21])
        assert c.mode[second] == 11 and [t for i, t in c.log if i == second].count("ATM11") == 1


def test_one_lost_in_bed_is_left_alone(monkeypatch):
    c, go, _ = later(monkeypatch, ("FA0", "FA1"))
    c.start_tracker(0)
    go(3, [0])
    c.start_tracker(1)
    go(30, [0, 1])
    n = len(c.log)
    go(600, [0, 1])
    assert c.log[n:] == []  # nothing is sent that could disturb them


def test_gather_only_once_and_not_while_busy(monkeypatch):
    c, go, _ = later(monkeypatch)
    c.start_tracker(2)
    go(30, [2])
    c.busy = True
    c.start_tracker(0)
    go(60, [0, 2])
    assert c.mode[2] == 21
    c.busy = False
    go(60, [0, 2])
    assert [t for i, t in c.log if i == 2].count("ATM11") == 1


def test_seeing_too_little(monkeypatch):
    c, go, _ = later(monkeypatch)
    c.heard(1, "p94:0:1:\x02")
    assert c.sees == {1: False}
    c.heard(1, "p94:0:1:\x01")
    assert c.sees == {1: True}


def test_one_that_lost_the_room_gets_it_back(monkeypatch):
    c, go, _ = later(monkeypatch, ("FA0", "FA1"))
    c.start_tracker(0)
    go(3, [0])
    c.start_tracker(1)
    go(30, [0, 1])
    c.start_tracker(0, 21)
    go(5, [0, 1])
    c.map[0] = "MAP_NOTEXIST"
    other = c.somebody_with_the_room(0)
    assert other == 1
    c.host_slots.add(1)
    c.fetch_from(0, other)
    go(30, [0, 1])
    assert c.mode[0] == 11 and c.connected_to_host[0] and "ATM20" not in [t for _, t in c.log]


def test_turned_too_fast(monkeypatch):
    c, go, clock = later(monkeypatch)
    assert c.heard(1, "p94:0:2:\x00") and not c.fast
    c.heard(1, "p94:0:2:\x01")
    assert c.fast == {1: clock[0]}
