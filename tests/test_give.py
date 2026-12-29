"""Giving a room from the PC to a tracker: the whole round against a pretended one, and that it is off."""
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakeroom as fr  # noqa: E402
import give  # noqa: E402
import roomclean as rc  # noqa: E402
import vault  # noqa: E402
import wifi_pc  # noqa: E402
from pyvut import hub_way  # noqa: E402

BED, DESK = (5.2, 0.9, 0.7), (0.8, 4.0, 1.1)
SPARE, LEFT = "FA3", "FA1"


class Pretend(hub_way.HubWay):
    """Spare on a dongle: opens its Wi-Fi when asked, and fetches from whoever it is sent to."""

    def __init__(self, room, takes=True, joins=True, cut=False):
        self.room, self.takes, self.joins, self.cut = room, takes, joins, cut
        self.log, self.later, self.state = [], [], "MAP_REUSE_OK"
        self.tracker_serial, self.wifi_info = [None, None, SPARE, None, None], {"country": "DE"}
        self.tracker_initialized, self.init_time, self.pose_at = [True] * 5, [0.0] * 5, [0.0] * 5
        self.connected_to_host, self.has_host_map = [False] * 5, [False] * 5
        self.host_slots, self.current_host_id, self.host_ssid, self.host_passwd, self.host_freq = {2}, 2, "", "", ""
        self.mode, self.ports, self.net = 21, None, []
        self.begin_hub_way()

    def send_ack_to(self, i, t):
        self.log.append((i, t))
        if t == "WH":
            self.later.append("WHtrackernet,secretpw,5200")
        if t.startswith("ATM"):
            self.mode = int(t[3:])
            if self.mode == 11:
                self.state = "MAP_NOTEXIST"
                self.later.append("WS")
        if t[:2] in ("Ws", "Wt", "Wp", "Wf"):
            self.net.append(t)
        if t == "FW1" and self.joins:
            self.connected_to_host[i] = True
            threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        try:
            to = self.room.with_name("arrived")
            f = vault.Fetch("127.0.0.1", *self.ports, wait_s=3.0)
            if self.cut:
                real = f.one
                f.one = lambda n, d: (_ for _ in ()).throw(vault.Refused("gone")) if n == 7 else real(n, d)
            f.run(to)
            if self.takes:
                shutil.rmtree(self.room)
                to.rename(self.room)
                self.state = "MAP_REUSE_OK"
        except vault.Refused:
            pass

    def step(self):
        while self.later:
            self.heard(2, self.later.pop(0))


class Spot:
    all = []

    def __init__(self, fails=False):
        self.name, self.key, self.freq, self.fails, self.calls = "PixelTrk-abc123", "secretsecret", 5180, fails, []
        Spot.all.append(self)

    def open(self):
        self.calls.append("open")
        if self.fails:
            raise wifi_pc.NoWifi("Windows didn't get your permission. Nothing was changed.")

    def close(self):
        self.calls.append("close")


class Wifi:
    before, address = "home", None

    def has_address(self):
        return True

    def join(self, a, b):
        pass

    def back(self):
        return True


def run(tmp_path, kind="as it is", others=False, spot=Spot, names=None, copy_works=True, battery=80, **tracker):
    Spot.all.clear()
    home = tmp_path / "room_copies"
    own = fr.build(tmp_path / "in spare", seed=21, uuid=111)
    if not (home).exists():
        fr.build(home / "2026-01-02 120000 Right tracker", more=fr.stay(0, 9000, 600_000, BED, n=8))
        fr.build(home / "2026-01-02 121500 Left tracker", more=fr.stay(5, 9000, 900_000, DESK, n=8, seed=3), lost=fr.flight(5, 17000, 990_000, (3, 2.5, 1.0), n=30))
        rc.unchecked(home)
    c = Pretend(own, **tracker)
    names = names or {SPARE: "Spare tracker", LEFT: "Left tracker"}
    now, logs, servers = [time.time()], [], []

    def giver(folder):
        servers.append(vault.Giver(folder, ip="127.0.0.1", talk=0, files=0))
        c.ports = servers[-1].ports
        return servers[-1]

    def snapshot():
        out = {SPARE: NS(slot=2, t=now[0], status=2 if c.state == "MAP_REUSE_OK" else 3)}
        if others:
            out[LEFT] = NS(slot=0, t=now[0], status=2)
        return out

    src = NS(comms=lambda: c, do=lambda f: f(c), snapshot=snapshot, map_state=lambda i: c.state, battery={SPARE: battery})

    def fetch(log, me):
        if not copy_works:
            raise vault.Refused("The tracker can't be reached.")
        g = vault.Giver(c.room, ip="127.0.0.1", talk=0, files=0)
        servers.append(g)
        return vault.Fetch("127.0.0.1", *g.ports, wait_s=3.0)

    n = [0]

    def copy(key):
        n[0] += 1
        real = time.strftime
        j = vault.Copy(src, lambda k: names[k] + (" again" if n[0] > 1 else ""), logs.append, home, lambda k: True, Wifi, fetch, only=key)
        return j

    job = give.GiveTest(src, names.get, logs.append, None, home, kind, copy, spot, giver)
    end = time.time() + 60
    while job.active and time.time() < end:
        now[0] += 0.1
        c.pose_at[2] = now[0]
        c.step()
        job.tick(None, now[0])
        job.info(now[0])
        time.sleep(0.01)
    time.sleep(0.1)
    for g in servers:
        g.close()
    return job, c, logs, home


@pytest.mark.parametrize("kind", give.KINDS)
def test_the_whole_round(tmp_path, kind):
    job, c, logs, home = run(tmp_path, kind)
    assert job.phase == "done" and job.message.startswith("It works."), logs
    assert (job.own / "keep").exists() and rc.Room(job.own).about["id"] == 111  # its own room, kept as the way back
    given, now = rc.Room(job.room), rc.Room(c.room)
    assert now.about["id"] == given.about["id"] and set(now.views) == set(given.views) and rc.lost_views(now) == {}
    assert Spot.all[0].calls == ["open", "close"] and c.mine == {}
    # exactly the lines a tracker gets when it takes the room of another one; nobody else is spoken to
    assert {i for i, _ in c.log} == {2}
    told = [t for _, t in c.log]
    a = told.index("ATM11")
    assert told[a + 1:a + 9] == ["pAS_TS0", "WcDE", "Wf5180", "WsPixelTrk", "Wt-abc123", "Wpsecretsecret", "FW1", "ADS"] or \
        told[a + 1:a + 8] == ["pAS_TS0", "WcDE", "Wf5180", "WsPixelTrk", "Wt-abc123", "Wpsecretsecret", "FW1"], told
    assert told[-3:] == ["ATM21", "pAS_TS0", "WH"] or "ATM21" in told[a:]
    assert not any(t.startswith(("ATM20", "ATM51", "FW0", "P64", "WI")) for t in told)
    if kind == "merged":
        assert len(given.good) > 72


def test_nothing_happens_while_another_one_is_on(tmp_path):
    job, c, logs, home = run(tmp_path, others=True)
    assert job.phase == "failed" and c.log == [] and "Another tracker is on" in job.message and not Spot.all


def test_only_spare(tmp_path):
    job, c, logs, home = run(tmp_path, names={SPARE: "Right tracker"})
    assert job.phase == "failed" and c.log == []


def test_without_its_own_copy_nothing_is_changed(tmp_path):
    job, c, logs, home = run(tmp_path, copy_works=False)
    assert job.phase == "failed" and "Nothing was changed" in job.message and not Spot.all
    assert not any(t.startswith("ATM") for _, t in c.log)


def test_no_permission_no_change(tmp_path):
    job, c, logs, home = run(tmp_path, spot=lambda: Spot(True))
    assert job.phase == "failed" and "Nothing was changed" in job.message and not any(t.startswith("ATM") for _, t in c.log)
    assert Spot.all[0].calls == ["open", "close"]


@pytest.mark.parametrize("tracker", [{"joins": False}, {"cut": True}, {"takes": False}])
def test_when_it_does_not_take_it(tmp_path, monkeypatch, tracker):
    monkeypatch.setattr(give.GiveTest, "LONGEST", {k: 20.0 for k in give.GiveTest.LONGEST})
    job, c, logs, home = run(tmp_path, **tracker)
    assert job.phase == "failed" and give.WAY_BACK in job.message, logs
    assert [t for _, t in c.log if t.startswith("ATM")][-1] == "ATM21"  # everyday tracking again
    assert Spot.all[0].calls[-1] == "close" and c.mine == {} and (job.own / "keep").exists()


def test_a_low_battery_or_no_copy(tmp_path):
    assert "Charge" in run(tmp_path / "x", battery=12)[0].message
    (tmp_path / "y" / "room_copies").mkdir(parents=True)
    job, c, logs, home = run(tmp_path / "y")
    assert job.phase == "failed" and "no copy" in job.message and c.log == []


def test_the_way_back_survives_tidying(tmp_path):
    for i in range(7):
        d = fr.build(tmp_path / f"{i} x")
        __import__("os").utime(d, (i, i))
    (tmp_path / "0 x" / "keep").write_text("")
    __import__("os").utime(tmp_path / "0 x", (0, 0))
    vault.tidy(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0 x", "3 x", "4 x", "5 x", "6 x"]


def test_a_bad_copy_is_never_given(tmp_path):
    home = tmp_path / "h"
    fr.build(home / "1 Left tracker", lost=fr.flight(5, 17000, 990_000, (3, 2.5, 1.0), n=30))
    with pytest.raises(vault.Refused):
        give.choose(home, "as it is", "Spare tracker")
    with pytest.raises(vault.Refused):
        give.choose(home, "cleaned", "Spare tracker")
    fr.build(home / "2 Spare tracker")
    with pytest.raises(vault.Refused):  # not its own
        give.choose(home, "as it is", "Spare tracker")


@pytest.mark.parametrize("text, mhz", [("    Channel                : 44\n", 5220), ("    Kanal                  : 6\n    Name : Wi-Fi 6\n", 2437),
                                       ("    Canal                  : 153\n", 5765)])
def test_the_channel_in_any_language(text, mhz):
    assert wifi_pc.frequency(text) == mhz


@pytest.mark.parametrize("text", ["    Channel  : 100\n", "    Channel  : 52\n", "nothing"])
def test_a_channel_that_does_not_work_is_said_first(text):
    with pytest.raises(wifi_pc.NoWifi):
        wifi_pc.frequency(text)


def test_what_windows_is_asked_for():
    line = wifi_pc.spot_line(17)
    assert "'" not in line and '"' not in line and "localip=192.168.49.1" in line and "store=active" in line
    import inspect
    assert "secretsecret" not in line and "json.dumps" in inspect.getsource(wifi_pc.PcSpot._set)  # the password isn't on a command line


def test_it_is_switched_off(tmp_path, monkeypatch):
    import utk_bridge as ub
    said = []
    monkeypatch.setattr(ub, "log", said.append)
    e = ub.Engine.__new__(ub.Engine)
    e.cfg, e.job, e.source = {}, None, None
    for value in (None, "off", True, "yes"):
        e.cfg = {} if value is None else {"map_test": value}
        ub.Engine._do(e, {"action": "map_test"})
        assert e.job is None
    assert said == ["The map test is switched off."] * 4


def test_the_way_of_the_sweep_is_kept(tmp_path, monkeypatch):
    import json

    import utk_bridge as ub
    monkeypatch.setattr(ub, "HERE", tmp_path)
    monkeypatch.setattr(ub, "mark_dirty", lambda: None)
    e = ub.Engine.__new__(ub.Engine)
    e.cfg, e.voice = {"names": {SPARE: "Spare tracker"}}, NS(say=lambda *a, **k: None)
    e.job = NS(walk=NS(only=SPARE, path=[[1.0, 0, 1, 0, 0], [1.3, 0, 1, 0, 1]]))
    e._kept_room(LEFT)
    assert not (tmp_path / "sweep_path.json").exists()
    e._kept_room(SPARE)
    assert len(json.loads((tmp_path / "sweep_path.json").read_text())["path"]) == 2
