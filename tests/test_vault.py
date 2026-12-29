"""A copy of the room on the PC: fetched from a pretended tracker, whole and unchanged."""
import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vault  # noqa: E402


def room(folder, views=90):
    folder.mkdir()

    def db(name, *lines):
        con = sqlite3.connect(folder / name)
        for sql, rows in lines:
            con.execute(sql.split(";")[0])
            con.executemany(sql.split(";")[1], rows)
        con.commit()
        con.close()

    db("general.db", ("CREATE TABLE multimap_file(map_id);INSERT INTO multimap_file VALUES(?)", [(95,)]))
    db("map_95.db", ("CREATE TABLE Map_main(uuid_, create_sys_time_);INSERT INTO Map_main VALUES(?,?)", [(1234567890123456789, 5)]),
       ("CREATE TABLE KeyFrame_main(deviceId, mnId, mbBad);INSERT INTO KeyFrame_main VALUES(?,?,?)",
        [(0 if i < 70 else 3, i, int(i == 0)) for i in range(views)]),
       ("CREATE TABLE MapPoint_main(mbBad);INSERT INTO MapPoint_main VALUES(?)", [(0,)] * 800))
    db("kf_95.db", ("CREATE TABLE KeyFrame_pyramid(data);INSERT INTO KeyFrame_pyramid VALUES(?)", [(os.urandom(300_000),) for _ in range(20)]))
    (folder / "gravity_info").write_bytes(os.urandom(336))
    return folder


@pytest.fixture
def tracker(tmp_path):
    g = vault.Giver(room(tmp_path / "tracker"), ip="127.0.0.1", talk=0, files=0)
    yield g
    g.close()


def fetch(g, **more):
    return vault.Fetch("127.0.0.1", *g.ports, wait_s=2.0, **more)


def test_the_whole_room_arrives(tracker, tmp_path):
    about = fetch(tracker).run(tmp_path / "copy")
    assert about["room"] == 95 and about["id"] == 1234567890123456789
    assert (about["views"], about["added"], about["points"], about["pictures"]) == (89, 20, 800, 20)
    for name in ("general.db", "map_95.db", "kf_95.db", "gravity_info"):
        assert (tmp_path / "copy" / name).read_bytes() == (tmp_path / "tracker" / name).read_bytes()
    assert sorted(p.name for p in (tmp_path / "copy").iterdir()) == ["general.db", "gravity_info", "kf_95.db", "map_95.db", "room.json"]
    assert tracker.took["127.0.0.1"] == set(range(1, 9))


def test_a_copy_can_be_given_on(tracker, tmp_path):
    fetch(tracker).run(tmp_path / "copy")
    second = vault.Giver(tmp_path / "copy", ip="127.0.0.1", talk=0, files=0)
    assert fetch(second).run(tmp_path / "again")["points"] == 800
    second.close()


def test_a_damaged_part_leaves_nothing(tracker, tmp_path, monkeypatch):
    real = vault.mask
    monkeypatch.setattr(vault, "mask", lambda d, k: real(d, k)[:-1] + b"x" if len(d) > 100_000 else real(d, k))
    with pytest.raises(vault.Refused):
        fetch(tracker).run(tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_nobody_there(tmp_path):
    with pytest.raises(vault.Refused):
        vault.Fetch("127.0.0.1", 1, 2, wait_s=1.0).run(tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_only_those_allowed(tmp_path):
    g = vault.Giver(room(tmp_path / "tracker"), only={"10.0.0.1"}, ip="127.0.0.1", talk=0, files=0)
    with pytest.raises(vault.Refused):
        fetch(g).run(tmp_path / "copy")
    g.close()


def test_names_from_outside_never_leave_the_folder():
    for bad in ("../../evil.exe", "general.db.exe", "x/../config.json", "map_.db"):
        assert not vault.PARTS.search(bad.rsplit("/", 1)[-1])
    assert vault.PARTS.search("17_5_kf_95.db")[1] == "kf_95.db"


def test_only_the_newest_are_kept(tmp_path):
    for i in range(7):
        d = tmp_path / f"c{i}"
        d.mkdir()
        (d / "room.json").write_text("{}")
        os.utime(d, (i, i))
    (tmp_path / "mine").mkdir()
    vault.tidy(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c3", "c4", "c5", "c6", "mine"]


class Wifi:
    calls = []
    before, address, had = "home", None, True

    def has_address(self):
        return Wifi.had

    def need_address(self):
        self.calls.append(("yes?",))

    def __init__(self, works=True):
        self.works = works

    def join(self, ssid, key):
        self.calls.append(("join", ssid, key))
        if not self.works:
            raise RuntimeError("The PC didn't get into the tracker's Wi-Fi.")

    def back(self):
        self.calls.append(("back",))
        return True


def job(tmp_path, g, wifi, now):
    from types import SimpleNamespace as NS
    c = NS(current_host_id=0, host_ssid="old", host_passwd="", told=[])
    c.tell = lambda i, *t: (c.told.append((i, t)), t == ("FW2", "WH") and (setattr(c, "host_ssid", "net"), setattr(c, "host_passwd", "secretpw")))
    src = NS(comms=lambda: c, do=lambda f: f(c), battery={"A": 40, "B": 90},
             snapshot=lambda: {"A": NS(slot=0, t=now[0], status=2), "B": NS(slot=2, t=now[0], status=2), "C": NS(slot=3, t=now[0], status=2)})
    logs = []
    j = vault.Copy(src, lambda k: "Right" if k == "B" else "Left", logs.append, tmp_path / "room_copies", lambda k: k == "B", wifi,
                   lambda log, me: fetch(g, log=log, me=me))
    return j, c, logs


def run(j, now):
    import time
    end = time.time() + 20
    while j.active and time.time() < end:
        now[0] += 0.1
        j.tick(None, now[0])
        assert j.info(now[0])["message"]
        time.sleep(0.01)


def test_the_job_copies_and_goes_home(tracker, tmp_path):
    import time
    Wifi.calls.clear()
    now = [time.time()]
    j, c, logs = job(tmp_path, tracker, Wifi, now)
    run(j, now)
    assert j.phase == "done" and "89 views, 800 points" in j.message, logs
    assert Wifi.calls == [("join", "net", "secretpw"), ("back",)]
    assert c.told == [(2, ("FW2", "WH"))]  # only asked for its Wi-Fi; nothing that changes a tracker
    assert len(list((tmp_path / "room_copies").iterdir())) == 1 and "secretpw" not in str(logs)


def test_the_job_goes_home_when_it_fails(tracker, tmp_path):
    import time
    Wifi.calls.clear()
    now = [time.time()]
    j, c, logs = job(tmp_path, tracker, lambda: Wifi(False), now)
    run(j, now)
    assert j.phase == "failed" and Wifi.calls[-1] == ("back",) and not (tmp_path / "room_copies").exists()


def test_windows_structures_have_the_right_size():
    import ctypes

    import wifi_pc as w
    assert ctypes.sizeof(ctypes.c_wchar) != 2 or (ctypes.sizeof(w.Interface) == 532 and w.Interfaces.item.offset == 8 and w.Now.ssid.offset == 524)


def test_the_recording_goes_on_when_full(tmp_path, monkeypatch):
    import record
    r = record.Recorder(tmp_path)
    r.MAX_BYTES = 2000
    monkeypatch.setattr(r, "_row", lambda now, *a: {"t": now, "x": "y" * 200})
    for i in range(40):
        r.tick(1000.0 + i, [1], {}, {}, {}, dict)
    r._close()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["qr_record.jsonl", "qr_record_before.jsonl"] and '"t":1039' in (tmp_path / "qr_record.jsonl").read_text()


def test_waits_until_the_pc_has_an_address(tracker, tmp_path, monkeypatch):
    real, tries = vault.socket.create_connection, []

    def slow(where, timeout, source_address=None):
        tries.append(where)
        if len(tries) < 3:
            raise OSError(10051, "unreachable")
        return real(where, timeout)

    monkeypatch.setattr(vault.socket, "create_connection", slow)
    assert fetch(tracker).run(tmp_path / "copy")["points"] == 800


def test_asks_windows_for_an_address_once(tracker, tmp_path, monkeypatch):
    import time
    Wifi.calls.clear()
    monkeypatch.setattr(Wifi, "had", False)
    now = [time.time()]
    j, c, logs = job(tmp_path, tracker, Wifi, now)
    run(j, now)
    assert j.phase == "done" and [x[0] for x in Wifi.calls] == ["yes?", "join", "back"], logs


def test_uses_its_own_address(tracker, tmp_path):
    assert fetch(tracker, me="127.0.0.1").run(tmp_path / "copy")["points"] == 800


def test_takes_turns(tmp_path):
    for n, t in (("2026-01-02 120000 Right tracker", 50), ("2026-01-02 110000 Left tracker", 40)):
        (tmp_path / n).mkdir()
        (tmp_path / n / "room.json").write_text("{}")
        os.utime(tmp_path / n, (t, t))
    assert vault.last_copy(tmp_path, "Right tracker") == 50 and vault.last_copy(tmp_path, "Left tracker") == 40
    assert vault.last_copy(tmp_path, "Spare tracker") == 0 == vault.last_copy(tmp_path / "none", "x")
