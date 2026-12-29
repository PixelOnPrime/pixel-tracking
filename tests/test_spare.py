"""The spare tracker takes the place of the one it was swapped for."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub  # noqa: E402


def test_spare_takes_over_and_gives_back(monkeypatch):
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "vmt_device_type": 7, "vmt_first_index": 20,
           "trackers": {"S": 20, "L": 21, "R": 22, "a:b#1": 23}, "names": {"S": "Spare tracker", "L": "Left tracker", "R": "Right tracker"}}
    clock = [1000.0]
    monkeypatch.setattr(ub.time, "time", lambda: clock[0])
    said, out = [], []
    monkeypatch.setattr(ub, "log", said.append)
    snd = ub.VmtSender(cfg)
    snd.client = SimpleNamespace(send_message=lambda path, a: out.append((a[0], a[1])))
    latest = {}

    def run(seconds, *on):
        out.clear()
        for _ in range(int(seconds * 10)):
            clock[0] += 0.1
            for k in on:
                s = latest[k] = ub.PoseSample(k, 0, 2, np.zeros(3), np.array([1.0, 0, 0, 0]), clock[0])
                snd._emit(s, np.zeros(3), np.array([0, 0, 0, 1.0]))
            snd.disable_stale(latest)
        return {i for i, kind in out if kind}, {i for i, kind in out if not kind}

    assert run(20, "L", "R", "S") == ({20, 21, 22}, set())  # all on: nothing special
    assert said == []
    shown, hidden = run(30, "L", "S")  # right one empty
    assert out[-1][0] == 22 and 22 not in hidden and snd.stands_for == "R"
    run(5, "L", "R", "S")  # charged again
    assert snd.stands_for is None and said == ["Spare tracker now takes the place of Right tracker.", "Right tracker is back."]
    run(12, "L", "S")
    assert 22 in run(15, "L")[1]  # the spare off too: hidden


def test_nobody_to_stand_in_for_when_both_are_off(monkeypatch):
    cfg = {"osc_host": "127.0.0.1", "osc_port": 9, "trackers": {"S": 20, "L": 21, "R": 22},
           "names": {"S": "Spare tracker", "L": "Left tracker", "R": "Right tracker"}}
    snd = ub.VmtSender(cfg)
    s = SimpleNamespace(key="S")
    monkeypatch.setattr(ub, "log", lambda *_: None)
    snd.born -= 60
    assert snd._stand_in(s) is None
    snd.heard["L"] = ub.time.time()
    assert snd._stand_in(s) == "R"  # started with only the left one on
