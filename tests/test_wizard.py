"""Hand setup: the tracker you wave gets that hand, named after it."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utk_bridge as ub  # noqa: E402


def feed(engine, now, moving_key, keys):
    for k in keys:
        if k == moving_key:
            pos = np.array([0.3 * np.sin(6 * now), 1.0, 0.2 * np.cos(6 * now)])
        else:
            pos = np.array([0.5, 1.0, 0.0]) + 0.001 * np.random.default_rng(int(now * 1000)).normal(size=3)
        engine.history.add(ub.PoseSample(k, 0, 2, pos, np.array([1.0, 0, 0, 0]), now))


def test_hand_wizard(monkeypatch, tmp_path):
    monkeypatch.setattr(ub, "save_config", lambda cfg: None)
    monkeypatch.setattr(ub, "load_config", lambda: {**ub.DEFAULT_CONFIG, "voice": False})
    args = argparse.Namespace(verbose=False, simulate=True, cmd="app", autostarted=False)
    engine = ub.Engine(args, send=True)
    keys = ["SN-A", "SN-B"]
    engine.cfg["names"] = {"SN-A": "Tracker 1", "SN-B": "Tracker 2"}
    engine.request({"action": "hand_setup"})
    engine._do(engine.actions.pop())
    t0 = ub.time.time()
    for k in range(int(3 * 125)):          # wave tracker B: left hand
        now = t0 + k / 125
        feed(engine, now, "SN-B", keys)
        engine.wizard.tick(now)
    for k in range(int(3 * 125), int(6 * 125)):  # then tracker A: right hand
        now = t0 + k / 125
        feed(engine, now, "SN-A", keys)
        engine.wizard.tick(now)
    print(engine.cfg["roles"], engine.cfg["names"])
    assert engine.wizard.phase == "done"
    assert engine.cfg["roles"]["SN-B"] == "hand:left" and engine.cfg["roles"]["SN-A"] == "hand:right"
    assert engine.cfg["names"]["SN-B"] == "Left hand"
