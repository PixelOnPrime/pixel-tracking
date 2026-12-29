"""The app's own voice: everything it can say was recorded, the rest goes to Windows."""

import ast
import io
import re
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utk_bridge as ub  # noqa: E402

pytestmark = pytest.mark.skipif(not (ub.Voice.PACK.exists() or ub.Voice.PARTS.exists()), reason="no voice pack here")
FILL = {"text": "is charging.", "name(only)": "Right tracker", "self.name(lost[0])": "Left tracker", "name": "Left tracker", "how": "headset", "left": "7", "side": "right", "state": "tracking",
        "side.capitalize()": "Right", "name_for(self.cfg, key)": "Spare tracker",
        "self.source.battery[key]": "55", "self.name(self.now[0])": "Tracker 2",
        "self.name(k)": "Spare tracker"}


def spoken(file):
    """The texts of all say() calls in a file, with something put in for the names."""
    def text(n):
        if isinstance(n, ast.Constant):
            return [n.value]
        if isinstance(n, ast.JoinedStr):
            return ["".join(FILL[ast.unparse(v.value)] if isinstance(v, ast.FormattedValue) else v.value for v in n.values)]
        if isinstance(n, ast.IfExp):
            return text(n.body) + text(n.orelse)
        if isinstance(n, ast.BinOp):
            return [a + b for a in text(n.left) for b in text(n.right)]
        return []
    for n in ast.walk(ast.parse((ROOT / file).read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("say", "_say", "_hint") and n.args:
            yield from text(n.args[1 if n.func.attr == "_hint" else 0])


def test_everything_the_app_says_was_recorded():
    v = ub.Voice(False)
    said = [t for f in ("utk_bridge.py", "finetune.py", "sweep.py", "share.py", "give.py") for t in spoken(f)] + [b[0] for b in ub.sweep.Sweep.BED] + list(ub.finetune.FineTuning.HINTS)
    assert len(said) > 25
    assert [t for t in said if v.recorded(t) is None] == []


def test_the_sound_is_a_whole_wav_and_unknown_names_go_to_windows():
    v = ub.Voice(False)
    one, two = v.recorded("Left tracker battery is low."), v.recorded("Left tracker battery is low. 6 percent.")
    with wave.open(io.BytesIO(two)) as w:
        assert w.getframerate() == 24000 and 1.5 < w.getnframes() / 24000 < 6
    assert len(two) > len(one)
    assert v.recorded("Bob connected.") is None
    assert ub.Voice(False, "Zira").recorded("Left tracker connected.") is None
