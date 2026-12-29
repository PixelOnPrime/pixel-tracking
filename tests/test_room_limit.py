"""A spot of the room that was learned wrong may not throw the hand away."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utk_bridge as ub


def test_a_wrong_spot_moves_the_hand_a_little_at_most():
    src = Path(ub.__file__).read_text(encoding="utf-8")
    assert 0 < next(c.ROOM_MAX_M for c in vars(ub).values() if hasattr(c, "ROOM_MAX_M")) <= 0.05
    assert "self.ROOM_MAX_M / size" in src
