"""Show the trackers in SteamVR with HTC's Ultimate Tracker model instead of
VMT's white block.

The model is HTC's and is not part of this app: it is taken from the VIVE Hub
installation on this PC, if there is one. VMT's own model is kept next to it
and comes back when the setting is turned off. SteamVR shows a change after it
has been restarted."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np

# From HTC's model to the point this app reports for a tracker (metres; same axes).
SHIFT = np.array([-0.0155, -0.00605, -0.014])
KEPT = "vmt_original"


def _driver_folders(paths_file: Optional[Path] = None) -> List[Path]:
    f = paths_file or Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    d = json.loads(f.read_text(encoding="utf-8-sig"))
    out = [Path(p) for p in d.get("external_drivers") or []]
    for r in d.get("runtime") or []:
        out += [p for p in (Path(r) / "drivers").glob("*") if p.is_dir()]
    return out


def has_vmt(paths_file: Optional[Path] = None) -> bool:
    """Is Virtual Motion Tracker installed in SteamVR?"""
    f = paths_file or Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    return f.is_file() and any((d / "resources" / "rendermodels" / "vmt_rendermodel").is_dir() for d in _driver_folders(f))


def _find(paths_file: Optional[Path] = None):
    """(VMT's model folder, HTC's model file) - None for what isn't there."""
    vmt = htc = None
    for d in _driver_folders(paths_file):
        a = d / "resources" / "rendermodels" / "vmt_rendermodel"
        b = d / "resources" / "rendermodels" / "vive_ultimate_tracker" / "Vive_Ultimate_Tracker.obj"
        vmt = a if vmt is None and (a / "vmt_rendermodel.obj").is_file() else vmt
        htc = b if htc is None and b.is_file() else htc
    return vmt, htc


def _moved(obj: str) -> str:
    out = []
    for line in obj.splitlines():
        p = line.split()
        if p and p[0] == "v":
            v = np.array([float(x) for x in p[1:4]]) + SHIFT
            line = "v " + " ".join(f"{x:.6f}" for x in v)
        elif p and p[0] == "mtllib":
            line = "mtllib vmt_rendermodel.mtl"
        out.append(line)
    return "\n".join(out) + "\n"


def _material(obj: str) -> str:
    """HTC's own material file names a different picture in some VIVE Hub
    versions, one that isn't there. So the app writes its own."""
    name = next((line.split(None, 1)[1].strip() for line in obj.splitlines() if line.startswith("usemtl ")), "tracker")
    return f"newmtl {name}\nKa 0.0 0.0 0.0\nKd 1.0 1.0 1.0\nKs 0.13 0.13 0.13\nNs 18.0\nd 1.0\nillum 2\nmap_Kd tracker_skin.png\n"


def show_as_ultimate_tracker(on: bool, paths_file: Optional[Path] = None) -> str:
    """Returns "changed", "same", "no vmt" or "no model"."""
    vmt, htc = _find(paths_file)
    if vmt is None:
        return "no vmt"
    kept = vmt.parent.parent / KEPT  # outside rendermodels, where SteamVR would list it
    if not on:
        if not (kept / "vmt_rendermodel.obj").is_file():
            return "same"
        for f in kept.iterdir():
            shutil.copy2(f, vmt / f.name)
        (vmt / "tracker_skin.png").unlink(missing_ok=True)
        shutil.rmtree(kept)
        return "changed"
    if htc is None:
        return "no model"
    new = _moved(htc.read_text(encoding="utf-8", errors="replace"))
    target, mtl, skin = vmt / "vmt_rendermodel.obj", vmt / "vmt_rendermodel.mtl", vmt / "tracker_skin.png"
    material = _material(new)
    picture = htc.with_name("Vive_Ultimate_Tracker_BaseColor.png")
    if not picture.is_file():
        return "no model"

    def reads(f: Path) -> str:
        return f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""

    if (kept / "vmt_rendermodel.obj").is_file() and reads(target) == new and reads(mtl) == material and \
            skin.is_file() and skin.stat().st_size == picture.stat().st_size:
        return "same"
    if not (kept / "vmt_rendermodel.obj").is_file():
        part = kept.with_name(KEPT + ".part")
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(vmt, part)
        part.rename(kept)  # only counts as kept once all of it is there
    (vmt / "Vive_Ultimate_Tracker_BaseColor.png").unlink(missing_ok=True)  # (left by version 1.10.0)
    shutil.copy2(picture, skin)
    mtl.write_text(material, encoding="utf-8", newline="\n")
    target.write_text(new, encoding="utf-8", newline="\n")
    return "changed"
