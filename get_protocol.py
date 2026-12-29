"""Fetches the tracker protocol library, pyvut, from its author's GitHub page and
applies this app's changes to it (protocol_changes.json).

pyvut has no licence file, so it is not part of this repository. Only the exact
version this app was made with is accepted: every file is checked first."""

import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    plan = json.loads((HERE / "protocol_changes.json").read_text(encoding="utf-8"))
    base = plan["source"].replace("https://github.com/", "https://raw.githubusercontent.com/")
    part, done = HERE / "pyvut.part", HERE / "pyvut"
    if done.is_dir():
        return 0
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    for name, wanted in plan["files"].items():
        with urllib.request.urlopen(f"{base}/{plan['commit']}/pyvut/{name}", timeout=30) as r:
            data = r.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != wanted:
            print(f"[!] {name} is not the file this app was made with. Nothing was installed.")
            return 1
        text, change = data.decode("utf-8"), plan["changes"].get(name)
        if isinstance(change, dict):
            text = json.dumps({**json.loads(text), **change["whole"]}, indent=2) + "\n"
        elif change:
            lines = text.splitlines(True)
            for first, last, new in reversed(change):
                lines[first:last] = [new]
            text = "".join(lines)
        (part / name).write_text(text, encoding="utf-8", newline="\n")
    shutil.copy2(HERE / "hid_link.py", part / "_hid.py")
    shutil.copy2(HERE / "hub_way.py", part / "hub_way.py")
    part.rename(done)
    print("Tracker protocol installed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as exc:
        print(f"[!] Could not fetch the tracker protocol ({exc}). Check your internet connection and try again.")
        sys.exit(1)
