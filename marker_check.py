"""Can the headset's cameras see the hand marker, and how exact is it?
Writes numbers to marker_check.txt. Saves no pictures, changes nothing, and
the Pixel Tracking app can keep running."""

import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_S, ENOUGH_S = 180.0, 40.0  # stops 40 s after the marker was first seen


def beep(freq, ms):
    try:
        import winsound

        winsound.Beep(freq, ms)
    except Exception:
        pass


def steamvr():
    """SteamVR's devices, only to compare (the test works without)."""
    try:
        import openvr as ov

        vr = ov.init(ov.VRApplication_Background)
    except Exception as exc:
        return None, f"SteamVR not compared ({exc})"

    def read():
        out = {}
        poses = vr.getDeviceToAbsoluteTrackingPose(ov.TrackingUniverseRawAndUncalibrated, 0, ov.k_unMaxTrackedDeviceCount)
        for i, p in enumerate(poses):
            if p.bPoseIsValid and p.eTrackingResult == ov.TrackingResult_Running_OK:
                m = p.mDeviceToAbsoluteTracking
                out[i] = [round(m[r][c], 5) for r in range(3) for c in range(4)]
        return out

    names = {}
    for i in range(ov.k_unMaxTrackedDeviceCount):
        if vr.getTrackedDeviceClass(i) != ov.TrackedDeviceClass_Invalid:
            try:
                names[i] = vr.getStringTrackedDeviceProperty(i, ov.Prop_SerialNumber_String)
            except Exception:
                names[i] = "?"
    return read, names


def main() -> None:
    with open(HERE / "marker_check.txt", "w", encoding="utf-8", buffering=1) as out:
        def say(*a):
            print(*a, flush=True)
            print(*a, file=out)

        try:
            import numpy as np

            import markers
            from pimax_link import PimaxLink

            markers.cv2.setNumThreads(2)
            link = PimaxLink()
            infos = [link.camera_info(0), link.camera_info(1)]
        except Exception:
            say("could not start:", traceback.format_exc())
            return
        say("opencv", markers.cv2.__version__, "| Pimax", link.version(), "| cameras", link.camera_type())
        read, names = steamvr()
        say("SteamVR devices:", json.dumps(names))
        finder = markers.Finder(infos)
        finder.careful = True
        age, last_new = 0.0, time.time()
        say("\nHold the QR code in front of the headset and turn your hand slowly.\nA beep means the headset sees it.\n")
        t0, first, last_idx, frames, hits, sizes, aparts, last_seen, next_note = time.time(), None, None, 0, 0, [], [], False, 0.0
        rejected = 0
        while time.time() - t0 < MAX_S and (first is None or time.time() - first < ENOUGH_S):
            r, f = link.frame(markers.next_picture(last_idx, age))
            grey = link.grey(f) if r == 0 and f.idx != last_idx else None
            if grey is None:
                if time.time() - last_new > 0.5:
                    last_idx, age, last_new = None, 0.0, time.time()
                time.sleep(0.004)
                if read:
                    print(json.dumps({"t": round(time.time() - t0, 4), "vr": read()}), file=out)
                continue
            last_idx = f.idx
            age, last_new = min(max(link.time() - f.t, 0.0), 1.0), time.time()
            seen = finder.find(grey)
            work = time.time() - last_new
            frames += first is not None
            now = time.time()
            row = {"t": round(now - t0, 4), "age": round(age, 4), "work": round(work, 4),
                   "corners": [{i: np.round(px, 2).tolist() for i, px in c.items()} for c in finder.last],
                   "seen": [{"id": s.id, "pos": np.round(s.pos, 5).tolist(), "rot": np.round(s.rot, 5).ravel().tolist(),
                             "err": round(s.err_px, 3), "cams": s.cams, "sure": bool(s.sure), "px": round(s.size_px, 1),
                             "apart": None if s.apart_mm is None else round(s.apart_mm, 1)} for s in seen]}
            if read:
                row["vr"] = read()
            if seen or read:
                print(json.dumps(row), file=out)
            if seen:
                hits += 1
                if first is None:
                    first = now
                    frames = 1
                    say("FOUND the", ", ".join(markers.NAMES[s.id] for s in seen), "in the headset cameras.")
                if not last_seen:
                    beep(880, 90)
                sizes += [s.size_px for s in seen]
                aparts += [s.apart_mm for s in seen if s.apart_mm is not None]
            last_seen = bool(seen)
            if now >= next_note:
                next_note = now + 2.0
                if not seen:  # why not: dark, overexposed, or square shapes whose pattern can't be read?
                    big = markers.cv2.resize(grey, None, fx=2, fy=2, interpolation=markers.cv2.INTER_CUBIC)
                    rejected = len(finder.det.detectMarkers(big)[2])
                    print(json.dumps({"t": round(now - t0, 2), "squares": rejected,
                                      "light": np.percentile(grey, [1, 25, 50, 75, 99]).round().tolist()}), file=out)
                else:
                    s = seen[0]
                    print(f"  seeing it: {np.linalg.norm(s.pos) * 100:.0f} cm away, {s.cams} camera(s)", flush=True)
        if first is None:
            say(f"NOT FOUND in {MAX_S:.0f} seconds (square shapes in the last look: {rejected}).")
            beep(300, 600)
        else:
            say(f"RESULT: seen in {100 * hits / max(frames, 1):.0f}% of pictures, {np.median(sizes):.0f} pixels wide"
                + (f", both cameras agree within {np.median(aparts):.0f} mm" if aparts else ""))
            beep(660, 120), beep(880, 120), beep(1100, 200)
        try:
            link.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
