"""VIVE Ultimate Tracker -> SteamVR bridge (no VIVE Hub needed).

Reads tracker poses straight from the VIVE wireless dongle (via pyvut) and
feeds them to SteamVR through the VMT (Virtual Motion Tracker) driver.

What it does by itself
  * Knows each tracker by its serial number: same name ("Tracker 1"), same
    SteamVR slot and same calibration every session.
  * Calibrates a tracker on its own when you move it together with a
    controller (or with the headset) for a few seconds. Walking a few steps
    while doing it also fixes scale, which is what makes trackers drift when
    you move away from the spot where they were calibrated.
  * Restarts trackers that were already on when the bridge started, and
    rebuilds the map of a tracker that is stuck without position.
  * Starts together with SteamVR and stops when SteamVR closes.
  * Says what is going on out loud, so you hear it in the headset.

Commands
  python utk_bridge.py app              the app: trackers + window (what the shortcut runs)
  python utk_bridge.py run              same, with the status in the console instead
  python utk_bridge.py test             only show what the trackers report, send nothing
  python utk_bridge.py calibrate        calibrate once and save (SteamVR must be running)
  python utk_bridge.py list             show the dongle and SteamVR devices that were found
  python utk_bridge.py diag             write what SteamVR sees to diag.txt
  python utk_bridge.py autostart on|off start (or not) together with SteamVR

VIVE Hub must be closed while this runs: only one program can use the dongle.
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import ctypes
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import wave
import webbrowser
import zipfile
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import finetune  # noqa: E402
import fusion  # noqa: E402
import health  # noqa: E402
import share  # noqa: E402
import sweep  # noqa: E402
import vault  # noqa: E402
import steamvr_cameras  # noqa: E402
import calib  # noqa: E402
from roommap import RoomMap  # noqa: E402
from motion import PoseFilter, Steady  # noqa: E402

VERSION = "1.30.3"
CONFIG_PATH = HERE / "config.json"
WIFI_INFO_PATH = HERE / "pyvut" / "wifi_info.json"
MANIFEST_PATH = HERE / "utk_bridge.vrmanifest"
VMT_PAGE = "https://gpsnmeajp.github.io/VirtualMotionTrackerDocument/setup/"  # shows the trackers in SteamVR
APP_KEY = "pixel_tracking.app"  # (stays: SteamVR knows the app by it)
APP_NAME = "Pixel Tracking"
SINGLE_INSTANCE_PORT = 39575

DEFAULT_CONFIG = {
    "osc_host": "127.0.0.1",
    "osc_port": 39570,
    # VMT device type: 7 = VIVE Tracker compatible (best for VRChat full body)
    "vmt_device_type": 7,
    # first VMT index to use; change if other apps already use VMT slots
    "vmt_first_index": 20,
    "trackers": {},  # tracker serial -> VMT index, filled in automatically
    "names": {},  # tracker serial -> "Tracker 1", ...
    "calibration": None,  # latest calibration (axis conventions, fallback)
    "per_tracker_calibration": {},
    "calibration_hand": "right",
    "calibration_seconds": 25,
    "auto_calibration": True,
    "voice": True,  # spoken status in the headset
    "voice_name": "",  # part of a Windows voice name; empty = the app's own voice
    "start_with_steamvr": True,
    "restart_silent_trackers": True,
    "auto_rebuild_map": False,  # throwing a map away also loses the calibration: only if asked for
    "stuck_seconds": 60,
    # ask each tracker to keep its room map once it tracks well, so next time it
    # starts tracking straight away in the same map (and keeps its calibration)
    "save_maps": True,
    "remote_calibration_countdown": 10,
    # smoothing + prediction: lead = measured tracker latency + display time
    "motion_filter": True,
    "smoothing": "medium",  # low / medium / high
    "predict_ms": 40,  # used until a calibration has measured the latency
    "predict_extra_ms": 20,
    # after SteamVR closes, trackers left on are turned off after this many minutes
    "power_off_after_steamvr": True,
    "power_off_minutes": 10,
    "continuous_calibration": True,
    "room_memory": True,
    "hand_markers": True,
    "room_camera": False,  # a webcam or phone that watches the covers too
    "room_camera_source": "0",
    "room_camera_place": None,  # where it stands and its lens, found by itself
    "slimevr": True,  # keep SlimeVR's thigh trackers straight with a flat QR plate on each
    "vive_look": False,  # HTC's own 3D model in SteamVR, taken from VIVE Hub on this PC
    "guide_done": False,  # the first steps have been shown
    "kit": {"trackers": [], "headset": ""},  # what the person said they use
    "look": {"hue": 295, "back": "tinted", "size": "normal"},  # the window's own colours
    "test_recording": False,  # positions while a QR cover is in use, kept on this PC
}

POSE_STATUS = {2: "tracking", 3: "no position", 4: "lost"}
HOW = {"right": "right controller", "left": "left controller", "hmd": "headset",
       "marker0": "left QR code", "marker1": "right QR code", "marker2": "spare QR code",
       "marker3": "left QR cover", "marker4": "right QR cover", "marker5": "spare QR cover",
       "marker6": "left QR cover", "marker7": "right QR cover", "marker8": "third QR cover"}


def is_marker(device: Optional[str]) -> bool:
    return bool(device) and device.startswith("marker")
STALE_DISABLE_SECONDS = 10.0
SERIAL_WAIT_SECONDS = 4.0
SAME_SLOT_SECONDS = 600.0  # after a quick restart a tracker that stayed on is still on its dongle slot


def has_position(status: int) -> bool:
    # low 4 bits: 2 = position + rotation; higher bits are extra flags (e.g. 0x10)
    return (int(status) & 0x0F) == 2


def status_text(status: int) -> str:
    return POSE_STATUS.get(int(status) & 0x0F, str(status))


def tracker_key(mac: str) -> str:
    """Fallback id when a tracker's serial number is unknown: last four 'MAC'
    bytes + dongle slot. Only valid for one session."""
    parts = mac.split(":")
    if len(parts) != 6:
        return mac
    try:
        slot = int(parts[1], 16) & 0x0F
    except ValueError:
        return mac
    return ":".join(parts[2:]) + f"#{slot}"


def is_serial_key(key: str) -> bool:
    return ":" not in key and "#" not in key


# ------------------------------------------------------------------ config
_config_dirty = threading.Event()


def mark_dirty() -> None:
    _config_dirty.set()


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            print(f"[!] Could not read {CONFIG_PATH.name}, using defaults:")
            traceback.print_exc()
            return cfg
    new_names = CONFIG_PATH.with_name("rename.json")  # names given while the app was running
    if new_names.exists():
        try:
            cfg.setdefault("names", {}).update({str(k): str(v)[:24] for k, v in
                                                json.loads(new_names.read_text(encoding="utf-8")).items()})
            save_config(cfg)
            new_names.unlink()
        except Exception:
            print("[!] Could not use rename.json:")
            traceback.print_exc()
    return cfg


def save_config(cfg: dict) -> None:
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)


def save_if_dirty(cfg: dict) -> None:
    if _config_dirty.is_set():
        _config_dirty.clear()
        try:
            save_config(cfg)
        except Exception:
            log("Could not save config.json:")
            traceback.print_exc()


def markers_name(body: int) -> str:
    import markers

    return markers.NAMES.get(body, f"code {body}")


def name_for(cfg: dict, key: str) -> str:
    """Friendly, stable name for a tracker ("Tracker 1")."""
    names = cfg.setdefault("names", {})
    if key in names:
        return names[key]
    if not is_serial_key(key):
        return f"Tracker (slot {key.split('#')[-1]})" if "#" in key else f"Tracker {key}"
    used = set(names.values())
    n = 1
    while f"Tracker {n}" in used:
        n += 1
    names[key] = f"Tracker {n}"
    mark_dirty()
    return names[key]


# --------------------------------------------------------------- messages
LOG_PATH = HERE / "bridge.log"


class EventLog:
    """Recent events: kept for the window / status screen, printed, and
    written to bridge.log (so problems can be looked at afterwards)."""

    def __init__(self, keep: int = 40):
        self.lines: deque = deque(maxlen=keep)
        self.live = False  # True while the status screen owns the console
        self.echo = True
        self._file = None

    def file(self):
        if self._file is None:
            try:
                if LOG_PATH.exists() and LOG_PATH.stat().st_size > 2_000_000:
                    LOG_PATH.replace(LOG_PATH.with_suffix(".old.log"))
                self._file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
            except Exception:
                return None
        return self._file

    def __call__(self, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {text}"
        self.lines.append(line)
        f = self.file()
        if f is not None:
            try:
                f.write(time.strftime("%Y-%m-%d ") + line + "\n")
            except Exception:
                pass
        if not self.live and self.echo and f is not sys.stdout:
            print(line, flush=True)


log = EventLog()


class Voice:
    """Speaks short messages (heard in the headset when it is the default audio
    output). Everything the app can say was spoken once by a natural voice and
    lies in voice_pack.zip; what isn't in there (a name you gave a tracker) is
    said by Windows' built-in speech: one hidden PowerShell process that reads
    lines and says them in order."""

    PACK = HERE / "voice_pack.zip"
    MORE = HERE / "voice_more.zip"  # sentences that came later
    PARTS = HERE / "voice"  # or everything in smaller parts
    PAUSE_S = 0.22  # between two sentences

    SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$want = '__WANT__'
$vs = $s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo }
$v = $null
if ($want) { $v = $vs | Where-Object { $_.Name -like "*$want*" } | Select-Object -First 1 }
if (-not $v) { $v = $vs | Where-Object { $_.Culture.Name -eq 'en-GB' -and $_.Gender -eq 'Female' } | Select-Object -First 1 }
if (-not $v) { $v = $vs | Where-Object { $_.Culture.Name -like 'en-*' -and $_.Gender -eq 'Female' } | Select-Object -First 1 }
if ($v) { $s.SelectVoice($v.Name) }
while ($true) {
  $line = [Console]::In.ReadLine()
  if ($line -eq $null) { break }
  if ($line.Trim()) { $s.Speak($line) }
}
"""

    def __init__(self, enabled: bool, voice_name: str = ""):
        self.enabled = bool(enabled) and os.name == "nt"
        self.voice_name = "".join(c for c in voice_name if c.isalnum() or c in " -")
        self.proc: Optional[subprocess.Popen] = None
        self.last: Dict[str, float] = {}
        self.lock = threading.Lock()
        self.clips: Dict[str, str] = {}
        self.rate = 24000
        self.queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self.player: Optional[threading.Thread] = None
        if not self.voice_name:  # (a Windows voice chosen in the config stays)
            self._open_pack()

    def _open_pack(self) -> None:
        try:
            for pack in (self.PACK, self.MORE, *sorted(self.PARTS.glob("*.zip"))):
                if not pack.exists():
                    continue
                with zipfile.ZipFile(pack) as z:
                    index = json.loads(z.read("index.json"))
                self.rate = int(index["rate"])
                self.clips = {**{s: (pack, n) for s, n in index["clips"].items()}, **(self.clips or {})}
        except Exception:
            print("[!] Could not read the recorded voice, using the Windows voice:")
            traceback.print_exc()

    def recorded(self, text: str) -> Optional[bytes]:
        """The message as a sound (WAV), if every sentence of it was recorded."""
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        if not self.clips or not all(p in self.clips for p in parts):
            return None
        sounds = []
        for pack, name in (self.clips[p] for p in parts):
            with zipfile.ZipFile(pack) as z:
                sounds.append(z.read(name))
        sound = bytes(2 * int(self.rate * self.PAUSE_S)).join(sounds)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(sound)
        return out.getvalue()

    def _play(self) -> None:
        import winsound

        while True:
            sound = self.queue.get()
            if sound is None:
                return
            try:
                winsound.PlaySound(sound, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
            except Exception:
                pass  # no sound device right now

    def _start(self) -> None:
        script = self.SCRIPT.replace("__WANT__", self.voice_name)
        enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        self.proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
             "-EncodedCommand", enc],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def say(self, text: str, key: Optional[str] = None, repeat_after: float = 15.0) -> None:
        if not self.enabled:
            return
        key = key or text
        now = time.time()
        if now - self.last.get(key, -1e9) < repeat_after:
            return
        self.last[key] = now
        try:
            sound = self.recorded(text)
        except Exception:
            sound = None
        if sound is not None:
            if self.player is None:
                self.player = threading.Thread(target=self._play, name="voice", daemon=True)
                self.player.start()
            self.queue.put(sound)
            return
        with self.lock:
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                self.proc.stdin.write(text.replace("\n", " ") + "\n")
                self.proc.stdin.flush()
            except Exception:
                self.enabled = False  # no speech on this PC; carry on silently

    def close(self) -> None:
        if self.player is not None:
            self.queue.put(None)
            self.player.join(timeout=4.0)  # finishes the current sentence
            self.player = None
        with self.lock:
            if self.proc is not None:
                try:
                    self.proc.stdin.close()  # finishes the current sentence, then exits
                except Exception:
                    pass
                self.proc = None


# ------------------------------------------------------------ tracker side
@dataclass
class PoseSample:
    key: str  # serial number (or a per-session fallback id)
    slot: int  # dongle slot 0-4
    status: int
    position: np.ndarray
    quat_wxyz: np.ndarray
    t: float
    map_id: Optional[int] = None
    buttons: int = 0
    motion: Optional[tuple] = None  # its motion sensor: (acceleration, turning speed), as sent


@dataclass
class TrackerStats:
    count: int = 0
    window_count: int = 0
    rate_hz: float = 0.0


SETUP = "setup"  # in send_ack: everything a tracker is told when it connects, once more


class TrackerSource:
    """Owns the dongle. Runs pyvut in a thread and reconnects on errors."""

    def __init__(self, debug: bool = False, simulate: bool = False):
        self.debug = debug
        self.simulate = simulate
        self.latest: Dict[str, PoseSample] = {}
        self.stats: Dict[str, TrackerStats] = {}
        self.listeners: List[Callable[[PoseSample], None]] = []
        self.status_text = "starting"
        self.group = None
        self.slot_last_pose = [0.0] * 5
        self.button_presses: deque = deque(maxlen=20)  # (key, time) when a tracker's button is pressed
        self._last_buttons: Dict[str, int] = {}
        self.battery: Dict[str, int] = {}  # percent, once it is steady
        self._battery_new: Dict[str, tuple] = {}  # what it says now: (percent, since when)
        self._battery_at: Dict[str, float] = {}
        self._battery_moved: Dict[str, float] = {}  # when the number last changed
        self.charging: Dict[str, bool] = {}
        self._cable_new: Dict[str, float] = {}
        self._no_battery: set = set()  # says something that can't be a battery
        self._steady: Dict[str, Steady] = {}
        self._slot_first_seen: Dict[int, float] = {}
        self.known_slots: Dict[int, str] = {}  # slot -> serial from just before a restart, until it answers itself
        self.started_at = time.time()
        self._commands: List[Tuple[float, int, str]] = []
        self._todo: List[Callable] = []
        self.prepare: Optional[Callable] = None  # gets the dongle as soon as it is open (set by the engine)
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle
    def start(self) -> None:
        self._running.set()
        target = self._simulate_loop if self.simulate else self._loop
        self._thread = threading.Thread(target=target, name="dongle", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=2.0)

    # -- commands to trackers (sent from the dongle thread)
    def send_ack(self, slot: int, ack: str, delay: float = 0.0) -> None:
        with self._lock:
            self._commands.append((time.time() + delay, int(slot), ack))

    def do(self, what: Callable) -> None:
        """Something with the dongle, from its own thread."""
        with self._lock:
            self._todo.append(what)

    def _send_due_commands(self, group) -> None:
        now = time.time()
        with self._lock:
            todo, self._todo = self._todo, []
        for what in todo:
            try:
                what(group.comms)
            except Exception:
                log("Dongle command failed:")
                traceback.print_exc()
        with self._lock:
            due = [c for c in self._commands if c[0] <= now]
            self._commands = [c for c in self._commands if c[0] > now]
        for _, slot, ack in due:
            try:
                if ack == SETUP:
                    group.comms.init_tracker(slot)
                else:
                    group.comms.send_ack_to(slot, ack)
            except Exception:
                log(f"Could not send '{ack}' to tracker slot {slot}.")

    # -- per-slot info from pyvut
    def comms(self):
        g = self.group
        return g.comms if g is not None else None

    def serial(self, slot: int) -> Optional[str]:
        c = self.comms()
        try:
            return c.tracker_serial[slot] if c is not None else None
        except Exception:
            return None

    def recall(self, last: dict, now: float) -> None:
        """Which tracker was on which slot when the app last ran (from the config)."""
        for slot, row in (last or {}).items():
            try:
                serial, seen = str(row[0]), float(row[1])
                if 0 <= now - seen < SAME_SLOT_SECONDS and is_serial_key(serial):
                    self.known_slots[int(slot)] = serial
            except Exception:
                continue

    def _known(self, slot: int, before: float, now: float) -> Optional[str]:
        """The serial from before the restart, only while the tracker never went away."""
        serial = self.known_slots.get(slot)
        if serial is None:
            return None
        gone = now - before > 20.0 if before else now - self.started_at > 15.0
        if gone or any(self.serial(i) == serial for i in range(5) if i != slot):
            self.known_slots.pop(slot, None)
            return None
        return serial

    BATTERY_STEADY_S = 5.0

    def _read_battery(self, key: str, value: int, now: float) -> None:
        """The buttons' byte comes in two kinds: with its top bit set it holds the
        buttons, without it the battery in percent. (HTC describes this nowhere, so
        a value that jumps about is not believed.)"""
        was = self._battery_new.get(key)
        if was is None or was[0] != value:
            self._battery_new[key] = (value, now)
            return
        if now - was[1] < self.BATTERY_STEADY_S or value == self.battery.get(key) or key in self._no_battery:
            return
        if not 1 <= value <= 100:
            self.battery.pop(key, None)
            return
        old = self.battery.get(key)
        if old is not None and abs(value - old) > 10 and now - self._battery_at[key] < 120:
            self._no_battery.add(key)
            self.battery.pop(key, None)
            print(f"battery of {key[-4:]}: {old} -> {value} within two minutes, not shown", flush=True)
            return
        if value != old:
            self._battery_moved[key] = now
        self.battery[key], self._battery_at[key] = value, now
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  battery of {key[-4:]}: {value}%", flush=True)

    HOLDS_S = 15 * 60.0  # in use it loses two percent every nine minutes

    def power(self, key: str, now: float) -> Optional[str]:
        """"charging", or "holding": in use the cable only keeps it where it is
        (that's how HTC made them, and then it doesn't say that it is charging)."""
        if key not in self.battery:
            return None
        if self.charging.get(key):
            return "charging"
        at, seen = self._battery_moved.get(key), self._battery_new.get(key)
        return "holding" if at is not None and seen is not None and seen[0] == self.battery[key] and now - at > self.HOLDS_S else None

    def firmware(self, slot: int) -> Optional[str]:
        c = self.comms()
        try:
            return c.tracker_version[slot] if c is not None else None
        except Exception:
            return None

    def map_id(self, slot: int) -> Optional[int]:
        c = self.comms()
        try:
            v = c.map_id[slot] if c is not None else None
            return None if v is None or int(v) < 0 else int(v)
        except Exception:
            return None

    def map_state(self, slot: int) -> str:
        try:
            from pyvut.enums_horusd_status import map_status_to_str

            return map_status_to_str(self.group.tracker_map_state[slot])
        except Exception:
            return "?"

    # -- pose handling
    def _on_sample(self, sample: dict) -> None:
        from pyvut.tracker_core import mac_str, mac_to_idx

        mac_b = sample["mac"]
        slot = mac_to_idx(mac_b)
        now = time.time()
        before, self.slot_last_pose[slot] = self.slot_last_pose[slot], now
        serial = self.serial(slot) or self._known(slot, before, now)
        if serial:
            key = serial
            self._slot_first_seen.pop(slot, None)
        else:
            first = self._slot_first_seen.setdefault(slot, now)
            if now - first < SERIAL_WAIT_SECONDS:
                return  # wait a moment for the tracker's serial number
            key = tracker_key(mac_str(mac_b))
        buttons = int(sample.get("buttons", 0))
        if buttons & 0x100 and not self._last_buttons.get(key, 0) & 0x100:
            self.button_presses.append((key, now))
        self._last_buttons[key] = buttons
        # (half percents, and one bit for the cable, says github.com/uzugu/vive-ultimate-linux; 50 was indeed the most ever seen)
        self._read_battery(key, min(100, 2 * (buttons & 0x3F)), now)
        plugged = bool(buttons & 0x40)
        if plugged == self.charging.get(key, False):
            self._cable_new.pop(key, None)
        elif now - self._cable_new.setdefault(key, now) > self.BATTERY_STEADY_S:
            self.charging[key] = plugged
        s = PoseSample(
            key=key,
            slot=slot,
            status=int(sample["tracking_status"]),
            position=np.asarray(sample["position"], dtype=float),
            quat_wxyz=np.asarray(sample["rotation"], dtype=float),
            t=now,
            map_id=self.map_id(slot),
            buttons=buttons,
            motion=(sample.get("acceleration"), sample.get("angular_velocity")),  # (the first is really its speed)
        )
        self._steady.setdefault(key, Steady())(s)
        self._publish(s)

    def _publish(self, s: PoseSample) -> None:
        with self._lock:
            self.latest[s.key] = s
            st = self.stats.setdefault(s.key, TrackerStats())
            st.count += 1
            st.window_count += 1
        for fn in list(self.listeners):
            try:
                fn(s)
            except Exception:
                print("[!] Error while handling a tracker pose:")
                traceback.print_exc()

    def update_rates(self, dt: float) -> None:
        with self._lock:
            for st in self.stats.values():
                st.rate_hz = st.window_count / dt if dt > 0 else 0.0
                st.window_count = 0

    def snapshot(self) -> Dict[str, PoseSample]:
        with self._lock:
            return dict(self.latest)

    # -- the real dongle
    def _loop(self) -> None:
        from pyvut.tracker_core import ViveTrackerGroup, set_tracker_core_verbose

        while self._running.is_set():
            try:
                self.status_text = "opening"
                group = ViveTrackerGroup(
                    mode="DONGLE_USB", wifi_info_path=str(WIFI_INFO_PATH), debug=self.debug
                )
                set_tracker_core_verbose(self.debug)
                if self.prepare is not None:
                    self.prepare(group.comms)
                group.add_pose_listener(self._on_sample)
                self.group = group
                self.status_text = "connected"
                log("Dongle connected. Turn your trackers on.")
                while self._running.is_set():
                    group.do_loop()
                    self._send_due_commands(group)
            except IndexError:
                if self.status_text != "not found":
                    log("VIVE dongle not found. Plug it in (and close VIVE Hub). Retrying...")
                self.status_text = "not found"
                time.sleep(3)
            except Exception:
                self.status_text = "error, reconnecting"
                log("Dongle connection error, reconnecting in 3 s:")
                traceback.print_exc()
                time.sleep(3)
            finally:
                try:
                    if self.group is not None:
                        self.group.comms.device_hid1.close()
                except Exception:
                    pass
                self.group = None

    # -- fake trackers for testing without hardware
    def _simulate_loop(self) -> None:
        self.status_text = "SIMULATED"
        t0 = time.time()
        while self._running.is_set():
            t = time.time() - t0
            for k in range(3):
                amp = 0.3 if k == 0 else 0.02  # the first one is being waved around
                pos = np.array([amp * np.sin(3 * t + k), 1.0 + 0.1 * k, amp * np.cos(3 * t)])
                ang = 0.5 * np.sin(t * 0.7 + k)
                q = np.array([np.cos(ang / 2), 0.0, np.sin(ang / 2), 0.0])
                status = 3 if k == 2 and int(t / 20) % 2 == 0 else 2  # third one finds its map now and then
                self._publish(PoseSample(f"SIM{k + 1}", k, status, pos, q, time.time()))
            time.sleep(1 / 120)


# ------------------------------------------------------------ SteamVR side
class VmtSender:
    def __init__(self, cfg: dict):
        from pythonosc.udp_client import SimpleUDPClient

        self.cfg = cfg
        self.client = SimpleUDPClient(cfg["osc_host"], int(cfg["osc_port"]))
        self.sent: Dict[str, int] = {}
        self.disabled: set = set()
        self.heard: Dict[str, float] = {}  # tracker -> when it last sent something
        self.born = time.time()
        self.stands_for: Optional[str] = None  # the tracker the spare is worn in place of
        self._cal_cache: Dict[str, Tuple[int, Optional[calib.Calibration]]] = {}
        self.filters: Dict[str, PoseFilter] = {}
        self.last_good: Dict[str, np.ndarray] = {}
        self._blend: Dict[str, Tuple[calib.Calibration, float]] = {}
        self.head: Optional[Tuple[float, np.ndarray]] = None  # headset position, set by the engine
        self.room_for: Optional[Callable[[str], Optional[RoomMap]]] = None  # set by the engine
        self._room_w: Dict[str, Tuple[float, float]] = {}
        self._room_last: Dict[str, RoomMap] = {}
        self.runaway: Dict[str, np.ndarray] = {}  # key -> where it is held, seen from the headset
        self._near: Dict[str, np.ndarray] = {}
        self._was_near: Dict[str, deque] = {}
        self._guard: Dict[str, dict] = {}
        self._recent: Dict[str, deque] = {}
        self.qr_pose: Optional[Callable[[str], Optional[tuple]]] = None  # set by the engine
        self._qr: Dict[str, dict] = {}
        self.last_out: Dict[str, tuple] = {}
        self.covered: Optional[Dict[str, tuple]] = None  # trackers with a QR cover (set by the engine)
        self.follow: Dict[str, fusion.Follow] = {}  # (set by the engine)
        self.room_of: Optional[Callable[[str], Optional[RoomMap]]] = None
        self._carry: Dict[str, dict] = {}
        self.by_qr: Dict[str, float] = {}  # key -> when its position last came from the QR code
        self._lock = threading.RLock()  # poses come in on one thread, the steps in between go out on another
        self._go: Dict[str, dict] = {}  # key -> the last pose and how it goes on until the next one
        self._between_stop = threading.Event()
        trackers = cfg.setdefault("trackers", {})
        # Hide every slot used before until its tracker sends again (clears old cubes).
        for idx in sorted(set(int(v) for v in trackers.values())):
            self._disable(idx)
        # Forget per-session ids from older versions (no serial number).
        per = cfg.setdefault("per_tracker_calibration", {})
        for table in (trackers, per):
            for old in [k for k in table if not is_serial_key(k)]:
                del table[old]
                mark_dirty()

    def _disable(self, idx: int) -> None:
        try:
            self.client.send_message("/VMT/Raw/Driver", [int(idx), 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        except Exception:
            pass

    def index_for(self, key: str) -> int:
        trackers = self.cfg.setdefault("trackers", {})
        if key not in trackers:
            used = set(int(v) for v in trackers.values())
            idx = int(self.cfg.get("vmt_first_index", 20))
            while idx in used:
                idx += 1
            trackers[key] = idx
            mark_dirty()
        return int(trackers[key])

    BLEND_S = 0.2  # a changed calibration slides in instead of jumping (= continuous update period)

    def calibration_for(self, key: str) -> Optional[calib.Calibration]:
        per = self.cfg.get("per_tracker_calibration") or {}
        ref = headset_tracker(self.cfg)
        stamp = (id(per.get(key)), id(per.get(ref)) if ref else 0, ref, id(self.cfg.get("calibration")))
        cached = self._cal_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        cal = calib.Calibration.from_dict(effective_calibration(self.cfg, key))
        if cached is not None and cached[1] is not None and cal is not None:
            self._blend[key] = (cached[1], time.time())
        self._cal_cache[key] = (stamp, cal)
        return cal

    def lead_s(self, cal: Optional[calib.Calibration]) -> float:
        if cal is not None and cal.latency_ms is not None:
            ms = float(cal.latency_ms) + float(self.cfg.get("predict_extra_ms", 20))
        else:
            ms = float(self.cfg.get("predict_ms", 40))
        return min(max(ms, 0.0), 80.0) / 1000.0

    def _smoothed(self, s: PoseSample, cal: Optional[calib.Calibration]):
        if not has_position(s.status):
            # Lost its position (or still finding it): keep the last good spot and
            # let the rotation (from the tracker's motion sensor) carry on, instead
            # of jumping to a frozen or zero position.
            return self.last_good.get(s.key, s.position), s.quat_wxyz
        if not self.cfg.get("motion_filter", True):
            self.last_good[s.key] = s.position
            return s.position, s.quat_wxyz
        f = self.filters.get(s.key)
        if f is None:
            f = self.filters[s.key] = PoseFilter(smooth=True)
        f.set_level(str(self.cfg.get("smoothing", "medium")))
        f.lead_s = self.lead_s(cal)
        p, q = f.update(s.position, s.quat_wxyz, s.t, s.motion[0] if s.motion is not None else None)
        self.last_good[s.key] = f.pos.x.copy() if f.pos.x is not None else p
        return p, q

    def _apply(self, cal: Optional[calib.Calibration], key: str, p_raw, q_raw):
        if cal is not None and drives_controller(self.cfg, key, cal):
            return cal.apply_device(p_raw, q_raw)
        if cal is not None:
            return cal.apply(p_raw, q_raw)
        w, x, y, z = q_raw
        return np.asarray(p_raw, dtype=float), np.array([x, y, z, w])

    def _remembered(self, key: str, cal, p_raw, q_raw, pos, q_xyzw):
        """Nothing to correct it against right now: use what was learned about
        this spot of the room (fades in and out)."""
        room = self.room_for(key) if self.room_for is not None and cal is not None else None
        now = time.time()
        w, t = self._room_w.get(key, (0.0, now))
        step = min(max(now - t, 0.0), 0.1)
        w = min(1.0, w + step) if room is not None else max(0.0, w - 3.0 * step)
        self._room_w[key] = (w, now)
        room = room or self._room_last.get(key)
        if w <= 0 or room is None or not room.cells:
            return pos, q_xyzw
        self._room_last[key] = room
        c = copy.copy(cal)
        c.rotation, c.scale, c.translation = room.at(cal.pos_frame @ np.asarray(p_raw, dtype=float))
        p2, q2 = self._apply(c, key, p_raw, q_raw)
        return pos + w * (p2 - pos), _slerp_xyzw(q_xyzw, q2, w)

    QR_OFF_M = 0.12  # further than this from where the headset sees its QR code: the tracker is lost
    QR_FRESH_S = 0.3

    def _from_qr(self, s: PoseSample, cal, pos: np.ndarray) -> np.ndarray:
        """A tracker that has lost its place, while the headset sees its QR
        code: put it where the code is. It glides over and back."""
        now = time.time()
        q = self._qr.setdefault(s.key, {"w": 0.0, "t": now, "since": None, "delta": None, "seen": 0.0})
        dt, q["t"] = min(max(now - q["t"], 0.0), 0.1), now
        seen = self.qr_pose(cal.device) if self.qr_pose is not None and cal is not None and is_marker(cal.device) else None
        wanted = False
        if seen is not None and now - seen[0] < self.QR_FRESH_S:
            t, rot, p_code = seen
            p_tracker = p_code - rot @ cal.x_rotation.T @ cal.x_offset
            off = float(np.linalg.norm(p_tracker - pos))
            if not has_position(s.status) or s.key in self.runaway or off > self.QR_OFF_M:
                q["since"] = q["since"] or now
            elif off < self.QR_OFF_M / 2:
                q["since"] = None
            wanted = q["since"] is not None and now - q["since"] > (0.15 if not has_position(s.status) else 0.3)
            if wanted and t != q["seen"]:
                q["seen"] = t
                q["target"] = p_tracker if q["w"] < 0.05 or "target" not in q else \
                    q["target"] + 0.6 * (p_tracker - q["target"])
        elif q["since"] is not None and now - q.get("seen", 0.0) > 1.0:
            q["since"] = None
        else:
            wanted = q["since"] is not None and q["w"] > 0 and now - q["seen"] < 1.0  # briefly covered: stay
        q["w"] = min(1.0, q["w"] + dt / 0.15) if wanted else max(0.0, q["w"] - dt / 0.3)
        if q["w"] <= 0 or "target" not in q:
            return pos
        self.by_qr[s.key] = now
        return pos + q["w"] * (q["target"] - pos)

    REACH_M = 1.2  # a hand is never further than this from the headset (measured: 0.75 at most)
    REACH_BACK_M = 1.05
    NEW_S = 3.0  # just found its place again: it may still be wrong, and drift off
    DRIFT_M, DRIFT_MS = 0.40, 0.70  # ... which shows by going this far and this fast at once
    CALM_MS, CALM_S = 0.35, 0.4  # it has stopped drifting
    GLIDE_S = 0.10  # over to where it is held, and back

    def _own_way(self, s: PoseSample) -> tuple:
        """How a tracker moves by its own word, from one pose to the next. (Also kept up while its
        cover is in sight: else the way it went meanwhile looks like one leap afterwards.)"""
        own, raw = has_position(s.status), np.array(s.position, dtype=float)
        g = self._guard.setdefault(s.key, {"own": own, "since": -1e9, "from": raw, "raw": raw, "t": s.t, "calm": s.t,
                                           "slide": np.zeros(3), "out": None})
        dt = min(max(s.t - g["t"], 0.0), 0.1)
        found = own and (not g["own"] or float(np.linalg.norm(raw - g["raw"])) > 0.3)  # back, or somewhere else at once
        if found:
            g["since"], g["from"] = s.t, raw
        g["own"], g["raw"], g["t"] = own, raw, s.t
        hist = self._recent.setdefault(s.key, deque())
        if found:
            hist.clear()
        hist.append((s.t, raw))
        while hist and s.t - hist[0][0] > 0.5:
            hist.popleft()
        speed = float(np.linalg.norm(hist[-1][1] - hist[0][1])) / max(s.t - hist[0][0], 0.1)
        if speed > self.CALM_MS or not own:
            g["calm"] = s.t
        return g, own, raw, found, speed, dt

    def _runaway(self, s: PoseSample, cal, pos: np.ndarray, seen: bool = False) -> np.ndarray:
        """A tracker that loses its place can report a position flying off by
        metres while still calling it good. One used on a hand can't be out of
        arm's reach of the headset, so it is held where it was next to you
        (still turning) until it finds its place. One lying still somewhere is
        left alone. seen: a camera sees its cover right now, so pos is where it really is."""
        head = self.head
        if cal is None or not (cal.device in ("left", "right") or is_marker(cal.device)) or head is None or time.time() - head[0] > 1.0:
            return pos
        g, own, raw, found, speed, dt = self._own_way(s)
        dist = float(np.linalg.norm(pos - head[1]))
        new = s.t - g["since"] < self.NEW_S
        held = s.key in self.runaway
        if held:
            if seen or dist < self.REACH_BACK_M and own and (found or s.t - g["calm"] > self.CALM_S):
                del self.runaway[s.key]
        elif seen:
            pass  # nothing to guess
        elif own and s.key in self._near and speed > 0.3 and (
                dist > self.REACH_M or
                new and speed > self.DRIFT_MS and float(np.linalg.norm(raw - g["from"])) > self.DRIFT_M):
            self.runaway[s.key] = self._near[s.key]
        elif own and dist <= self.REACH_BACK_M:
            back = self._was_near.setdefault(s.key, deque())
            if not new:
                back.append((s.t, pos - head[1]))
                while len(back) > 1 and s.t - back[1][0] > 1.0:  # (a second ago: it may be drifting already)
                    back.popleft()
                self._near[s.key] = back[0][1]
            elif s.key not in self._near:
                self._near[s.key] = pos - head[1]
        want = head[1] + self.runaway[s.key] if s.key in self.runaway else pos
        if (s.key in self.runaway) != held and g["out"] is not None:
            g["slide"] = g["out"] - want
        g["slide"] = g["slide"] * np.exp(-dt / self.GLIDE_S)
        g["out"] = want + g["slide"]
        return g["out"]

    def send(self, s: PoseSample) -> None:
        with self._lock:
            self._send(s)

    def _send(self, s: PoseSample) -> None:
        if (self.cfg.get("roles") or {}).get(s.key) == "headset":
            # the headset's tracker only keeps the others lined up; games don't need it
            if s.key not in self.disabled:
                self._disable(self.index_for(s.key))
                self.disabled.add(s.key)
            return
        cal = self.calibration_for(s.key)
        p_raw, q_raw = self._smoothed(s, cal)
        live = self.covered.get(s.key) if self.covered is not None else None
        if live is not None:
            pos, q_xyzw = self._with_cover(s, live, p_raw, q_raw, cal)
            self._emit(s, pos, q_xyzw, self._speed(s, live, None))
            return
        pos, q_xyzw = self._apply(cal, s.key, p_raw, q_raw)
        blend = self._blend.get(s.key)
        if blend is not None:
            f = (time.time() - blend[1]) / self.BLEND_S
            if f >= 1.0:
                self._blend.pop(s.key, None)
            else:
                p_old, q_old = self._apply(blend[0], s.key, p_raw, q_raw)
                pos = p_old + (pos - p_old) * f
                q_xyzw = _slerp_xyzw(q_old, q_xyzw, f)
        pos, q_xyzw = self._remembered(s.key, cal, p_raw, q_raw, pos, q_xyzw)
        pos = np.asarray(pos, dtype=float)
        if (self.cfg.get("per_tracker_calibration") or {}).get(s.key):
            # (not with a calibration borrowed from another tracker: that would
            # put this one on the other one's hand or QR cover)
            pos = self._runaway(s, cal, pos)
            pos = self._from_qr(s, cal, pos)
        self._emit(s, pos, q_xyzw, self._speed(s, None, cal))

    def head_leapt(self, d: np.ndarray, covers: "fusion.Covers") -> None:
        """The headset found its place again, this far from where it thought it was: every hand goes along at once."""
        with self._lock:
            covers.head_leapt(d)
            for key, c in self._carry.items():
                if key in covers.out:
                    c["live"], c["pos"] = covers.out[key], np.asarray(c["pos"]) + d  # (nothing slides: you don't see a change)
                if c.get("by") is not None:
                    c["by"] = (c["by"][0] + d, *c["by"][1:])
            for g in self._go.values():
                g["pos"] = g["pos"] + d
            for g in self._guard.values():
                if g["out"] is not None:
                    g["out"] = g["out"] + d
            for key, (t, p) in list(self.last_out.items()):
                self.last_out[key] = (t, [float(a + b) for a, b in zip(p, d)])
            if self.head is not None:
                self.head = (self.head[0], self.head[1] + d)

    # -- between two poses. A tracker sends 125 times a second, the headset shows 72 or 90 pictures: without
    # more, one picture gets one step of the hand and the next one two. And now and then a pose is lost on the way.
    BETWEEN_S = 0.0015
    COAST_S, COAST_MAX_S = 0.06, 0.12  # how long the speed is believed; then it waits where it is
    MEET_S = 0.012  # what the next pose says differently slides in over this time
    MEET_M, MEET_RAD = 0.04, 0.2

    def _speed(self, s: PoseSample, live: Optional[tuple], cal: Optional[calib.Calibration]) -> Optional[tuple]:
        """How the hand goes on from here, in the room: (metres a second, how it turns). None: can't be told."""
        v, w, none = np.zeros(3), np.zeros(3), np.zeros(3)
        f = self.filters.get(s.key)
        if has_position(s.status):
            if f is None or f.pos.dx is None or not self.cfg.get("motion_filter", True):
                return None
            v = np.asarray(f.pos.dx, dtype=float)
            w = f.ang_vel * [-1.0, -1.0, 1.0]
            own = s.motion[0] if s.motion is not None else None
            if own is not None and np.isfinite(own).all() and float(np.linalg.norm(own)) < 12.0:
                v = np.asarray(own, dtype=float)
        if live is not None:
            v, w = live[2] * (live[0] @ v), live[0] @ w
        elif cal is not None and not drives_controller(self.cfg, s.key, cal) and np.allclose(np.diag(cal.quat_frame), [-1, -1, 1]):
            v, w = cal.scale * (cal.rotation @ (cal.pos_frame @ v)), cal.rotation @ w
        else:
            return None
        if s.key in self.runaway or s.key in self._qr and self._qr[s.key]["w"] > 0:
            return none, w  # held somewhere: it only turns
        c, by = self._carry.get(s.key), self.follow.get(s.key)
        k = c.get("cams", 0.0) if c is not None and live is not None else 0.0
        if k > 0 and by is not None and by.x is not None:  # the cameras lead
            speed = float(np.linalg.norm(by.v))
            go = float(np.clip((speed - by.STILL) / (by.MOVING - by.STILL), 0, 1))
            v = (1 - k) * v + k * go * by.v
        return v, w

    def _coast(self, g: dict, now: float) -> tuple:
        """Where it is now, by the last pose and its speed."""
        dt = min(max(now - g["t"], 0.0), self.COAST_MAX_S)
        far, left = self.COAST_S * (1 - np.exp(-dt / self.COAST_S)), np.exp(-dt / self.MEET_S)
        glide = _to_rest(*g["glide"], dt, 2.0 / self.CARRY_S)[0] if g["glide"] is not None else 0.0
        return g["pos"] + far * g["v"] + left * g["off"] + glide, fusion.turn(far * g["w"]) @ fusion.turn(left * g["turn"]) @ g["rot"]

    def between(self, now: Optional[float] = None) -> int:
        """Carries every moving tracker on to now. -> how many were sent"""
        n = 0
        with self._lock:
            now = time.time() if now is None else now
            for key, g in self._go.items():
                dt = now - g["t"]
                if dt < 0.8 * self.BETWEEN_S or dt > self.COAST_MAX_S or key in self.disabled or not g["moves"]:
                    continue
                pos, rot = self._coast(g, now)
                w, x, y, z = calib.matrix_to_quat_wxyz(rot)
                self._put(key, g["for"], pos, (x, y, z, w))
                n += 1
        return n

    def start_between(self) -> None:
        def run():
            while not self._between_stop.is_set():
                time.sleep(self.BETWEEN_S)  # (exact to half a millisecond on Windows; waiting for an event is not)
                try:
                    self.between()
                except Exception:
                    print("[!] Error between two poses; only whole poses are sent from now on:")
                    traceback.print_exc()
                    return
        threading.Thread(target=run, name="between poses", daemon=True).start()

    def stop_between(self) -> None:
        self._between_stop.set()

    EASE_S = 0.05
    LEAP_M = 0.15  # from one pose to the next
    CARRY_S = 0.10  # a correction from the QR cover slides in over this time
    GLIDE_M = 1.5  # up to here a hand slides to its right place; further it is simply there
    ROOM_AFTER_S = 0.4
    ROOM_MAX_M = 0.05  # what the learned room may add at most

    def _with_cover(self, s: PoseSample, live: tuple, p_raw, q_raw, cal):
        """Tracker and QR cover together: the tracker's own movement, placed by
        what the headset saw. Out of sight, the learned room takes over the
        further the hand gets from where the cover was last seen."""
        now = time.time()
        rot, off, scale, t_seen = live
        raw = np.asarray(p_raw, dtype=float)
        pos = scale * (rot @ raw) + off
        c = self._carry.get(s.key)
        if c is None:
            c = self._carry[s.key] = {"live": live, "slip": np.zeros(3), "t": now, "raw": raw, "pos": pos, "w": 0.0}
        dt, c["t"] = min(max(now - c["t"], 0.0), 0.1), now
        c["slip"], c["slide"] = _to_rest(c["slip"], c.get("slide", np.zeros(3)), dt, 2.0 / self.CARRY_S)
        if c["live"] is not live:
            r0, o0, s0, _ = c["live"]
            step = s0 * (r0 @ raw) + o0 - pos
            c["slip"] = c["slip"] + step if float(np.linalg.norm(step)) < self.GLIDE_M else np.zeros(3)
            c["live"], c["raw"], c["pos"] = live, raw, pos
        room = self.room_of(s.key) if self.room_of is not None and now - t_seen > self.ROOM_AFTER_S else None
        c["w"] = min(1.0, c["w"] + dt / 0.5) if room is not None else max(0.0, c["w"] - dt / 0.15)
        c["room"] = room or c.get("room")
        if c["w"] > 0 and c.get("room") is not None and has_position(s.status):
            r1, s1, o1 = c["room"].at(raw)
            r2, s2, o2 = c["room"].at(c["raw"])
            far = float(np.linalg.norm(raw - c["raw"]))
            here = s1 * (r1 @ raw) + o1 + np.exp(-far) * (c["pos"] - (s2 * (r2 @ c["raw"]) + o2))
            pull = c["w"] * (1 - np.exp(-far / 0.35)) * (here - pos)
            size = float(np.linalg.norm(pull))
            if size > self.ROOM_MAX_M:  # (a fine correction, never a leap: a spot can have been learned wrong)
                pull = pull * (self.ROOM_MAX_M / size)
            pos = pos + pull
        # Without a position of its own the cameras lead, carried on to now.
        by = self.follow.get(s.key)
        pos = pos + self._along(s, c, by.t if by is not None and by.x is not None else -1e9, now) + c["slip"]
        lead = False
        if by is not None and by.x is not None and now - by.t < 0.6:
            # ... and also when its own idea is wrong: just found again (who knows where), leaping
            # further than a hand can, or away from its cover in one sighting after another.
            # (Not simply when the pictures disagree: they are late in every fast move.)
            shown = self.last_out.get(s.key)
            leapt = shown is not None and now - shown[0] < 0.05 and float(np.linalg.norm(np.array(shown[1]) - pos)) > self.LEAP_M
            if has_position(s.status) and (not c.get("own", True) or leapt):
                by.doubt()
                c["cams"] = 1.0
            if s.key in self.runaway and now - by.t < self.QR_FRESH_S:  # held next to you, and there is its cover
                by.doubt()
                c["cams"] = 1.0
            lead = by.wild or not has_position(s.status)
        c["own"] = has_position(s.status)
        k = c["cams"] = min(1.0, c.get("cams", 0.0) + dt / 0.1) if lead else max(0.0, c.get("cams", 0.0) - dt / 0.2)
        if k > 0 and by is not None and by.x is not None:
            then = now + float(self.cfg.get("predict_extra_ms", 20)) / 1000.0
            spot, was = by.at(then), c.get("by")
            c["ease"] = c.get("ease", np.zeros(3)) * np.exp(-dt / self.EASE_S)
            if was is not None and was[2] != by.t:  # a new picture: slide over instead of stepping
                step = by.at(then, was) - spot
                c["ease"] = c["ease"] + step if float(np.linalg.norm(step)) < 0.3 else np.zeros(3)
            c["by"] = by.state()
            pos = pos + k * (spot + c["ease"] - pos)
        else:
            c["by"], c["ease"] = None, np.zeros(3)
        g = self._guard.get(s.key)
        if now - t_seen > self.QR_FRESH_S or s.key in self.runaway or g is not None and float(np.linalg.norm(g["slide"])) > 0.002:
            pos = self._runaway(s, cal, pos, seen=by is not None and by.x is not None and now - by.t < self.QR_FRESH_S)
        else:
            self._own_way(s)
        if not has_position(s.status) and now - t_seen < 0.5:
            self.by_qr[s.key] = now
        w, x, y, z = q_raw
        r = rot @ calib.quat_wxyz_to_matrix(np.array([w, -x, -y, z]))
        w, x, y, z = calib.matrix_to_quat_wxyz(r)
        return pos, np.array([x, y, z, w])

    STEP_M = 0.10  # the headset doesn't move further from one moment to the next, except by finding its place again

    def _along(self, s: PoseSample, c: dict, seen: float, now: float) -> np.ndarray:
        """Lost and its cover out of sight: a hand goes along with you, instead of
        staying behind in the room until the tracker finds its place."""
        head = self.head if self.head is not None and now - self.head[0] < 0.5 else None
        before, c["head"] = c.get("head"), None if head is None else np.array(head[1])
        shift = c.get("shift")
        if c.get("seen", (None,))[0] != seen:
            c["seen"] = (seen, c["head"])  # where you were when its cover was last seen
        if has_position(s.status) or now - seen < 0.6:
            if shift is not None:  # slides back to where it really is
                c["slip"] = c["slip"] + shift if float(np.linalg.norm(shift)) < self.GLIDE_M else np.zeros(3)
                c["shift"] = None
            return np.zeros(3)
        if shift is None:
            shown = self.last_out.get(s.key)
            near = shown is not None and head is not None and float(np.linalg.norm(np.array(shown[1]) - head[1])) < self.REACH_BACK_M
            shift, c["near"] = np.zeros(3), near
            then = c["seen"][1]
            if near and now - seen < 1.0 and then is not None and float(np.linalg.norm(c["head"] - then)) < 1.0:
                shift, before = c["head"] - then, None
        if c.get("near") and not int(s.status) & 16 and head is not None and before is not None:  # (16: it lies still)
            step = c["head"] - before
            if float(np.linalg.norm(step)) < self.STEP_M:
                shift = shift + step
        c["shift"] = shift
        return shift

    def _stand_in(self, s: PoseSample) -> Optional[str]:
        """The tracker called Spare also takes the place of the one it was swapped
        for (switched off, or never on), so gloves and controllers keep following."""
        names = self.cfg.get("names") or {}
        if not str(names.get(s.key, "")).lower().startswith("spare"):
            return None
        now, was = time.time(), self.stands_for
        if was is not None and now - self.heard.get(was, 0.0) > 2.0:
            return was
        others = [k for k, n in names.items() if k != s.key and k in (self.cfg.get("trackers") or {})
                  and not str(n).lower().startswith("spare") and is_serial_key(k)]
        off = [k for k in others if now - self.heard.get(k, self.born) > self.OFF_S]
        gone = [k for k in off if k in self.heard]
        new = max(gone, key=self.heard.get) if gone else off[0] if len(off) == 1 and len(others) > 1 else None
        if new != was:
            self.stands_for = new
            log(f"{names[s.key]} now takes the place of {names[new]}." if new else f"{names[was]} is back.")
        return new

    OFF_S = 6.0

    def _put(self, key: str, other: Optional[str], pos, q_xyzw) -> None:
        args = [self.index_for(key), int(self.cfg["vmt_device_type"]), 0.0]
        args += [float(v) for v in pos] + [float(v) for v in q_xyzw]
        self.client.send_message("/VMT/Raw/Driver", args)
        if other is not None:
            self.client.send_message("/VMT/Raw/Driver", [self.index_for(other), *args[1:]])
        self.last_out[key] = (time.time(), args[3:6])

    def _emit(self, s: PoseSample, pos, q_xyzw, way: Optional[tuple] = None) -> None:
        now = self.heard[s.key] = time.time()
        other = self._stand_in(s)
        if other is not None:
            self.disabled.discard(other)
        pos, was = np.asarray(pos, dtype=float), self._go.pop(s.key, None)
        if way is not None:
            x, y, z, w = q_xyzw
            rot = calib.quat_wxyz_to_matrix(np.array([w, x, y, z]))
            off, turned, glide = np.zeros(3), np.zeros(3), None
            if was is not None and 0 <= now - was["t"] < self.COAST_MAX_S:  # go on from where it was shown just now
                p, r = self._coast(was, now)
                if was["glide"] is not None:
                    glide = _to_rest(*was["glide"], now - was["t"], 2.0 / self.CARRY_S)
                    glide = glide if float(np.linalg.norm(glide[0])) > 1e-4 else None
                off, turned = p - pos - (glide[0] if glide is not None else 0.0), fusion.turn_of(r @ rot.T)
                far = float(np.linalg.norm(off))
                if far > self.MEET_M:  # it is somewhere else at once: a longer way, softly at both ends
                    glide = (p - pos, np.zeros(3)) if far < self.GLIDE_M else None
                    off = np.zeros(3)
                if float(np.linalg.norm(turned)) > self.MEET_RAD:
                    turned = np.zeros(3)
            g = self._go[s.key] = {"t": now, "pos": pos, "rot": rot, "v": way[0], "w": way[1], "off": off, "turn": turned,
                                   "glide": glide, "for": other}
            g["moves"] = glide is not None or float(np.linalg.norm(way[0])) > 0.01 or float(np.linalg.norm(way[1])) > 0.05 or \
                float(np.linalg.norm(off)) > 2e-4 or float(np.linalg.norm(turned)) > 1e-3
            pos, rot = pos + off + (glide[0] if glide is not None else 0.0), fusion.turn(turned) @ rot
            w, x, y, z = calib.matrix_to_quat_wxyz(rot)
            q_xyzw = (x, y, z, w)
        self._put(s.key, other, pos, q_xyzw)
        self.sent[s.key] = self.sent.get(s.key, 0) + 1
        self.disabled.discard(s.key)

    def disable_stale(self, snapshot: Dict[str, PoseSample]) -> None:
        """Hide trackers from SteamVR that stopped sending (switched off)."""
        now = time.time()
        for key, s in snapshot.items():  # (long after its last pose: nothing of it is on the way any more)
            if now - s.t > STALE_DISABLE_SECONDS and key not in self.disabled and not self._stood_in(key, now):
                self._disable(self.index_for(key))
                self.disabled.add(key)

    def _stood_in(self, key: str, now: float) -> bool:
        spare = max((t for k, t in self.heard.items()
                     if str((self.cfg.get("names") or {}).get(k, "")).lower().startswith("spare")), default=0.0)
        return self.stands_for == key and now - spare < STALE_DISABLE_SECONDS

    def disable_all(self) -> None:
        for idx in set((self.cfg.get("trackers") or {}).values()):
            self._disable(int(idx))


def be_quick() -> None:
    """The hands come first: a game that takes the whole processor must not hold them up, and
    neither must another part of this app (Python lets one part run for 5 ms before the next)."""
    sys.setswitchinterval(0.001)
    if os.name == "nt":
        try:
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00008000)  # above normal, not more: SteamVR goes first
        except Exception:
            pass


def _to_rest(x: np.ndarray, v: np.ndarray, dt: float, w: float) -> tuple:
    """A shift that goes back to nothing, softly at both ends: (what is left of it, how fast it goes)."""
    b, e = v + w * x, np.exp(-w * dt)
    return (x + b * dt) * e, (v - w * b * dt) * e


def _slerp_xyzw(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if float(np.dot(a, b)) < 0:
        b = -b
    q = a * (1.0 - f) + b * f
    return q / (np.linalg.norm(q) or 1.0)


def headset_tracker(cfg: dict) -> Optional[str]:
    """The tracker strapped to the headset, if one is set."""
    for key, role in (cfg.get("roles") or {}).items():
        if role == "headset":
            return key
    return None


def _sim(d: dict) -> Tuple[float, np.ndarray, np.ndarray]:
    return (float(d.get("scale", 1.0)), np.array(d["rotation"], dtype=float),
            np.array(d["translation"], dtype=float))


def make_anchor(cfg: dict, key: str) -> Optional[dict]:
    """Snapshot of the headset tracker's calibration, taken when `key` was
    just calibrated. It ties `key`'s room map to the headset tracker's map,
    so later corrections of the headset tracker can be passed on to `key`."""
    ref = headset_tracker(cfg)
    h = (cfg.get("per_tracker_calibration") or {}).get(ref) if ref else None
    if not ref or ref == key or not h or h.get("device") != "hmd":
        return None
    return {"tracker": ref, "rotation": h["rotation"], "translation": h["translation"],
            "scale": h.get("scale", 1.0), "map_id": h.get("map_id")}


def anchor_ok(cfg: dict, own: Optional[dict]) -> bool:
    """True when `own` is tied to the current headset tracker and its map."""
    a = (own or {}).get("anchor")
    ref = headset_tracker(cfg)
    h = (cfg.get("per_tracker_calibration") or {}).get(ref) if ref else None
    if not a or a.get("tracker") != ref or not h or h.get("device") != "hmd":
        return False
    # a new map on the headset tracker breaks the link to it
    return a.get("map_id") is None or h.get("map_id") is None or int(a["map_id"]) == int(h["map_id"])


def effective_calibration(cfg: dict, key: str) -> Optional[dict]:
    """The calibration a tracker uses right now.

    With a tracker on the headset (continuous calibration), every other
    tracker follows it: the change of the headset tracker's calibration since
    `key` was calibrated (it is corrected live against the headset wherever
    you go) is applied to `key` as well. Hands are close to the head, so the
    correction made where your head is fits your hands too."""
    per = cfg.get("per_tracker_calibration") or {}
    own = per.get(key)
    if not own:
        return cfg.get("calibration")
    if not cfg.get("continuous_calibration", True) or not anchor_ok(cfg, own):
        return own
    a = own["anchor"]
    h = per[a["tracker"]]
    s_h, r_h, t_h = _sim(h)
    s_0, r_0, t_0 = _sim(a)
    s_k, r_k, t_k = _sim(own)
    d_r = r_h @ r_0.T
    f = s_h / max(s_0, 1e-6)
    out = dict(own)
    out["rotation"] = (d_r @ r_k).tolist()
    out["translation"] = (f * (d_r @ (t_k - t_0)) + t_h).tolist()
    out["scale"] = s_k * f
    out["following"] = "headset"
    return out


def needs_calibration(cfg: dict, s: PoseSample) -> bool:
    d = (cfg.get("per_tracker_calibration") or {}).get(s.key)
    if not d:
        return True
    old_map = d.get("map_id")
    return old_map is not None and s.map_id is not None and int(old_map) != int(s.map_id)


HAND_USES = [
    ("tracker", "Just a tracker"),
    ("glove", "Position for the ContactGlove"),
    ("controller", "Tracking for the controller"),
]


def hand_side(cfg: dict, key: str) -> Optional[str]:
    role = (cfg.get("roles") or {}).get(key, "")
    return role.split(":", 1)[1] if role.startswith("hand:") else None


def hand_use(cfg: dict, key: str) -> str:
    return (cfg.get("hand_use") or {}).get(key, "tracker") if hand_side(cfg, key) else "tracker"


def drives_controller(cfg: dict, key: str, cal: Optional["calib.Calibration"] = None) -> bool:
    """True when this tracker stands in for its hand's controller and was
    calibrated against that same controller (so its offset is known)."""
    side = hand_side(cfg, key)
    if not side or hand_use(cfg, key) != "controller":
        return False
    if cal is None:
        cal = calib.Calibration.from_dict((cfg.get("per_tracker_calibration") or {}).get(key))
    return cal is not None and cal.device == side


def steamvr_settings_file() -> Optional[Path]:
    try:
        vrpath = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
        for folder in json.loads(vrpath.read_text(encoding="utf-8")).get("config", []):
            f = Path(folder) / "steamvr.vrsettings"
            if f.exists():
                return f
    except Exception:
        pass
    return None


def contactglove_keys() -> Dict[str, List[str]]:
    """ContactGlove's "which device gives this glove its position" settings."""
    out: Dict[str, List[str]] = {"left": [], "right": []}
    f = steamvr_settings_file()
    try:
        section = json.loads(f.read_text(encoding="utf-8")).get("driver_diver-x_settings") or {}
    except Exception:
        return out
    for k in section:
        if k.startswith("contactglove_tracker_"):
            if k.endswith("_LEFT"):
                out["left"].append(k)
            elif k.endswith("_RIGHT"):
                out["right"].append(k)
    return out


def sync_hand_settings(cfg: dict) -> List[str]:
    """Point ContactGlove and SteamVR's tracking overrides at the hand
    trackers (or back to what they were). Returns what changed."""
    import openvr

    settings = openvr.VRSettings()

    def get(section: str, key: str) -> str:
        try:
            return settings.getString(section, key) or ""
        except Exception:
            return ""

    trackers = cfg.get("trackers") or {}
    glove_for: Dict[str, str] = {}
    overrides: Dict[str, str] = {}
    for key, idx in trackers.items():
        side, use = hand_side(cfg, key), hand_use(cfg, key)
        if side and use == "glove":
            glove_for.setdefault(side, f"VMT_{int(idx)}")
        if side and use == "controller":
            overrides[f"/devices/vmt/VMT_{int(idx)}"] = f"/user/hand/{side}"

    changed: List[str] = []
    backup = cfg.setdefault("glove_backup", {})
    gsec = "driver_diver-x_settings"
    for side, keys in contactglove_keys().items():
        for k in keys:
            cur = get(gsec, k)
            want = glove_for.get(side)
            if want and cur != want:
                if cur and not cur.startswith("VMT_"):
                    backup[k] = cur
                settings.setString(gsec, k, want)
                changed.append(f"{side} glove now follows {want}")
            elif not want and cur.startswith("VMT_"):
                old = backup.get(k, "")
                if old:
                    settings.setString(gsec, k, old)
                else:
                    settings.removeKeyInSection(gsec, k)
                changed.append(f"{side} glove back to {old or 'its default'}")
    for idx in set(int(v) for v in trackers.values()):
        path = f"/devices/vmt/VMT_{idx}"
        cur, want = get("TrackingOverrides", path), overrides.get(path, "")
        if want and cur != want:
            settings.setString("TrackingOverrides", path, want)
            changed.append(f"VMT_{idx} now tracks the {want.rsplit('/', 1)[-1]} controller")
        elif not want and cur:
            settings.removeKeyInSection("TrackingOverrides", path)
            changed.append(f"VMT_{idx} no longer tracks a controller")
    if changed:
        mark_dirty()
    return changed


def save_tracker_calibration(cfg: dict, s_key: str, res: "calib.Calibration",
                             map_id: Optional[int], device: str, voice: Optional[Voice]) -> None:
    res.map_id = map_id
    res.device = device
    how = HOW.get(device, device)
    d = res.to_dict()
    d["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M")
    anchor = make_anchor(cfg, s_key)
    if anchor:
        d["anchor"] = anchor
    cfg.setdefault("per_tracker_calibration", {})[s_key] = d
    cfg["calibration"] = d  # newest one also carries the axis conventions
    mark_dirty()
    name = name_for(cfg, s_key)
    extra = f", scale {res.scale:.3f}" if abs(res.scale - 1.0) >= 0.002 else ""
    if res.latency_ms is not None:
        extra += f", {res.latency_ms:.0f} ms delay compensated"
    log(f"{name} calibrated with the {how}: {res.pos_error_mm:.1f} mm / "
        f"{res.rot_error_deg:.1f} deg over {res.extent_m:.1f} m{extra}")
    if voice:
        voice.say(f"{name} calibrated.", key=f"calibrated-{s_key}", repeat_after=5)


class SteamVR:
    """Small wrapper around pyopenvr (background app: never starts SteamVR)."""

    def __init__(self):
        import openvr

        self.openvr = openvr
        try:
            self.vr = openvr.init(openvr.VRApplication_Background)
            steamvr_cameras.connected.set()
        except Exception as exc:
            raise RuntimeError("SteamVR is not running. Start SteamVR first, then try again.") from exc

    def close(self) -> None:
        try:
            with steamvr_cameras.LOCK:  # not while a camera picture is being read
                steamvr_cameras.connected.clear()
                self.openvr.shutdown()
        except Exception:
            pass

    def describe(self, idx: int) -> str:
        ov = self.openvr
        try:
            sysname = self.vr.getStringTrackedDeviceProperty(idx, ov.Prop_TrackingSystemName_String)
            model = self.vr.getStringTrackedDeviceProperty(idx, ov.Prop_ModelNumber_String)
            serial = self.vr.getStringTrackedDeviceProperty(idx, ov.Prop_SerialNumber_String)
            return f"{model} ({sysname}, {serial})"
        except Exception:
            return f"device {idx}"

    def devices(self) -> List[str]:
        ov = self.openvr
        out = []
        for i in range(ov.k_unMaxTrackedDeviceCount):
            cls = self.vr.getTrackedDeviceClass(i)
            if cls == ov.TrackedDeviceClass_Invalid:
                continue
            kind = {
                ov.TrackedDeviceClass_HMD: "headset",
                ov.TrackedDeviceClass_Controller: "controller",
                ov.TrackedDeviceClass_GenericTracker: "tracker",
                ov.TrackedDeviceClass_TrackingReference: "base station",
            }.get(cls, "other")
            out.append(f"  [{i}] {kind}: {self.describe(i)}")
        return out

    def find_controller(self, hand: str) -> int:
        ov = self.openvr
        if hand == "hmd":
            return ov.k_unTrackedDeviceIndex_Hmd
        role = ov.TrackedControllerRole_LeftHand if hand == "left" else ov.TrackedControllerRole_RightHand
        idx = self.vr.getTrackedDeviceIndexForControllerRole(role)
        def glove(i):  # its place comes from a tracker: calibrating by it would go round in circles
            return any("contactglove" in str(self.vr.getStringTrackedDeviceProperty(i, p)).lower()
                       for p in (ov.Prop_SerialNumber_String, ov.Prop_ModelNumber_String))

        if idx != ov.k_unTrackedDeviceIndexInvalid:
            if not glove(idx):
                return idx
            raise RuntimeError(f"The {hand} hand is a glove, not a controller.")
        for i in range(ov.k_unMaxTrackedDeviceCount):
            if self.vr.getTrackedDeviceClass(i) == ov.TrackedDeviceClass_Controller:
                sysname = self.vr.getStringTrackedDeviceProperty(i, ov.Prop_TrackingSystemName_String)
                if "vmt" not in sysname.lower() and "virtualmotion" not in sysname.lower() and not glove(i):
                    return i
        raise RuntimeError(f"No {hand} controller found in SteamVR. Turn the controller on.")

    def poses(self, indices: List[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        ov = self.openvr
        all_poses = self.vr.getDeviceToAbsoluteTrackingPose(
            ov.TrackingUniverseRawAndUncalibrated, 0, ov.k_unMaxTrackedDeviceCount
        )
        out = {}
        for idx in indices:
            p = all_poses[idx]
            if not p.bPoseIsValid or p.eTrackingResult != ov.TrackingResult_Running_OK:
                continue
            m = p.mDeviceToAbsoluteTracking
            mat = np.array([[m[r][c] for c in range(4)] for r in range(3)], dtype=float)
            out[idx] = (mat[:, :3], mat[:, 3])
        return out

    def pose(self, idx: int):
        return self.poses([idx]).get(idx)

    def quit_requested(self) -> bool:
        ov = self.openvr
        ev = ov.VREvent_t()
        while self.vr.pollNextEvent(ev):
            if ev.eventType == ov.VREvent_Quit:
                try:
                    self.vr.acknowledgeQuit_Exiting()
                except Exception:
                    pass
                return True
        return False


def gui_python() -> Path:
    """pythonw.exe next to the running python (no console window)."""
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return w if w.exists() else exe


def redirect_output_if_no_console() -> None:
    """pythonw has no console: send prints and errors to bridge.log instead."""
    out = sys.stdout
    if out is not None and (getattr(out, "isatty", lambda: False)() or os.name != "nt"):
        return
    log.echo = False
    f = log.file()
    if f is not None:
        sys.stdout = sys.stderr = f


def start_outside_steam(arguments: str, run=subprocess.run) -> bool:
    """Start this app again as a program of its own. Whatever SteamVR starts
    counts for Steam as a part of SteamVR: as long as the app then waits to
    turn the trackers off, Steam shows SteamVR as still running and won't start
    it again. Windows' own process service starts it apart from that."""
    def quoted(s) -> str:
        return "'" + str(s).replace("'", "''") + "'"

    line = f'"{gui_python()}" "{HERE / "utk_bridge.py"}" {arguments}'
    ps = (f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
          f"@{{CommandLine={quoted(line)}; CurrentDirectory={quoted(HERE)}}}; exit [int]$r.ReturnValue")
    try:
        r = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=20, capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0:
            return True
        print(f"could not start apart from Steam: {r.returncode} {(r.stderr or b'')[-300:]!r}")
    except Exception:
        traceback.print_exc()
    return False


def app_is_running() -> bool:
    """Another copy holds the port (without disturbing it)."""
    s = single_instance()
    if s is None:
        return True
    s.close()
    return False


def shortcut_icon() -> Path:
    """The icon under a name of its own: Windows keeps showing the old picture of a file name it knows."""
    data = (HERE / "ui" / "icon.ico").read_bytes()
    p = HERE / "ui" / f"icon-{zlib.crc32(data):08x}.ico"
    if not p.exists():
        for old in p.parent.glob("icon-*.ico"):
            old.unlink(missing_ok=True)
        p.write_bytes(data)
    return p


def ensure_shortcuts(cfg: dict) -> None:
    """Desktop + Start menu shortcut "Pixel Tracking": made once, and given the new icon when that changes."""
    if os.name != "nt":
        return
    try:
        icon = shortcut_icon()
    except OSError:
        traceback.print_exc()
        return
    made = f"{APP_NAME} {icon.stem}"
    if cfg.get("shortcuts_made") == made:
        return
    again = str(cfg.get("shortcuts_made") or "").startswith(APP_NAME)
    target = str(gui_python())
    args = f'"{HERE / "utk_bridge.py"}" app'
    ps = (
        "$w = New-Object -ComObject WScript.Shell; "
        "foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { "
        f"$new = Join-Path $d '{APP_NAME}.lnk'; $old = Join-Path $d 'Pixel Tracking.lnk'; "  # (its name before)
        "if (Test-Path $old) { Move-Item $old $new -Force }; "
        + ("if (-not (Test-Path $new)) { continue }; " if again else "")  # (one that was thrown away stays away)
        + "$s = $w.CreateShortcut($new); "
        f"$s.TargetPath = '{target}'; $s.Arguments = '{args}'; "
        f"$s.WorkingDirectory = '{HERE}'; $s.IconLocation = '{icon}'; "
        "$s.Description = 'VIVE Ultimate Trackers in SteamVR'; $s.Save() }"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=20,
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode:
            print(r.stderr.decode("utf-8", "replace"), flush=True)
            return
        cfg["shortcuts_made"] = made
        mark_dirty()
        log("The desktop icon is up to date." if again else 'Added "Pixel Tracking" to the desktop and Start menu.')
    except Exception:
        traceback.print_exc()


def write_manifest() -> Path:
    data = {
        "source": "builtin",
        "applications": [{
            "app_key": APP_KEY,
            "launch_type": "binary",
            "binary_path_windows": str(gui_python()),
            "arguments": f'"{HERE / "utk_bridge.py"}" app --autostarted --no-window',
            "is_dashboard_overlay": True,
            "strings": {"en_us": {
                "name": "Pixel Tracking",
                "description": "VIVE Ultimate Trackers in SteamVR without VIVE Hub",
            }},
        }],
    }
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return MANIFEST_PATH


def set_autostart(enable: bool) -> None:
    import openvr

    apps = openvr.VRApplications()
    apps.addApplicationManifest(str(write_manifest()), False)
    apps.setApplicationAutoLaunch(APP_KEY, bool(enable))


class VRLink:
    """One shared SteamVR connection: auto-calibration, autostart registration,
    and noticing when SteamVR closes."""

    RETRY_S = 5.0

    def __init__(self, cfg: dict, make_vr: Optional[Callable[[], object]] = None,
                 register_autostart: bool = True, on_connect: Optional[Callable[[], None]] = None):
        self.cfg = cfg
        self.on_connect = on_connect
        self.make_vr = make_vr or SteamVR
        self.vr = None
        self.next_try = 0.0
        self.register_autostart = register_autostart
        self.registered = False
        self.ever_connected = False
        self.lost_since: Optional[float] = None

    def get(self, now: Optional[float] = None):
        if self.vr is not None:
            return self.vr
        now = time.time() if now is None else now
        if now < self.next_try:
            return None
        self.next_try = now + self.RETRY_S
        try:
            self.vr = self.make_vr()
        except Exception:
            self.vr = None
            return None
        self.ever_connected = True
        self.lost_since = None
        if self.register_autostart and not self.registered:
            self.registered = True
            try:
                set_autostart(bool(self.cfg.get("start_with_steamvr", True)))
                if self.cfg.get("start_with_steamvr", True):
                    log("Registered with SteamVR: the bridge now starts and stops with SteamVR.")
            except Exception as exc:
                log(f"Could not register with SteamVR for autostart ({exc}).")
        if self.on_connect is not None:
            try:
                self.on_connect()
            except Exception:
                traceback.print_exc()
        return self.vr

    def close(self) -> None:
        if self.vr is not None:
            try:
                self.vr.close()
            except Exception:
                pass
        self.vr = None
        if self.ever_connected and self.lost_since is None:
            self.lost_since = time.time()

    def poll_quit(self, now: float) -> bool:
        vr = self.get(now)
        if vr is None:
            return False
        try:
            return bool(vr.quit_requested())
        except Exception:
            self.close()
            return False


# ------------------------------------------------------------ calibration
class CalibrationJob:
    """Manual calibration (button or key), run step by step from the engine
    loop so the trackers keep streaming and the window stays responsive."""

    def __init__(self, source: TrackerSource, cfg: dict, hand: str, seconds: float = 25.0,
                 countdown: float = 5.0, voice: Optional[Voice] = None, only_key: Optional[str] = None,
                 history: Optional["TrackHistory"] = None):
        self.source = source
        self.cfg = cfg
        self.hand = hand if hand in HOW else "right"
        self.seconds = float(seconds)
        self.countdown = float(countdown)
        self.voice = voice
        self.only_key = only_key
        self.phase = "waiting"  # waiting -> countdown -> moving -> done / failed
        self.message = "Waiting for SteamVR..."
        self.started = self.phase_t = time.time()  # (tests patch time.time)
        self.ctrl: Optional[int] = None
        self.data: Dict[str, Dict[str, list]] = {}
        self.history = history
        self.dev: List[tuple] = []  # (t, rot, pos) of the controller / headset
        self.finished_at: Optional[float] = None

    @property
    def active(self) -> bool:
        return self.phase in ("waiting", "countdown", "moving")

    def _end(self, phase: str, message: str) -> None:
        self.phase, self.message = phase, message
        self.finished_at = time.time()
        log(message)

    def cancel(self) -> None:
        if self.active:
            self._end("failed", "Calibration cancelled.")

    def info(self, now: float) -> dict:
        left = 0.0
        if self.phase == "countdown":
            left = self.countdown - (now - self.phase_t)
        elif self.phase == "moving":
            left = self.seconds - (now - self.phase_t)
        return {
            "phase": self.phase, "how": HOW[self.hand], "message": self.message,
            "seconds_left": max(0, int(np.ceil(left))),
            "progress": 0.0 if self.phase != "moving" else min(1.0, (now - self.phase_t) / self.seconds),
            "samples": {name_for(self.cfg, k): len(d["cp"]) for k, d in self.data.items()},
        }

    def tick(self, vr, now: float) -> None:
        if not self.active:
            return
        if vr is None:
            if now - self.started > 15:
                self._end("failed", "Calibration needs SteamVR running.")
            return
        if self.ctrl is None:
            try:
                self.ctrl = vr.find_controller(self.hand)
            except Exception as exc:
                self._end("failed", str(exc))
                return
        how = HOW[self.hand]
        if self.phase == "waiting":
            good = [s for s in self.source.snapshot().values()
                    if has_position(s.status) and now - s.t < 0.3]
            if good:
                self.phase, self.phase_t = "countdown", now
                if self.voice:
                    self.voice.say(f"Hold one tracker tight against the {how}.", repeat_after=1)
            elif now - self.phase_t > 90:
                self._end("failed", "No tracker has position. Let it see the room and try again.")
            else:
                self.message = "Waiting for a tracker with position..."
            return
        if self.phase == "countdown":
            left = self.countdown - (now - self.phase_t)
            self.message = f"Hold ONE tracker tight against the {how}. Starting in {max(1, int(np.ceil(left)))}..."
            if left <= 0:
                self.phase, self.phase_t = "moving", now
                self.message = "Move them together: slow figure-eights, tilt, roll, and a few steps."
                if self.voice:
                    self.voice.say("Go. Move them together slowly.", repeat_after=1)
            return
        # moving: collect samples
        cp = vr.pose(self.ctrl)
        if cp is not None:
            self.dev.append((now, cp[0], cp[1]))
            for s in self.source.snapshot().values():
                if self.history is not None:
                    self.history.add(s)
                if not has_position(s.status) or now - s.t > 0.05:
                    continue
                if self.only_key and s.key != self.only_key:
                    continue
                d = self.data.setdefault(s.key, {"cr": [], "cp": [], "tq": [], "tp": [], "map": s.map_id})
                d["cr"].append(cp[0])
                d["cp"].append(cp[1])
                d["tq"].append(s.quat_wxyz.copy())
                d["tp"].append(s.position.copy())
        if now - self.phase_t >= self.seconds + (LAGS_S[-1] if self.history is not None else 0.0):
            self._solve()

    def _solve(self) -> None:
        if self.history is not None:
            if self._solve_with_history():
                return
        self._solve_pairs()

    def _solve_with_history(self) -> bool:
        """Pair controller and tracker poses from the same moment (trackers
        report late) and measure that delay too."""
        end = self.phase_t + self.seconds
        dev = [x for x in self.dev if x[0] <= end]
        best_key, best_motion = None, 0.0
        for key in self.history.keys():
            if self.only_key and key != self.only_key:
                continue
            arrays = self.history.arrays(key)
            if arrays is None:
                continue
            ok, p, _ = TrackHistory.interp(arrays, np.array([x[0] for x in dev]))
            if ok.sum() < 50:
                continue
            motion = float(np.sum(np.std(p[ok], axis=0)))
            if motion > best_motion:
                best_key, best_motion = key, motion
        if best_key is None:
            return False
        best = solve_with_lag(dev, self.history.arrays(best_key))
        if best is None:
            return False
        result, lag = best
        if result.pos_error_mm >= 25:
            self._end("failed", f"Calibration too loose ({result.pos_error_mm:.0f} mm), not saved. "
                                "Hold the tracker tighter and move slower.")
            return True
        result.latency_ms = lag * 1000.0
        save_tracker_calibration(self.cfg, best_key, result, self.data.get(best_key, {}).get("map"),
                                 self.hand, self.voice)
        self.phase, self.finished_at = "done", time.time()
        self.message = (f"{name_for(self.cfg, best_key)} calibrated: {result.pos_error_mm:.1f} mm "
                        f"over {result.extent_m:.1f} m.")
        return True

    def _solve_pairs(self) -> None:
        best_key, best_motion = None, 0.0
        for key, d in self.data.items():
            if len(d["tp"]) < 50:
                continue
            motion = float(np.sum(np.std(np.asarray(d["tp"]), axis=0)))
            if motion > best_motion:
                best_key, best_motion = key, motion
        if best_key is None:
            self._end("failed", "Calibration: not enough samples. Keep the tracker tracking and try again.")
            return
        d = self.data[best_key]
        try:
            result = calib.solve(d["cr"], d["cp"], d["tq"], d["tp"])
        except calib.CalibrationError as exc:
            self._end("failed", f"Calibration failed: {exc}")
            return
        if result.pos_error_mm >= 25:
            self._end("failed", f"Calibration too loose ({result.pos_error_mm:.0f} mm), not saved. "
                                "Hold the tracker tighter and move slower.")
            return
        save_tracker_calibration(self.cfg, best_key, result, d["map"], self.hand, self.voice)
        self.phase, self.finished_at = "done", time.time()
        self.message = (f"{name_for(self.cfg, best_key)} calibrated: {result.pos_error_mm:.1f} mm "
                        f"over {result.extent_m:.1f} m.")


class TrackHistory:
    """The last ~25 s of every tracker's poses. Tracker poses reach the PC
    later than SteamVR's controller poses; with the history, calibration can
    pair each controller pose with the tracker pose from the same moment."""

    MAX_GAP_S = 0.08

    def __init__(self, seconds: float = 25.0):
        self.seconds = seconds
        self._d: Dict[str, deque] = {}
        self.motion: deque = deque(maxlen=400)  # every pose with its motion sensor's numbers, for the test recording
        self._turns: Dict[str, deque] = {}  # the last second of turns, also without a position
        self._broke: Dict[str, float] = {}  # when its own idea of where it is was last interrupted
        self._lock = threading.Lock()

    def turn_at(self, key: str, t: float) -> Optional[np.ndarray]:
        """How it was turned at one moment (to the nearest pose)."""
        with self._lock:
            d = self._turns.get(key)
            best = min(d, key=lambda x: abs(x[0] - t)) if d else None
        return best[1] if best is not None and abs(best[0] - t) < 0.1 else None

    def add(self, s: PoseSample) -> None:
        with self._lock:
            d = self._turns.setdefault(s.key, deque(maxlen=150))
            if not d or s.t > d[-1][0]:
                d.append((s.t, s.quat_wxyz.copy()))
                if s.motion is not None and s.motion[1] is not None:
                    self.motion.append((s.key, s.t, int(s.status), s.position, s.quat_wxyz, *s.motion))
        if not has_position(s.status):
            self._broke[s.key] = s.t
            return
        with self._lock:
            d = self._d.setdefault(s.key, deque())
            if d and s.t <= d[-1][0]:
                return  # already have it
            if not d or s.t - d[-1][0] > 0.3 or float(np.linalg.norm(s.position - d[-1][1])) > 0.15:
                self._broke[s.key] = s.t
            d.append((s.t, s.position.copy(), s.quat_wxyz.copy()))
            cutoff = s.t - self.seconds
            while d and d[0][0] < cutoff:
                d.popleft()

    def whole_since(self, key: str) -> float:
        """Since when it has known its own place without a gap or a leap."""
        return self._broke.get(key, 1e18)

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._d.keys())

    def last_time(self, key: str) -> float:
        with self._lock:
            d = self._d.get(key)
            return d[-1][0] if d else 0.0

    def arrays(self, key: str):
        with self._lock:
            data = list(self._d.get(key, ()))
        if len(data) < 2:
            return None
        return (np.array([x[0] for x in data]), np.array([x[1] for x in data]),
                np.array([x[2] for x in data]))

    def at(self, key: str, t: float):
        """(position, quaternion) at one moment, or None. Looks at the newest poses only."""
        with self._lock:
            d = self._d.get(key)
            if not d:
                return None
            last = None
            for i in range(len(d) - 1, max(len(d) - 120, -1), -1):
                x = d[i]
                if x[0] <= t:
                    break
                last = x
            else:
                return None
        if last is None:
            return (x[1], x[2]) if t - x[0] < 0.05 else None
        gap = last[0] - x[0]
        if gap > self.MAX_GAP_S:
            return None
        w = (t - x[0]) / max(gap, 1e-6)
        q1 = last[2] if float(np.dot(x[2], last[2])) >= 0 else -np.asarray(last[2])
        q = np.asarray(x[2]) * (1 - w) + np.asarray(q1) * w
        return np.asarray(x[1]) * (1 - w) + np.asarray(last[1]) * w, q / np.linalg.norm(q)

    @classmethod
    def interp(cls, arrays, times: np.ndarray):
        """Tracker pose at each time (linear / normalised-lerp). Returns
        (ok mask, positions, quaternions wxyz)."""
        t_arr, p_arr, q_arr = arrays
        times = np.asarray(times, dtype=float)
        i = np.searchsorted(t_arr, times)
        ok = (i > 0) & (i < len(t_arr))
        i = np.clip(i, 1, len(t_arr) - 1)
        t0, t1 = t_arr[i - 1], t_arr[i]
        ok &= (t1 - t0) < cls.MAX_GAP_S
        w = np.clip((times - t0) / np.maximum(t1 - t0, 1e-6), 0.0, 1.0)[:, None]
        p = p_arr[i - 1] * (1 - w) + p_arr[i] * w
        q0, q1 = q_arr[i - 1], q_arr[i]
        sign = np.where(np.sum(q0 * q1, axis=1, keepdims=True) < 0, -1.0, 1.0)
        q = q0 * (1 - w) + q1 * sign * w
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        return ok, p, q


LAGS_S = np.round(np.arange(0.0, 0.1201, 0.01), 3)  # tracker latencies tried


def solve_with_lag(dev: List[tuple], arrays, qf=None, pf=None, min_samples: int = 50,
                   lags=LAGS_S) -> Optional[Tuple["calib.Calibration", float]]:
    """Calibrate controller/headset poses `dev` [(t, rot, pos)] against a
    tracker history, trying several tracker latencies; returns the best fit
    and its latency in seconds."""
    if arrays is None or len(dev) < min_samples:
        return None
    t = np.array([x[0] for x in dev])
    rot = np.array([x[1] for x in dev])
    pos = np.array([x[2] for x in dev])
    best = None
    for lag in lags:
        ok, p, q = TrackHistory.interp(arrays, t + lag)
        if int(ok.sum()) < min_samples:
            continue
        try:
            res = calib.solve(rot[ok], pos[ok], q[ok], p[ok], quat_frames=qf, pos_frames=pf, max_pairs=1500)
        except calib.CalibrationError:
            continue
        if best is None or res.pos_error_mm < best[0].pos_error_mm:
            best = (res, float(lag))
            qf, pf = [res.quat_frame], [res.pos_frame]  # same conventions for the other lags
    return best


class AutoCalibrator:
    """Calibrates trackers by itself, with no key press or countdown.

    It keeps the last 20 s of poses of every tracker that has position and of
    the headset and both controllers. When a tracker has been moving rigidly
    together with one of them (held against a controller, strapped to it, or
    taped to the headset, and turned around a bit), the fit error is small and
    the result is saved for that tracker, including how late the tracker's
    poses arrive. Longer and wider movement (walking a few steps) replaces a
    small calibration with a better one. A tracker worn on the body or lying on
    a desk never fits a controller rigidly, so it is left alone.
    """

    WINDOWS_S = (20.0, 12.0, 6.0)  # tried longest first
    MIN_SAMPLES = 80
    SAMPLE_HZ = 20.0
    HEAD_S = 1.0  # the headset's own movement is followed as fast as the app runs, for the QR covers
    MAX_POS_MM = 20.0
    MAX_ROT_DEG = 8.0  # real trackers measure 4-5 degrees even when held tight
    MIN_TRACKER_TRAVEL_M = 0.15
    QUICK_LAG_S = 0.03  # first check at a typical latency, then search
    DEVICES = ("right", "left", "hmd")

    def __init__(self, source, cfg: dict, link: VRLink, voice: Optional[Voice] = None,
                 history: Optional[TrackHistory] = None):
        self.source = source
        self.cfg = cfg
        self.link = link
        self.voice = voice
        self.history = history or TrackHistory()
        self.devices: Dict[str, int] = {}
        self.next_sample = 0.0
        self.next_solve = 0.0
        self.next_dev_refresh = 0.0
        self.dev_hist: Dict[str, deque] = {}
        self._last_part: Dict[tuple, List[tuple]] = {}
        self.session_done: Dict[str, Tuple[float, float]] = {}  # key -> (error mm, extent m)
        self.enabled = bool(cfg.get("auto_calibration", True))
        self.cont: Optional["ContinuousCalibrator"] = None  # set by the engine
        self.markers = None  # the headset cameras watching for hand markers (set by the engine)
        self.room_cam = None  # a webcam that watches the covers too (set by the engine)
        self.head_saw: Dict[int, float] = {}  # body -> when the headset itself saw it last
        self._marker_wait: deque = deque()
        self._sights: List[tuple] = []  # since the last recording
        self.legs = None  # SlimeVR's trackers with a QR plate (set by the engine)
        self.head_hist: deque = deque()
        self.recorder = None  # set by the engine
        self.covers: Optional[fusion.Covers] = None  # trackers with a QR cover on them (set by the engine)
        self.last_out: Dict[str, tuple] = {}  # what SteamVR was last told (time, position)
        self.last_good: Optional[dict] = None  # each tracker's last own position (shared with the sender)
        self.marker_pose: Dict[str, tuple] = {}  # "marker4" -> (time, rotation, position in SteamVR)

    def _refresh_devices(self, vr) -> None:
        found = {}
        for name in self.DEVICES:
            try:
                found[name] = vr.find_controller(name)
            except Exception:
                pass
        self.devices = found

    def _frames(self):
        base = calib.Calibration.from_dict(self.cfg.get("calibration"))
        if base is None:
            return None, None
        return [base.quat_frame], [base.pos_frame]

    def tick(self, now: Optional[float] = None) -> None:
        if not self.enabled and not self.cfg.get("continuous_calibration", True):
            return
        now = time.time() if now is None else now
        vr = self.link.get(now)
        if vr is None:
            return
        if self.markers is not None:
            try:
                self._place_now(vr, now)
            except Exception:
                self.link.close()
                return
        if now >= self.next_sample:
            self.next_sample = now + 1.0 / self.SAMPLE_HZ
            try:
                self._sample(vr, now)
            except Exception:
                self.link.close()  # SteamVR went away; reconnect later
                return
        if self.enabled and now >= self.next_solve:
            self.next_solve = now + 1.0
            self._try_solve(now)

    def _place_now(self, vr, now: float) -> None:
        """QR sightings go straight to the trackers: every hundredth of a second counts."""
        idx = self.devices.get("hmd") if self.devices else None
        got = vr.poses([idx]).get(idx) if idx is not None else None
        if got is not None:
            self._head_leap(now, *got)
            self.head_hist.append((now, *got))
        self._found_themselves(now)
        while self.head_hist and now - self.head_hist[0][0] > self.HEAD_S:
            self.head_hist.popleft()
        sights = self.markers.take()
        self._marker_wait.extend(sights)
        if self.recorder is not None:
            self._sights += sights
        self._place_markers(now)
        if self.room_cam is not None:
            self._place_room_cam()

    LEAP_M, LEAP_MS, LEAP_GOES_ON_S = 0.12, 3.0, 0.15  # no head moves like that from one moment to the next
    def _found_themselves(self, now: float) -> None:
        """See Covers.found_itself."""
        c = self.covers
        if c is None or not any(f.kept is not None for f in c.fused.values()):
            return
        for key, (p_raw, _, good) in self._trackers_at(now - 0.02).items():
            if good and c.found_itself(key, now, p_raw):
                log(f"{name_for(self.cfg, key)} knows its place again.")

    leapt: Optional[Callable] = None  # (how far) set by the engine

    def _head_leap(self, now: float, rot, pos) -> None:
        """The headset lost its place (you walked past it, or it was dark) and finds it again: it leaps, and slides
        the rest. The trackers never lost theirs, so they would stay behind until their covers are seen."""
        if self.covers is None or self.leapt is None:
            return
        t0, _, p0 = self.head_hist[-1] if self.head_hist else (-1e9, None, None)
        dt, going = now - t0, now - getattr(self, "_leap_at", -1e9) < self.LEAP_GOES_ON_S
        if 0 < dt < 0.1:
            d = np.asarray(pos, float) - p0
            far = float(np.linalg.norm(d))
            if far > self.LEAP_MS * dt and (going or far > self.LEAP_M):
                if not going:
                    self._leap_sum = np.zeros(3)
                self._leap_at, self._leap_sum, going = now, self._leap_sum + d, True
                self.leapt(d)
                if getattr(self, "room_cam", None) is not None:
                    self.room_cam.moved(d)
        if not going and getattr(self, "_leap_sum", None) is not None:
            far, self._leap_sum = float(np.linalg.norm(self._leap_sum)), None
            raw = {k: x[0] for k, x in self._trackers_at(now - 0.02).items() if x[2]}
            back = self.covers.back_home(now, raw)
            log(f"The headset found its place again ({100 * far:.0f} cm off). The trackers went along"
                + (", back to exactly where they were." if back else "."))

    def _sample(self, vr, now: float) -> None:
        if not self.devices or now >= self.next_dev_refresh:
            self.next_dev_refresh = now + 5.0
            self._refresh_devices(vr)
        idx_to_name = {idx: name for name, idx in self.devices.items()}
        for i, (rot, pos) in vr.poses(list(idx_to_name)).items():
            d = self.dev_hist.setdefault(idx_to_name[i], deque())
            d.append((now, rot, pos))
        for s in self.source.snapshot().values():
            self.history.add(s)  # normally already there (fed at full rate)
        if self.markers is not None and self.recorder is not None:
            sights, self._sights = self._sights, []
            self.recorder.tick(now, sights, self.dev_hist, self.source.snapshot(), self.last_out,
                               lambda: self.cfg.get("per_tracker_calibration"), self.head_hist,
                               [self.history.motion.popleft() for _ in range(len(self.history.motion))],
                               self.legs.now(now) if self.legs is not None else None,
                               [self.room_cam.raw.popleft() for _ in range(len(self.room_cam.raw))] if getattr(self, "room_cam", None) is not None else ())
        cutoff = now - max(self.WINDOWS_S) - 1.0
        for d in self.dev_hist.values():
            while d and d[0][0] < cutoff:
                d.popleft()

    MAX_HEAD_TURN_DEG_S = 150.0  # turning the head faster than this smears the picture

    def _place_markers(self, now: float) -> None:
        """Marker sightings are relative to the headset: put each one where the
        headset was when its picture was taken."""
        hmd = self.head_hist
        while self._marker_wait and hmd:
            t, seen = self._marker_wait[0]
            if t > hmd[-1][0] and now - t < 0.5:
                return  # the headset pose after it is still to come
            self._marker_wait.popleft()
            after = next((i for i in range(len(hmd) - 1, 0, -1) if hmd[i - 1][0] <= t <= hmd[i][0]), None)
            if after is None or not seen.sure:
                continue
            (t0, r0, p0), (t1, r1, p1) = hmd[after - 1], hmd[after]
            gap = t1 - t0
            if gap <= 0 or gap > 0.15 or float(_angles_deg(r0, r1[None])[0]) / gap > self.MAX_HEAD_TURN_DEG_S:
                continue
            f = (t - t0) / gap
            rot, pos = _slerp_matrix(r0, r1, f), p0 * (1 - f) + p1 * f
            if self.legs is not None and seen.id in self.legs.PARTS:
                try:
                    self.legs.sight(seen.id, t, rot @ seen.rot, rot, now)
                except Exception:
                    log("SlimeVR correction error (see bridge.log); switched off until the next start.")
                    traceback.print_exc()
                    self.legs = None
                continue
            d = self.dev_hist.setdefault(f"marker{seen.id}", deque())
            if not d or t > d[-1][0]:
                d.append((t, rot @ seen.rot, rot @ seen.pos + pos))
                self.marker_pose[f"marker{seen.id}"] = d[-1]
                self.head_saw[seen.id] = t
                if self.covers is not None:
                    self.covers.head_rot = rot
                    try:
                        self.covers.sight(f"marker{seen.id}", *d[-1], self._trackers_at(t + fusion.Covers.LATE_S),
                                          ray=None if self._exact(seen) else rot @ seen.pos)
                    except Exception:
                        log("QR cover tracking error (see bridge.log).")
                        traceback.print_exc()

    shown: Optional[Callable[[str], Optional[tuple]]] = None  # where the games see a tracker: (time, place)

    def expected_covers(self, t: float) -> dict:
        """Where the hand covers should be in a picture taken at t: body -> (tilt, place, how
        far off that may be), as the headset sees it. (Asked by the camera thread.)"""
        c, hmd = self.covers, list(self.head_hist)
        if c is None or len(hmd) < 2:
            return {}
        i = min(range(len(hmd)), key=lambda n: abs(hmd[n][0] - t))
        if abs(hmd[i][0] - t) > 0.1:
            return {}
        _, rh, ph = hmd[i]
        return {b: (rh.T @ x["rot"], rh.T @ (x["pos"] - ph), x["off"]) for b, x in self.covers_in_room(t).items()}

    def up_in_headset(self, t: float) -> Optional[np.ndarray]:
        """Which way is up, in the headset's own axes, in a picture taken at t."""
        hmd = list(self.head_hist)
        x = min(hmd, key=lambda h: abs(h[0] - t)) if hmd else None
        return x[1].T @ np.array([0.0, 1.0, 0.0]) if x is not None and abs(x[0] - t) < 0.1 else None

    def covers_in_room(self, t: float) -> dict:
        """The same in the room: body -> its tilt, its place, how far off that may be, whether its tracker
        has a position, and how long ago the headset saw it."""
        c = self.covers
        if c is None:
            return {}
        per, out = self.cfg.get("per_tracker_calibration") or {}, {}
        for key, (p_raw, r_raw, good) in self._trackers_at(t + fusion.Covers.LATE_S).items():
            f, cover = c.fused.get(key), c.on.get(key)
            if f is not None and f.rot is not None and cover is not None:
                rot, pos, scale, mount, off = f.rot, f.pos, f.scale, f.mount, 0.05 + 0.01 * min(t - f.t, 5.0)
            else:  # (not seen since the start: as it was last time)
                d = per.get(key) or {}
                cover = d.get("device")
                if cover not in c.covers or cover in c.on.values() or key in c.on or key in c.doubt:
                    continue
                rot, pos, scale, mount, off = np.array(d["rotation"], float), np.array(d["translation"], float), \
                    float(d["scale"]), c.mount(cover), 0.10
            r = rot @ r_raw
            p = scale * (rot @ p_raw) + pos
            sure = bool(good) and not c.unsure(key)
            now = self.shown(key) if self.shown is not None and not sure else None
            if now is not None and t - now[0] < 1.0:
                p, off = np.asarray(now[1], float), 0.10  # lost: where it is held for now
            body = int(cover[6:])
            own, wrong = c.by_eyes(key, t, p_raw)
            out[body] = {"rot": r @ mount[0], "pos": p + r @ mount[1], "off": off,
                         "good": sure and f is not None,
                         "since": t - self.head_saw.get(body, -1e9),
                         "own": p + r @ mount[1] if own is None else own + r @ mount[1], "drift": wrong}
        return out

    @staticmethod
    def _exact(seen) -> bool:
        """Did both cameras read its code? Only then its distance is right too. (The pattern around it has no corners.)"""
        corners = getattr(seen, "corners", None)
        return getattr(seen, "cams", 2) == 2 and (corners is None or all(corners))

    def _place_room_cam(self) -> None:
        """What the webcam saw, for the covers that the headset doesn't see right now."""
        import roomcam

        for t, body, place, spread, _ in self.room_cam.take():
            x = self.covers_in_room(t).get(body)
            if x is None or self.covers is None or x["since"] < 0.4:
                continue
            if not x["good"] and float(np.sqrt(np.linalg.eigvalsh(spread)[-1])) > 0.25:
                continue
            pos = roomcam.blend(x["own"], x["drift"], place, spread) if x["good"] else np.asarray(place, float)
            try:
                self.covers.sight(f"marker{body}", t, x["rot"], pos, self._trackers_at(t + fusion.Covers.LATE_S), rough=True)
            except Exception:
                log("Room camera error (see bridge.log).")
                traceback.print_exc()

    def _trackers_at(self, t: float) -> dict:
        """Every tracker's own pose at that moment: name -> (position, rotation, has a position)."""
        out = {}
        for key, s in self.source.snapshot().items():
            if t - s.t > 0.3:
                continue
            q = p = None
            good = has_position(s.status)
            if good:
                got = self.history.at(key, t)
                if got is None:
                    continue
                p, q = got
            else:
                last = (self.last_good or {}).get(key, s.position)  # (the same one the sender uses)
                turned = self.history.turn_at(key, t)
                p, q = last, s.quat_wxyz if turned is None else turned
            q = np.array([q[0], -q[1], -q[2], q[3]])
            out[key] = (np.asarray(p, float), calib.quat_wxyz_to_matrix(q), good)
        return out

    def _candidate(self, key: str, dev: str, arrays, now: float, qf, pf):
        samples = [x for x in self.dev_hist.get(dev, ()) if x[0] <= now - LAGS_S[-1]]
        for win in self.WINDOWS_S:
            part = [x for x in samples if x[0] >= now - win]
            if len(part) < self.MIN_SAMPLES or part[-1][0] - part[0][0] < 0.8 * (win - LAGS_S[-1]):
                continue
            ok, p, _ = TrackHistory.interp(arrays, np.array([x[0] for x in part]) + self.QUICK_LAG_S)
            if ok.sum() < self.MIN_SAMPLES:
                continue
            pp = p[ok]
            if float(np.linalg.norm(pp.max(axis=0) - pp.min(axis=0))) < self.MIN_TRACKER_TRAVEL_M:
                return None  # tracker not moving: nothing to learn
            quick = solve_with_lag(part, arrays, qf, pf, self.MIN_SAMPLES, lags=[self.QUICK_LAG_S])
            if quick is None or quick[0].pos_error_mm > 2.0 * self.MAX_POS_MM:
                continue  # not moving together with this device
            best = solve_with_lag(part, arrays, [quick[0].quat_frame], [quick[0].pos_frame], self.MIN_SAMPLES)
            if best is None:
                continue
            res, lag = best
            if res.pos_error_mm <= self.MAX_POS_MM and res.rot_error_deg <= self.MAX_ROT_DEG:
                res.latency_ms = lag * 1000.0
                self._last_part[(key, dev)] = part
                return res
        return None

    def saved_error_mm(self, key: str, dev: str, part: List[tuple], arrays) -> Optional[float]:
        """How far off the saved calibration is right now, measured on the
        same movement (only when it was made against this same device)."""
        cur = calib.Calibration.from_dict((self.cfg.get("per_tracker_calibration") or {}).get(key))
        if cur is None or cur.device != dev or not part:
            return None
        lag = (cur.latency_ms if cur.latency_ms is not None else 30.0) / 1000.0
        t = np.array([x[0] for x in part])
        ok, p, q = TrackHistory.interp(arrays, t + lag)
        if ok.sum() < 20:
            return None
        dev_pos = np.array([x[2] for x in part])[ok]
        pred = np.array([cur.apply_device(pi, qi)[0] for pi, qi in zip(p[ok], q[ok])])
        return float(np.sqrt(np.mean(np.sum((pred - dev_pos) ** 2, axis=1)))) * 1000.0

    def _try_solve(self, now: float) -> None:
        qf, pf = self._frames()
        best: Dict[str, tuple] = {}
        snap = self.source.snapshot()
        for key in self.history.keys():
            if now - self.history.last_time(key) > 1.5:
                continue  # not tracking right now
            arrays = self.history.arrays(key)
            if arrays is None:
                continue
            if self.covers is not None and key in self.covers.on:
                continue  # kept right by its QR cover all the time
            on_head = key == headset_tracker(self.cfg)
            saved_dev = ((self.cfg.get("per_tracker_calibration") or {}).get(key) or {}).get("device")
            for dev in list(self.dev_hist):
                if is_marker(dev) and self.covers is not None:
                    continue  # covers have their own, better way; flat codes are fixed points of the room
                if on_head and dev != "hmd":
                    continue
                if not is_marker(dev) and is_marker(saved_dev) and self.dev_hist.get(saved_dev):
                    continue  # it has a marker, and the headset saw it a moment ago: better than a controller
                if self.covers is not None and self.covers.uses_cover(key, now):
                    continue
                if hand_use(self.cfg, key) == "controller" and hand_side(self.cfg, key) == dev and \
                        drives_controller(self.cfg, key):
                    continue  # that controller's pose comes from this tracker now
                res = self._candidate(key, dev, arrays, now, qf, pf)
                if res is not None and (key not in best or (not is_marker(dev), res.pos_error_mm) <
                                        (not is_marker(best[key][0]), best[key][1].pos_error_mm)):
                    s = snap.get(key)
                    best[key] = (dev, res, s.map_id if s else None, arrays)
        for key, (dev, res, map_id, arrays) in best.items():
            live = self.cont.following(key, now) if self.cont is not None and self.cont.enabled else None
            saved_m = float(((self.cfg.get("per_tracker_calibration") or {}).get(key) or {}).get("extent_m", 0.0))
            if live is not None and live["device"] == dev and res.extent_m < 1.5 * max(saved_m, 0.8):
                continue  # already corrected live against it: a full recalibration would only fight that
            drifted = False
            if key in self.session_done or (self.cfg.get("per_tracker_calibration") or {}).get(key):
                err = self.saved_error_mm(key, dev, self._last_part.get((key, dev), []), arrays)
                drifted = err is not None and err > max(2.0 * res.pos_error_mm, res.pos_error_mm + 8.0)
                if drifted:
                    log(f"{name_for(self.cfg, key)} had drifted {err:.0f} mm; recalibrating.")
            saved = (self.cfg.get("per_tracker_calibration") or {}).get(key) or {}
            wrong_device = key == headset_tracker(self.cfg) and saved.get("device") != "hmd"
            upgrade = is_marker(dev) and saved.get("device") != dev
            if not drifted and not wrong_device and not upgrade and not self._better(key, res):
                continue
            save_tracker_calibration(self.cfg, key, res, map_id, dev, self.voice)
            self.session_done[key] = (res.pos_error_mm, res.extent_m)

    def _better(self, key: str, res: "calib.Calibration") -> bool:
        prev = self.session_done.get(key)
        if prev is None or self._moved(key, res):
            return True
        err, extent = prev
        if res.pos_error_mm < 0.8 * err:
            return True
        # covered a much bigger area with about the same accuracy -> steadier far away
        return res.extent_m > 1.5 * max(extent, 0.2) and res.pos_error_mm <= max(1.3 * err, err + 3.0)

    def _moved(self, key: str, res: "calib.Calibration") -> bool:
        """True when the new fit disagrees with the saved one (the tracker
        rebuilt its map), so the saved one is wrong now whatever its error."""
        cur = calib.Calibration.from_dict((self.cfg.get("per_tracker_calibration") or {}).get(key))
        if cur is None:
            return True
        shift = float(np.linalg.norm(cur.translation - res.translation))
        turn = float(np.degrees(np.linalg.norm(calib.rotvec_from_matrix(cur.rotation @ res.rotation.T))))
        return shift > 0.05 or turn > 5.0


def _mean_rotation(rs: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rs.sum(axis=0))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _angles_deg(a: np.ndarray, rs: np.ndarray) -> np.ndarray:
    tr = np.einsum("ij,nij->n", a, rs)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _slerp_matrix(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    rv = calib.rotvec_from_matrix(b @ a.T)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-9:
        return a
    k = rv / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    step = np.eye(3) + np.sin(theta * f) * kx + (1 - np.cos(theta * f)) * kx @ kx
    return step @ a


class ContinuousCalibrator:
    """Continuous calibration, like Space Calibrator's continuous mode.

    A one-time calibration is exact where it was made, but the tracker's room
    map and the headset's never match perfectly, so 1-2 m away the trackers
    sit a few cm off. Here, five times a second, each tracker that moves
    rigidly with the device it was calibrated against (a controller it is
    strapped to, or the headset for the tracker on the headset) is corrected
    using the last 1.5 seconds, i.e. where you are right now. The correction
    eases in, so nothing jumps. Controllers count only while they are in
    front of the headset (out of view they guess their position).

    The tracker on the headset is always moving with it, so it is corrected
    all the time, and every other tracker follows its correction (see
    effective_calibration). A tracker whose room map was rebuilt is lined up
    again by itself, as long as its mounting didn't change.
    """

    UPDATE_S = 0.2
    WINDOW_S = 1.5
    MIN_SAMPLES = 12
    MIN_TRAVEL_M = 0.08
    MIN_TURN_DEG = 20.0
    MAX_POS_SPREAD_MM = 25.0
    MAX_ROT_SPREAD_DEG = 8.0  # real trackers scatter about 3-4 degrees
    VIEW_DEG = 85.0  # controllers are trusted only this close to where the headset looks
    EASE = 0.4  # share of the remaining offset corrected per update (~0.5 s to settle)
    EASE_ROT = 0.1
    BIG_DEG = 10.0  # bigger than this (or BIG_M) = the tracker's map changed: line up at once
    BIG_M = 0.25
    SAVE_EVERY_S = 20.0

    def __init__(self, cfg: dict, auto: "AutoCalibrator", history: TrackHistory, source=None,
                 voice: Optional[Voice] = None):
        self.cfg = cfg
        self.auto = auto
        self.history = history
        self.source = source
        self.voice = voice
        self.next_update = 0.0
        self.last_save = 0.0
        self.info: Dict[str, dict] = {}  # key -> {"device", "t", "err_mm"}
        self.attached: Dict[str, bool] = {}  # last seen moving together with its device
        self._noted: Dict[str, float] = {}
        self.rooms: Dict[str, RoomMap] = {}
        for k, d in (cfg.get("room_maps") or {}).items():
            try:
                self.rooms[k] = RoomMap(d)
            except Exception:
                traceback.print_exc()
        self._learn: Dict[str, deque] = {}  # spots waiting to be learned (dropped if it comes off)
        self._before: Dict[str, deque] = {}  # calibrations of the last seconds, to undo the pull-off
        self._rooms_dirty = False
        self._pending: Dict[str, tuple] = {}  # big jump seen, waiting for it to settle

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("continuous_calibration", True))

    def tick(self, now: Optional[float] = None) -> None:
        if not self.enabled:
            return
        now = time.time() if now is None else now
        if now < self.next_update:
            return
        self.next_update = now + self.UPDATE_S
        per = self.cfg.get("per_tracker_calibration") or {}
        ref = headset_tracker(self.cfg)
        keys = sorted(per, key=lambda k: k != ref)  # the headset tracker first: the others build on it
        for key in keys:
            if now - self.history.last_time(key) > 1.0 or "x_rotation" not in per[key]:
                continue  # not tracking, or calibrated by a version that didn't measure the mounting
            cal = calib.Calibration.from_dict(effective_calibration(self.cfg, key))
            if getattr(self.auto, "covers", None) is not None and (key in self.auto.covers.on or cal is not None and is_marker(cal.device)):
                continue  # its QR cover does this, faster
            if cal is None or not cal.device or drives_controller(self.cfg, key, cal):
                continue  # (SteamVR hides the own position of a controller a tracker stands in for)
            try:
                self._update(key, cal, now, ref)
            except Exception:
                log("Continuous calibration error (see bridge.log).")
                traceback.print_exc()
        self._tie_to_headset(per, ref, now)
        if now - self.last_save > self.SAVE_EVERY_S and any(now - i["t"] < self.SAVE_EVERY_S for i in self.info.values()):
            self.last_save = now
            self.save_rooms()
            mark_dirty()

    def _tie_to_headset(self, per: dict, ref: Optional[str], now: float) -> None:
        """Once the headset tracker has followed the headset for a few
        seconds, tie every other calibrated tracker to it (from then on they
        get its live corrections)."""
        i = self.info.get(ref) if ref else None
        if i is None or now - i["t"] > 1.0 or i.get("count", 0) < 25:
            return
        for key, d in per.items():
            if key == ref or anchor_ok(self.cfg, d):
                continue
            anchor = make_anchor(self.cfg, key)
            if anchor:
                d = dict(d)
                d["anchor"] = anchor
                per[key] = d
                log(f"{name_for(self.cfg, key)} now follows the headset tracker live.")
                mark_dirty()

    def following(self, key: str, now: Optional[float] = None) -> Optional[dict]:
        now = time.time() if now is None else now
        i = self.info.get(key)
        return i if i is not None and now - i["t"] < 5.0 else None

    def _in_view(self, ctrl, hmd) -> bool:
        if hmd is None:
            return False
        v = ctrl[2] - hmd[2]
        dist = float(np.linalg.norm(v))
        if not 0.15 <= dist <= 1.3:
            return False
        fwd = -hmd[1][:, 2]
        return float(v @ fwd) / dist >= np.cos(np.radians(self.VIEW_DEG))

    def _note(self, key: str, now: float, text: str, every: float = 3.0) -> None:
        """What live correction is doing, for bridge.log (not more than every few seconds)."""
        if now - self._noted.get(key, -1e9) >= every:
            self._noted[key] = now
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  live {name_for(self.cfg, key)}: {text}", flush=True)

    def _update(self, key: str, cal: "calib.Calibration", now: float, ref: Optional[str]) -> None:
        dev = cal.device
        lag = (cal.latency_ms if cal.latency_ms is not None else 30.0) / 1000.0
        part = [x for x in self.auto.dev_hist.get(dev, ()) if now - self.WINDOW_S - lag <= x[0] <= now - lag - 0.01]
        seen = len(part)
        if dev != "hmd" and not is_marker(dev):  # (a marker is only there when the headset sees it)
            hmd = {x[0]: x for x in self.auto.dev_hist.get("hmd", ())}
            part = [x for x in part if self._in_view(x, hmd.get(x[0]))]
        if len(part) < self.MIN_SAMPLES:
            self._note(key, now, f"waiting, {HOW.get(dev, dev)} " + (
                "not tracked" if seen < self.MIN_SAMPLES else "not in front of the headset"))
            return
        arrays = self.history.arrays(key)
        if arrays is None:
            return
        ts = np.array([x[0] for x in part])
        ok, p_b, q_b = TrackHistory.interp(arrays, ts + lag)
        if ok.sum() < self.MIN_SAMPLES:
            self._note(key, now, "waiting, gaps in the tracker's data")
            return
        ts = ts[ok]
        r_a = np.array([x[1] for x in part])[ok]
        p_a = np.array([x[2] for x in part])[ok]
        p_b, q_b = p_b[ok], q_b[ok]
        qb = np.concatenate([q_b[:, :1], q_b[:, 1:] @ cal.quat_frame.T], axis=1)
        r_b = calib.quats_to_matrices(qb)
        pb = p_b @ cal.pos_frame.T
        travel = float(np.linalg.norm(p_b.max(axis=0) - p_b.min(axis=0)))
        dev_travel = float(np.linalg.norm(p_a.max(axis=0) - p_a.min(axis=0)))
        turn = float(np.max(_angles_deg(np.eye(3), np.einsum("ij,njk->nik", r_b[0].T, r_b))))
        moving = travel >= self.MIN_TRAVEL_M or turn >= self.MIN_TURN_DEG
        # orientation: R = R_device * R_X^T * R_tracker^T for every sample
        r_i = np.einsum("nij,kj,nlk->nil", r_a, cal.x_rotation, r_b)
        r_fit = _mean_rotation(r_i)
        rot_spread = float(np.sqrt(np.mean(_angles_deg(r_fit, r_i) ** 2)))
        x = ts - ts[-1]
        design = np.stack([x, np.ones_like(x)], axis=1)

        def translation(rot):
            """(translation now, how fast it shifts per window, scatter mm). The
            maps differ in scale, so while walking the translation slides
            steadily: that is the error to follow, not a loose tracker."""
            t_i = p_a - cal.scale * (pb @ rot.T) - np.einsum("ij,njk,k->ni", rot, r_b, cal.x_offset)
            c, *_ = np.linalg.lstsq(design, t_i, rcond=None)
            scatter = float(np.sqrt(np.mean(np.sum((t_i - design @ c) ** 2, axis=1)))) * 1000.0
            slide = float(np.linalg.norm(c[0])) * float(x[-1] - x[0])
            if slide < 0.02:
                return np.median(t_i, axis=0), slide, scatter
            return c[1], slide, scatter

        t_full, slide, scatter = translation(r_fit)
        centre = pb[-1]
        rot_off = float(_angles_deg(cal.rotation, r_fit[None])[0])
        off = float(np.linalg.norm(cal.scale * ((r_fit - cal.rotation) @ centre) + t_full - cal.translation))
        info = f"{off * 1000:.0f} mm / {rot_off:.1f} deg off, scatter {scatter:.0f} mm / {rot_spread:.1f} deg"
        rigid = (rot_spread <= self.MAX_ROT_SPREAD_DEG and scatter <= self.MAX_POS_SPREAD_MM
                 and slide <= 0.04 + 0.15 * max(travel, dev_travel))
        if moving:
            if self.attached.get(key) and not rigid:
                self._came_off(key, now)
            self.attached[key] = rigid
            if not rigid:
                self._note(key, now, f"paused, not moving together ({info}, slide {slide * 1000:.0f} mm)")
                return
        elif not self.attached.get(key):
            self._note(key, now, "waiting for movement")
            return
        big = rot_off > self.BIG_DEG or off > self.BIG_M
        if big:
            # its map changed: line up at once, but only on clear, rigid movement
            if rot_spread > 4.0 or scatter > 12.0 or (travel < 0.12 and turn < 25.0):
                self._note(key, now, f"far off, but the movement isn't clear enough to line up ({info})")
                self._pending.pop(key, None)
                return
            # and only once it has settled: a tracker that is still finding its
            # place slides, and lining up with it then would lock in a wrong spot
            since = self._pending.get(key)
            if slide > 0.05 or since is None or float(np.linalg.norm(
                    cal.scale * ((r_fit - since[1]) @ centre) + t_full - since[2])) > 0.08:
                self._pending[key] = (now, r_fit, t_full)
                return
            if now - since[0] < 1.2:
                return
            self._pending.pop(key, None)
            rot, t_new = r_fit, t_full
        else:
            rot = _slerp_matrix(cal.rotation, r_fit, self.EASE_ROT if moving else 0.0)
            t_fit, _, _ = translation(rot)
            # ease the position where the tracker is now (not at the map's origin)
            here_old = cal.scale * (cal.rotation @ centre) + cal.translation
            here_fit = cal.scale * (rot @ centre) + t_fit
            t_new = here_old + self.EASE * (here_fit - here_old) - cal.scale * (rot @ centre)
        self._note(key, now, f"correcting, {info}")
        self._learn_spot(key, cal, now, big, off, scatter, centre, rot, t_new)
        self._store(key, cal, rot, t_new, now, ref, big)
        prev = self.info.get(key)
        count = prev["count"] + 1 if prev is not None and now - prev["t"] < 2.0 and not big else 1
        self.info[key] = {"device": dev, "t": now, "err_mm": off * 1000.0, "count": count}

    KEEP_S = 2.5  # what was learned in the last seconds before it came off is not trusted

    def _learn_spot(self, key: str, cal, now: float, big: bool, off: float, scatter: float,
                    raw: np.ndarray, rot, t_new) -> None:
        old = (self.cfg.get("per_tracker_calibration") or {}).get(key)
        if big:
            self._learn.pop(key, None)
            self._before.pop(key, None)
            return
        before = self._before.setdefault(key, deque())
        before.append((now, old))
        while len(before) > 1 and now - before[1][0] > self.KEEP_S:
            before.popleft()
        if not self.cfg.get("room_memory", True):
            return
        wait = self._learn.setdefault(key, deque())
        if off < 0.06 and scatter < 20.0:
            wait.append((now, raw.copy(), cal.scale * (rot @ raw) + t_new, rot.copy()))
        while wait and now - wait[0][0] > self.KEEP_S:
            _, r, true, ro = wait.popleft()
            self._remember(key, r, true, ro)

    def _came_off(self, key: str, now: float) -> None:
        """Taken off its controller: pulling it off dragged the correction
        along for a moment, so go back to the one from just before."""
        self._learn.pop(key, None)
        before = self._before.pop(key, None)
        if before and before[0][1] is not None and now - before[-1][0] < 1.5:
            self.cfg["per_tracker_calibration"][key] = dict(before[0][1])
        self.info.pop(key, None)

    def room_ready(self, key: str) -> Optional[RoomMap]:
        room = self.rooms.get(key)
        return room if room is not None and self.cfg.get("room_memory", True) and room.ready() else None

    def learn_here(self, key: str, raw, true, rot) -> None:
        """One more place where the tracker was seen by its QR cover."""
        now = time.time()
        dev = ((self.cfg.get("per_tracker_calibration") or {}).get(key) or {}).get("device")
        self.info[key] = {"device": dev, "t": now, "err_mm": 0.0, "count": 1}
        if self.cfg.get("room_memory", True):
            self._remember(key, raw, true, rot)

    def _remember(self, key: str, raw, true, rot) -> None:
        snap = self.source.snapshot().get(key) if self.source is not None else None
        room = self.rooms.setdefault(key, RoomMap())
        n = len(room.cells)
        what = room.add(raw, true, rot, snap.map_id if snap is not None else None)
        if what == "reset":
            log(f"{name_for(self.cfg, key)}: the room starts from another point now; lining the learned spots up.")
        elif what == "recovered":
            log(f"{name_for(self.cfg, key)}: {room.spots()} spots of the room are back.")
        elif len(room.cells) != n and len(room.cells) % 10 == 0:
            log(f"{name_for(self.cfg, key)}: {len(room.cells)} spots of the room learned.")
        self._rooms_dirty = True

    def room_for(self, key: str) -> Optional[RoomMap]:
        """The room memory to use right now (None while it is corrected live)."""
        room = self.rooms.get(key)
        if room is None or not self.cfg.get("room_memory", True) or not room.ready():
            return None
        i = self.info.get(key)
        if i is not None and time.time() - i["t"] < 1.0:
            return None
        return room

    def forget_room(self, key: str) -> None:
        self.rooms.pop(key, None)
        self._learn.pop(key, None)
        (self.cfg.get("room_maps") or {}).pop(key, None)
        mark_dirty()

    def save_rooms(self) -> None:
        if self._rooms_dirty:
            self._rooms_dirty = False
            self.cfg["room_maps"] = {k: r.to_dict() for k, r in self.rooms.items()}
            mark_dirty()

    def _store(self, key: str, cal: "calib.Calibration", rot, t_new, now: float, ref: Optional[str],
               big: bool) -> None:
        per = self.cfg.setdefault("per_tracker_calibration", {})
        old = per.get(key) or {}
        cal.rotation, cal.translation = rot, t_new
        d = cal.to_dict()
        d["calibrated_at"] = old.get("calibrated_at", time.strftime("%Y-%m-%d %H:%M"))
        d["map_id"] = old.get("map_id")
        name = name_for(self.cfg, key)
        if big:
            snap = self.source.snapshot().get(key) if self.source is not None else None
            if snap is not None and snap.map_id is not None:
                d["map_id"] = snap.map_id
            log(f"{name}: room map changed; lined up again with the {HOW.get(cal.device, cal.device)}.")
            if self.voice:
                self.voice.say(f"{name} lined up again.", key=f"realign-{key}", repeat_after=30)
            if key == ref:  # the others were tied to its old map
                for k, other in per.items():
                    if k != key and other.get("anchor", {}).get("tracker") == key:
                        other.pop("anchor", None)
        if key != ref:
            anchor = make_anchor(self.cfg, key)
            if anchor:
                d["anchor"] = anchor
        per[key] = d  # a new dict: the sender picks it up and slides to it
        if key not in self.info:
            log(f"{name}: continuous calibration running (following the {HOW.get(cal.device, cal.device)}).")


# ------------------------------------------------------------ caretaking
class Caretaker:
    """Fixes the usual tracker problems without the user:
    * a tracker that is connected but sends nothing missed what it was told on
      connecting -> tell it again, and say so if that doesn't help (the remote
      restart command left real trackers silent);
    * a tracker without position for a long time while being moved around
      (its map is broken) -> throw its map away and ask for a power cycle;
    * a tracker whose serial number has not arrived yet -> ask again;
    * a tracker that built a new map and tracks well -> ask it to keep (save)
      the map, so next session it finds its position straight away."""

    def __init__(self, source: TrackerSource, cfg: dict, voice: Voice):
        self.source = source
        self.cfg = cfg
        self.voice = voice
        self.serial_asked = [0.0] * 5
        self.serial_tries = [0] * 5
        self.restarted: Dict[int, float] = {}
        self.maps: Dict[int, Optional[str]] = {}
        self.set_up: Dict[int, int] = {}  # how often a silent slot was set up again
        self.track: Dict[str, dict] = {}
        self.map_saved: Dict[str, float] = {}
        self.no_room: Dict[str, float] = {}
        self.blind: Dict[str, bool] = {}
        self.let_go: set = set()
        self.landed: Callable = lambda key, host, all_of_them: None  # (set by the engine)
        self.busy: Callable[[], bool] = lambda: False  # (set by the engine: a room sweep is running)

    def tick(self, now: float) -> None:
        comms = self.source.comms()
        if comms is None:
            return
        from pyvut.enums_horusd_ack import ACK_DEVICE_SN
        from pyvut.enums_horusd_status import PAIR_STATE_PAIRED

        comms.keep_rooms = bool(self.cfg.get("room_kept")) and bool(self.cfg.get("gentle_setup", False))
        for slot in range(5):
            try:
                paired = bool(comms.pair_state[slot] & PAIR_STATE_PAIRED)
                initialized = bool(comms.tracker_initialized[slot])
                since_init = now - float(comms.init_time[slot] or now)
            except Exception:
                continue
            if slot in getattr(comms, "mine", ()):  # it is fetching a room from this PC: leave it alone
                continue
            live = now - self.source.slot_last_pose[slot] < 2.0
            state = self.source.map_state(slot) if live else None
            if state != self.maps.get(slot):
                self.maps[slot] = state
                key = self.source.serial(slot) or self.source.known_slots.get(slot)
                if key in (self.cfg.get("room_kept") or {}):
                    if state == "MAP_REUSE_OK":
                        log(f"{name_for(self.cfg, key)} knows the room from the sweep.")
                    elif state == "MAP_REBUILD_WAIT_FOR_STATIC":
                        log(f"{name_for(self.cfg, key)} didn't recognise the room and learns it again.")
                        self.cfg.setdefault("room_lost", {})[key] = True
                        mark_dirty()
                if state:
                    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  slot {slot} ({str(key)[-3:]}): {state}", flush=True)
            # (one that was already on when the app started never "connects", but it can be asked too)
            if not (paired and initialized) and not live:
                continue
            if (self.source.serial(slot) is None and now - self.serial_asked[slot] > 1.5
                    and (self.serial_tries[slot] < 10 or now - self.serial_asked[slot] > 10.0)):
                self.serial_asked[slot] = now
                self.serial_tries[slot] += 1
                self.source.send_ack(slot, ACK_DEVICE_SN)
            known = self.source.serial(slot) or self.source.known_slots.get(slot)
            if live and known:  # (one that kept running through a restart doesn't say its serial number again)
                self._remember_slot(slot, known, now)
            silent = now - self.source.slot_last_pose[slot] > 8.0
            if live:
                self.set_up.pop(slot, None)
            if not (self.cfg.get("restart_silent_trackers", True) and silent and since_init > 15.0):
                continue
            tries = self.set_up[slot] = self.set_up.get(slot, 0) + 1
            if tries <= 4 or since_init > 60.0:  # (setting it up starts since_init again: every 15 s, then every minute)
                if tries == 2 and getattr(comms, "hub_way", False):
                    self.source.do(lambda c, i=slot: c.free(i))  # nobody there: listen for it again
                else:
                    self.source.send_ack(slot, SETUP)
                print(f"slot {slot} is silent (state {comms.pair_state[slot]:#x}), setting it up again", flush=True)
            if tries >= 3 and now - self.restarted.get(slot, -1e9) > 120.0:
                self.restarted[slot] = now
                serial = (self.cfg.get("last_slots") or {}).get(str(slot), [None])[0]
                name = (self.cfg.get("names") or {}).get(serial)
                if name:
                    log(f"{name} is connected but silent. Turn it off and on again.")
                else:  # an old place on the dongle with nobody there: nothing for the person to do
                    print(f"slot {slot} has no known tracker, still silent", flush=True)

        if getattr(comms, "hub_way", False):
            comms.busy = self.busy()
            self._sees(comms)
            if not comms.busy:
                self._no_room(now, comms)
                self._fetched(now, comms)
        if self.cfg.get("auto_rebuild_map", False):
            self._stuck(now)
        if self.cfg.get("save_maps", True):
            self._save_maps(now)

    def _sees(self, comms) -> None:
        for slot, fine in list(comms.sees.items()):
            key = self.source.serial(slot) or self.source.known_slots.get(slot)
            if key and self.blind.get(key, False) == fine:
                self.blind[key] = not fine
                log(f"{name_for(self.cfg, key)} says that it sees {'enough again' if fine else 'too little here (probably: too dark, or only plain surfaces)'}.")

    def _fetched(self, now: float, comms) -> None:
        """One that was switched on later got the shared room."""
        for slot, since in list(comms.fetching.items()):
            key, state = self.source.serial(slot), self.source.map_state(slot)
            if now - since < 3.0 or key is None:
                continue
            if state not in sweep.KEPT:
                self.let_go.add(slot)
            elif slot in self.let_go or key in comms.has_room:
                self.let_go.discard(slot)
                comms.fetching.pop(slot, None)
                host = self.source.serial(comms.current_host_id) or self.source.known_slots.get(comms.current_host_id)
                if key not in comms.has_room:
                    comms.has_room.add(key)
                    self.landed(key, host, sorted(comms.has_room))

    NO_ROOM_S = 15.0

    def _no_room(self, now: float, comms) -> None:
        """Everyday tracking wants a saved room: one that has none starts learning."""
        for key, s in self.source.snapshot().items():
            none = now - s.t < 1.0 and not has_position(s.status) and self.source.map_state(s.slot) == "MAP_NOTEXIST" \
                and s.slot in comms.host_slots  # (it said so itself: "not checked" may just mean that it was on before the app)
            since = self.no_room.setdefault(key, now) if none else self.no_room.pop(key, None) and None
            if since is not None and now - since > self.NO_ROOM_S:
                self.no_room[key] = now + 60.0
                other = comms.one_room and comms.somebody_with_the_room(s.slot)
                if other is not None and other is not False:
                    self.source.do(lambda c, i=s.slot, o=other: c.fetch_from(i, o))
                    log(f"{name_for(self.cfg, key)} has no saved room; it gets the shared one again.")
                    continue
                self.source.do(lambda c, i=s.slot: c.new_room(i))
                log(f"{name_for(self.cfg, key)} has no saved room; it starts learning this one.")

    def _remember_slot(self, slot: int, serial: str, now: float) -> None:
        last = self.cfg.setdefault("last_slots", {})
        row = last.get(str(slot))
        if not row or row[0] != serial or now - row[1] > 60.0:
            for other in [k for k, r in last.items() if r and r[0] == serial and k != str(slot)]:
                del last[other]
            last[str(slot)] = [serial, round(now)]
            mark_dirty()

    def _save_maps(self, now: float) -> None:
        from pyvut.enums_horusd_ack import ACK_END_MAP

        for key, s in self.source.snapshot().items():
            st = self.track.get(key)
            if st is None or now - s.t > 1.0 or not has_position(s.status):
                continue
            steady = now - st.get("tracking_since", now)
            if (steady > 180.0 and self.source.map_state(s.slot) == "MAP_REBUILT"
                    and now - self.map_saved.get(key, -1e9) > 600.0):
                self.map_saved[key] = now
                self.source.send_ack(s.slot, ACK_END_MAP)
                log(f"Asked {name_for(self.cfg, key)} to keep its new room map.")

    def _stuck(self, now: float) -> None:
        from pyvut.enums_horusd_ack import ACK_LAMBDA_COMMAND, LAMBDA_CMD_RESET_MAP

        limit = float(self.cfg.get("stuck_seconds", 60))
        for key, s in self.source.snapshot().items():
            if now - s.t > 1.0:
                continue
            st = self.track.setdefault(key, {"ok": now, "ref": None, "moved": 0.0, "fixed": -1e9})
            if now - st.get("seen", now) > 5.0:
                st.update(ok=now, ref=None, moved=0.0)  # it was off: that time doesn't count as stuck
                st.pop("tracking_since", None)
            st["seen"] = now
            if has_position(s.status):
                if now - st["ok"] > 3.0 or "tracking_since" not in st:
                    st["tracking_since"] = now
                st.update(ok=now, ref=None, moved=0.0)
                continue
            if st["ref"] is None:
                st["ref"] = calib.quat_wxyz_to_matrix(s.quat_wxyz)
            else:
                r = calib.quat_wxyz_to_matrix(s.quat_wxyz) @ st["ref"].T
                st["moved"] = max(st["moved"], float(np.degrees(np.linalg.norm(calib.rotvec_from_matrix(r)))))
            if now - st["ok"] > limit and st["moved"] > 30.0 and now - st["fixed"] > 180.0:
                st["fixed"] = now
                name = name_for(self.cfg, key)
                self.source.send_ack(s.slot, f"{ACK_LAMBDA_COMMAND}{LAMBDA_CMD_RESET_MAP}")
                log(f"{name} was stuck without position; threw its room map away. Turn it off and on again.")
                self.voice.say(f"{name} is stuck. Turn it off and on again, facing the room.")


class Announcer:
    """Logs and says connect / tracking / lost / needs-calibration changes."""

    def __init__(self, cfg: dict, voice: Voice):
        self.cfg = cfg
        self.voice = voice
        self.state: Dict[str, dict] = {}
        self.battery: Dict[str, int] = {}  # shared with the trackers' source
        self.power: Callable[[str], Optional[str]] = lambda key: None
        self._power: Dict[str, Optional[str]] = {}
        self.fast: Callable[[int], Optional[float]] = lambda slot: None  # when it was last turned too fast
        self.low_told: Dict[str, int] = {}

    LOW = (20, 10)  # percent

    def _battery(self, key: str, name: str) -> None:
        left, power = self.battery.get(key), self.power(key)
        if power != self._power.get(key):
            self._power[key] = power
            if power is not None:
                text = "is charging." if power == "charging" else "is on the cable. It holds its battery."
                log(f"{name} {text}")
                self.voice.say(f"{name} {text}", key=f"power-{key}")
        if power is not None:
            return  # no need to warn
        if left is None:
            return
        level = next((x for x in reversed(self.LOW) if left <= x), None)
        told = self.low_told.get(key)
        if level is not None and (told is None or level < told):
            self.low_told[key] = level
            log(f"{name}: battery low ({left}%).")
            self.voice.say(f"{name} battery is low. {left} percent.", key=f"batt-{key}-{level}")
        elif left > self.LOW[0] + 5:
            self.low_told.pop(key, None)  # charged

    def tick(self, snapshot: Dict[str, PoseSample], now: float) -> None:
        for key, s in snapshot.items():
            name = name_for(self.cfg, key)
            if now - s.t < 2.0:
                self._battery(key, name)
            fresh = now - s.t < 2.0
            st = self.state.get(key)
            if st is None:
                if not fresh:
                    continue
                st = self.state[key] = {"on": True, "tracking": False, "lost_since": None, "said_lost": False}
                log(f"{name} connected.")
                self.voice.say(f"{name} connected.", key=f"on-{key}")
            if not fresh:
                if st["on"] and now - s.t > STALE_DISABLE_SECONDS:
                    st.update(on=False, tracking=False)
                    log(f"{name} switched off.")
                    if drives_controller(self.cfg, key):
                        side = hand_side(self.cfg, key)
                        self.voice.say(f"{name} is off. Your {side} controller has no tracking now.",
                                       key=f"off-{key}")
                    else:
                        self.voice.say(f"{name} disconnected.", key=f"off-{key}")
                continue
            if not st["on"]:
                st["on"] = True
                log(f"{name} connected again.")
                self.voice.say(f"{name} connected.", key=f"on-{key}")
            if has_position(s.status):
                st["lost_since"] = None
                if not st["tracking"]:
                    st["tracking"] = True
                    log(f"{name} is tracking.")
                    self.voice.say(f"{name} tracking.", key=f"trk-{key}", repeat_after=8)
                    st["said_lost"] = False
                if needs_calibration(self.cfg, s):
                    self.voice.say(
                        f"{name} needs calibration. Hold it against a controller and move them together.",
                        key=f"cal-{key}", repeat_after=600)
            else:
                if st["lost_since"] is None:
                    st["lost_since"] = now
                if st["tracking"] and now - st["lost_since"] > 4.0:
                    st.update(tracking=False, said_lost=True)
                    fast = self.fast(s.slot)
                    log(f"{name} lost tracking{' in a very fast turn' if fast and abs(st['lost_since'] - fast) < 4.0 else ''}.")
                    self.voice.say(f"{name} lost tracking.", key=f"lost-{key}", repeat_after=20)


# ------------------------------------------------------------------ screen
MAP_HINTS = {
    "MAP_REBUILD_WAIT_FOR_STATIC": "starting a map - keep it still for a few seconds",
    "MAP_REBUILD_CREATE_MAP": "building its map - move it slowly from side to side for 20 seconds",
    "MAP_NOTEXIST": "no map yet",
    "MAP_NOT_CHECKED": "starting",
}


def tracker_line(cfg: dict, s: PoseSample, rate: float, map_state: str, now: float) -> Tuple[str, str]:
    """(status text, hint) for one tracker."""
    name = name_for(cfg, s.key)
    if now - s.t > 2.0:
        return "off", ""
    if has_position(s.status):
        state = "tracking (map kept)" if map_state in ("MAP_SAVE_OK", "MAP_REUSE_OK") else "tracking"
        if needs_calibration(cfg, s):
            return state, f"Hold {name} against a controller and move them together for about 6 seconds."
        return state, ""
    hint = MAP_HINTS.get(map_state)
    if hint:
        what = "Put {n} down facing the room and keep it still." if "still" in hint else \
            "Pick up {n} and slowly look around the room with it."
        return hint, what.format(n=name)
    if (s.status & 0x0F) == 4:
        return "lost", f"Point {name} at the room (furniture, not a blank wall)."
    return "no position yet", f"Point {name} at the room and keep it still a moment."


class StatusScreen:
    def __init__(self, plain: bool):
        self.plain = plain
        self.next_plain = 0.0
        if not plain and os.name == "nt":
            os.system("")  # turns on cursor/colour codes in the Windows console
        if not plain:
            sys.stdout.write("\x1b[2J")
            log.live = True

    def close(self) -> None:
        log.live = False

    def draw_engine(self, engine: "Engine") -> None:
        st = engine.state()
        now = time.time()
        rows = []
        for t in st.get("trackers", []):
            if not t["on"]:
                continue
            cal = "" if st["mode"] == "test" else ("needs calibration" if t["needs_cal"] else
                                                   f"calibrated ({t['cal_mm']:.0f} mm)")
            rows.append(f"  {t['name']:<12} {t['state']:<38} {cal:<22} {t['hz']:4d} Hz")
        job = st.get("job")
        lines = [
            f"PIXEL TRACKING   {st.get('time', '')}",
            f"  Dongle: {st.get('dongle', ''):<12} SteamVR: {'connected' if st.get('steamvr') else 'not running':<12} "
            f"Auto-calibration: {'on' if st.get('settings', {}).get('auto_calibration') and st.get('mode') == 'run' else 'off'}",
            "",
        ] + (rows or ["  (no trackers yet)"]) + [""]
        if job:
            left = f" ({job['seconds_left']} s)" if job["phase"] in ("countdown", "moving") else ""
            lines.append(f"  CALIBRATION with the {job['how']}: {job['message']}{left}")
        lines += [
            "  What to do: " + (st.get("todo") or "Nothing - all set. Have fun!"),
            "",
            "  Keys: Q quit   C / L / H calibrate with right / left controller / headset   Esc cancel",
            "",
            "  Recent:",
        ] + [f"    {x}" for x in st.get("log", [])[:8]]
        if self.plain:
            if now >= self.next_plain:
                self.next_plain = now + 10.0
                print("\n".join(lines[:len(rows) + 5]), flush=True)
            return
        sys.stdout.write("\x1b[H" + "".join(line + "\x1b[K\n" for line in lines) + "\x1b[J")
        sys.stdout.flush()


# ------------------------------------------------------------------ checks
def vive_hub_running() -> List[str]:
    if os.name != "nt":
        return []
    try:
        out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:
        return []
    names = {line.split('","')[0].strip('"') for line in out.splitlines() if line}
    return sorted(n for n in names if "vive" in n.lower() and "hub" in n.lower())


def single_instance() -> Optional[socket.socket]:
    """Holds a local port while running; a second copy can't get it."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", SINGLE_INSTANCE_PORT))
        s.listen(1)
        return s
    except OSError:
        s.close()
        return None


class KeyReader:
    """Non-blocking single-key reader (Windows console, or line input elsewhere)."""

    def __init__(self):
        self.pending: List[str] = []
        if os.name != "nt":
            threading.Thread(target=self._stdin, daemon=True).start()

    def _stdin(self):
        for line in sys.stdin:
            self.pending.extend(line.strip().lower()[:1])

    def get(self) -> Optional[str]:
        if os.name == "nt":
            import msvcrt

            if msvcrt.kbhit():
                return msvcrt.getwch().lower()
            return None
        return self.pending.pop(0) if self.pending else None


def take_request(name: str) -> bool:
    """Request files let other programs on this PC trigger actions remotely."""
    p = HERE / name
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass
        return True
    return False


# ------------------------------------------------------------------ roles
ROLES = [
    ("", "Not set"),
    ("hand:left", "Left hand"),
    ("hand:right", "Right hand"),
    ("headset", "On the headset"),
    ("TrackerRole_Waist", "Hip"),
    ("TrackerRole_Chest", "Chest"),
    ("TrackerRole_LeftFoot", "Left foot"),
    ("TrackerRole_RightFoot", "Right foot"),
    ("thigh:left", "Left thigh"),
    ("thigh:right", "Right thigh"),
    ("TrackerRole_LeftKnee", "Left knee"),
    ("TrackerRole_RightKnee", "Right knee"),
    ("TrackerRole_LeftElbow", "Left elbow"),
    ("TrackerRole_RightElbow", "Right elbow"),
    ("TrackerRole_LeftShoulder", "Left shoulder"),
    ("TrackerRole_RightShoulder", "Right shoulder"),
]
ROLE_IDS = {r for r, _ in ROLES}

MAP_NAMES = {
    "MAP_NOT_CHECKED": "checking map",
    "MAP_EXIST": "map found",
    "MAP_NOTEXIST": "no map",
    "MAP_REBUILT": "map ready",
    "MAP_SAVE_OK": "map saved",
    "MAP_SAVE_FAIL": "map not saved",
    "MAP_REUSE_OK": "map loaded",
    "MAP_REUSE_FAIL_FEATURE_DIFF": "room changed, new map",
    "MAP_REUSE_FAIL_FEATURE_LESS": "too little detail, new map",
    "MAP_REBUILD_WAIT_FOR_STATIC": "starting a map",
    "MAP_REBUILD_CREATE_MAP": "building a map",
}

SETTINGS = {  # setting -> label shown in the app
    "voice": "Spoken status in the headset",
    "motion_filter": "Smooth jitter and reduce lag",
    "auto_calibration": "Calibrate automatically",
    "start_with_steamvr": "Start and stop with SteamVR",
    "restart_silent_trackers": "Tell me when a tracker is silent",
    "auto_rebuild_map": "Rebuild the map if stuck for a minute",
    "save_maps": "Keep each tracker's room map",
    "continuous_calibration": "Continuous calibration (stay lined up as you walk)",
    "room_memory": "Remember the correction for every spot of the room",
    "hand_markers": "Correct with the QR covers the headset sees",
    "room_camera": "Also watch with a webcam or phone (experimental)",
    "slimevr": "Keep SlimeVR trackers straight with a printed plate on them",
    "vive_look": "Show as VIVE Ultimate Trackers in SteamVR (needs VIVE Hub installed)",
    "test_recording": "Keep a recording of positions on this PC, for tuning",
    "power_off_after_steamvr": "Turn trackers off 10 min after SteamVR closes",
}
KIT_TRACKERS, KIT_HEADSETS = ("ultimate", "slimevr"), ("pimax", "steamvr", "other")
BACKS, SIZES = ("tinted", "grey", "black"), ("small", "normal", "large")
COVERS = HERE / "covers"


def clean_look(new: dict, old: dict) -> dict:
    """The window's colours, with anything odd left as it was."""
    out = {**DEFAULT_CONFIG["look"], **(old if isinstance(old, dict) else {})}
    try:
        out["hue"] = int(float(new.get("hue", out["hue"]))) % 360
    except (TypeError, ValueError, OverflowError):
        pass
    for name, ok in (("back", BACKS), ("size", SIZES)):
        if new.get(name) in ok:
            out[name] = new[name]
    return out


SMOOTHING = [("low", "Low (snappiest)"), ("medium", "Medium"), ("high", "High (steadiest)")]


def apply_role(cfg: dict, key: str) -> None:
    """Tell SteamVR which body part a tracker is (Settings > Manage Trackers)."""
    import openvr

    idx = (cfg.get("trackers") or {}).get(key)
    if idx is None:
        return
    role = (cfg.get("roles") or {}).get(key, "")
    if role.startswith("hand:"):
        return  # hands: SteamVR's own role is left as it is (gloves pick their tracker themselves)
    if role == "headset":
        role = ""  # not shown in SteamVR at all
    knee = {"thigh:left": "TrackerRole_LeftKnee", "thigh:right": "TrackerRole_RightKnee"}.get(role)
    if knee:  # SteamVR has no thigh: it counts as the knee, unless that knee has its own tracker
        role = "" if knee in cfg["roles"].values() else knee
    path = f"/devices/vmt/VMT_{int(idx)}"
    settings = openvr.VRSettings()
    if role:
        settings.setString("trackers", path, role)
    else:
        try:
            settings.removeKeyInSection("trackers", path)
        except Exception:
            pass


# ------------------------------------------------------------------ hand setup
class HandWizard:
    """"Set up hands": wave the left hand, then the right; the tracker that
    moves is assigned to that hand (and named after it). Like SlimeVR's
    shake-to-assign, but hands-only and spoken, so it works in the headset."""

    SIDES = ("left", "right")
    HOLD_S = 1.5  # one tracker clearly moving for this long
    TIMEOUT_S = 60.0

    def __init__(self, engine: "Engine"):
        self.engine = engine
        self.step = 0
        self.phase = "running"  # running / done / failed
        self.message = ""
        self.step_t = time.time()
        self.candidate: Optional[str] = None
        self.since = 0.0
        self.finished_at: Optional[float] = None
        self.assigned: List[str] = []
        self._announce()

    @property
    def active(self) -> bool:
        return self.phase == "running"

    def _announce(self) -> None:
        side = self.SIDES[self.step]
        self.message = f"Wave your {side.upper()} hand (the one with its tracker) until it's picked."
        self.engine.voice.say(f"Wave your {side} hand.", repeat_after=1)
        self.step_t = time.time()
        self.candidate = None

    def cancel(self) -> None:
        if self.active:
            self.phase, self.message, self.finished_at = "failed", "Hand setup cancelled.", time.time()

    def info(self) -> dict:
        return {"phase": self.phase, "message": self.message,
                "side": self.SIDES[min(self.step, 1)], "step": self.step + 1}

    def tick(self, now: float) -> None:
        if not self.active:
            return
        scores = {k: v for k, v in self.engine.motion_scores(now, window=1.0).items()
                  if k not in self.assigned}  # a hand already picked isn't picked again
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best = ranked[0] if ranked else None
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if best and best[1] > 0.5 and best[1] > 2.5 * second:
            if self.candidate != best[0]:
                self.candidate, self.since = best[0], now
            elif now - self.since >= self.HOLD_S:
                self._assign(best[0])
                return
        else:
            self.candidate = None
        if now - self.step_t > self.TIMEOUT_S:
            self.phase, self.finished_at = "failed", now
            self.message = "No tracker moved. Make sure they are on and tracking, then try again."
            log(self.message)

    def _assign(self, key: str) -> None:
        cfg = self.engine.cfg
        side = self.SIDES[self.step]
        roles = cfg.setdefault("roles", {})
        for other, role in list(roles.items()):
            if role == f"hand:{side}" and other != key:
                roles[other] = ""
        roles[key] = f"hand:{side}"
        self.assigned.append(key)
        names = cfg.setdefault("names", {})
        if names.get(key, "").startswith("Tracker") or key not in names:
            names[key] = f"{side.capitalize()} hand"
        mark_dirty()
        log(f"{names[key]}: this tracker is on your {side} hand.")
        self.engine.voice.say(f"{side.capitalize()} hand set.", repeat_after=1)
        self.engine._sync_hands()
        self.step += 1
        if self.step >= len(self.SIDES):
            self.phase, self.finished_at = "done", time.time()
            self.message = "Both hands are set."
        else:
            self._announce()


# ------------------------------------------------------------------ engine
class Engine:
    """Everything the bridge does, without any user interface. Run it from
    the console (StatusScreen) or from the app window (utk_web)."""

    UI_IDLE_EXIT_S = 600.0

    def __init__(self, args, send: bool = True):
        self.args = args
        self.send = send
        self.cfg = load_config()
        self.cfg.setdefault("roles", {})
        # The first steps: only on a PC where no tracker has ever been used with this app
        self.guide = not self.cfg.get("guide_done") and not self.cfg.get("trackers")
        self.voice = Voice(send and self.cfg.get("voice", True), self.cfg.get("voice_name", ""))
        self.source = TrackerSource(debug=getattr(args, "verbose", False), simulate=getattr(args, "simulate", False))
        self.source.recall(self.cfg.get("last_slots"), time.time())
        self.link_log = share.LinkLog(HERE / "link.log")
        self.source.prepare = self._prepare
        self.sender = VmtSender(self.cfg) if send else None
        if self.sender:
            self.source.listeners.append(self.sender.send)
        self.history = TrackHistory()
        self.source.listeners.append(self.history.add)
        self.link = VRLink(self.cfg, on_connect=self._on_vr_connect) if send else None
        self.auto = AutoCalibrator(self.source, self.cfg, self.link, self.voice, self.history) if send else None
        self.cont = ContinuousCalibrator(self.cfg, self.auto, self.history, self.source, self.voice) if send else None
        if self.auto:
            self.auto.cont = self.cont
        if self.sender and self.cont:
            self.sender.room_for = self.cont.room_for
        if self.sender and self.auto:
            self.sender.qr_pose = self.auto.marker_pose.get
            self.auto.last_out = self.sender.last_out
            self.auto.last_good = self.sender.last_good
            self.auto.covers = fusion.Covers(self.cfg, [f"marker{i}" for i in (3, 4, 5, 6, 7, 8)],
                                             lambda k: name_for(self.cfg, k), log, mark_dirty)
            self.auto.covers.covers_name = lambda c: HOW.get(c, c)
            self.auto.covers.learn = self.cont.learn_here
            self.auto.covers.whole_since = self.auto.history.whole_since
            self.auto.covers.fresh_room = lambda k: self.cont.rooms.pop(k, None)
            self.sender.covered = self.auto.covers.out
            self.sender.follow = self.auto.covers.follow
            self.auto.shown = self.sender.last_out.get
            self.auto.leapt = lambda d: self.sender.head_leapt(d, self.auto.covers)
            self.sender.room_of = self.cont.room_ready
        self.care = Caretaker(self.source, self.cfg, self.voice)
        self.care.busy = lambda: self.job is not None and self.job.active
        self.care.landed = self._joined
        self.longest = 0.0  # how long the app was held up, since the last health line
        self.frames: Optional[tuple] = None
        self.health = health.Health(HERE, self._health_note) if send else None
        self.announce = Announcer(self.cfg, self.voice)
        self.announce.battery = self.source.battery
        self.announce.power = lambda key: self.source.power(key, time.time())
        self.announce.fast = lambda slot: (getattr(self.source.comms(), "fast", None) or {}).get(slot)
        self.job: Optional[CalibrationJob] = None
        self.actions: List[dict] = []
        self._actions_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state: dict = {}
        self.stop_reason: Optional[str] = None
        self.restart_needed = False
        self._told_runaway: set = set()
        self._probed = False
        self.wizard: Optional[HandWizard] = None
        self.slime = None  # the connection to SlimeVR
        self.session = None  # the summary of this session
        self.pressed: Dict[str, float] = {}  # tracker -> when its button was last pressed
        self.linger_since: Optional[float] = None  # SteamVR closed while trackers were on
        self.power_off_at: Optional[float] = None
        self.ui_seen = time.time()
        self.started = time.time()
        self._last = {"rates": self.started, "care": self.started, "state": 0.0}

    # -- lifecycle
    def start(self) -> None:
        hubs = vive_hub_running()
        if hubs:
            log(f"VIVE Hub is running ({', '.join(hubs)}). Close it; it blocks the dongle.")
            self.voice.say("Please close VIVE Hub.")
        log(f"Pixel Tracking {VERSION} started.")
        self.source.start()
        if not self.send:
            log("TEST mode: showing tracker data only, nothing is sent to SteamVR.")
        else:
            self.voice.say("Pixel Tracking started.")
            self._apply_look()

    def _apply_look(self) -> None:
        """The trackers' 3D model in SteamVR."""
        if os.name != "nt" or not self.send:
            return
        on = bool(self.cfg.get("vive_look", False))
        try:
            import tracker_look

            what = tracker_look.show_as_ultimate_tracker(on)
        except PermissionError:
            log("The 3D model could not be changed: Windows doesn't allow writing in VMT's folder.")
            return
        except Exception:
            log("The 3D model could not be changed (see bridge.log).")
            traceback.print_exc()
            return
        if what == "changed":
            log("SteamVR shows your trackers with " + ("the VIVE Ultimate Tracker model" if on else "VMT's own model") +
                " after its next restart.")

    def shutdown(self) -> None:
        if self.health is not None:
            self.health.stop()
        if self.sender:
            self.sender.stop_between()
            self.sender.disable_all()
        if self.cont:
            self.cont.save_rooms()
        if self.session is not None:
            self.session.close()
        mark_dirty()
        save_if_dirty(self.cfg)
        self.source.stop()
        self._leave_room()
        if self.auto and self.auto.markers is not None:
            self.auto.markers.stop()
        self._leave_slimevr()
        if self.link:
            self.link.close()
        self.voice.close()

    def request(self, action: dict) -> None:
        with self._actions_lock:
            self.actions.append(dict(action))

    def stop(self, reason: str = "quit") -> None:
        self.stop_reason = reason

    def _probe_headset(self) -> None:
        """Write to the log (once per start) what the headset shares with other
        apps: its cameras and hand tracking could correct trackers live."""
        if self._probed:
            return
        self._probed = True
        import openvr as ov

        try:
            print("probe devices:")
            for line in self.link.vr.devices():
                print(line)
        except Exception as exc:
            print(f"probe devices: failed ({exc!r})")
        try:
            system = ov.VRSystem()
            print(f"probe camera property: {system.getBoolTrackedDeviceProperty(0, ov.Prop_HasCamera_Bool)}")
        except Exception as exc:
            print(f"probe camera property: not given ({exc!r})")
        try:
            cam = ov.IVRTrackedCamera()
            print(f"probe camera access: {cam.hasCamera(0)}")
            print(f"probe camera frame: {cam.getCameraFrameSize(0, ov.VRTrackedCameraFrameType_Distorted)}")
        except Exception as exc:
            print(f"probe camera access: no ({exc!r})")
        sys.stdout.flush()

    def _watch_markers(self) -> None:
        """Let the headset's own cameras look for the QR covers."""
        if self.auto is None or self.auto.markers is not None or not self.cfg.get("hand_markers", True):
            return
        try:
            import markers

            # Whoever has the snug covers may hang the old ones on the wall: never take those for a tracker.
            worn = set((self.cfg.get("cover_of") or {}).values()) | set(self.cfg.get("cover_fit") or {})
            markers.IGNORE.clear()
            if worn & {"marker6", "marker7", "marker8"} and not worn & {f"marker{i}" for i in markers.OLD}:
                markers.IGNORE.update(markers.OLD)

            def tuned(d):
                self.cfg["camera_tuning"] = d
                mark_dirty()

            self.auto.markers = markers.MarkerCameras(log=log, tuning=self.cfg.get("camera_tuning"), on_tuned=tuned)
            self.auto.markers.expect, self.auto.markers.up = self.auto.expected_covers, self.auto.up_in_headset
            self.auto.markers.start()
            self._watch_slimevr()
            self._watch_room()
            if self.auto.recorder is None and self.cfg.get("test_recording", False):
                import record

                self.auto.recorder = record.Recorder(Path(__file__).resolve().parent)
        except ImportError:
            log("QR codes are off: run Check Covers.bat once to install the camera part.")
        except Exception:
            traceback.print_exc()

    def _watch_room(self) -> None:
        """A webcam or phone as an extra pair of eyes, if it is switched on."""
        self._leave_room()
        if self.auto is None or self.auto.markers is None or not self.cfg.get("room_camera", False):
            return
        try:
            import roomcam

            def placed(d):
                self.cfg["room_camera_place"] = d
                mark_dirty()

            self.auto.room_cam = roomcam.RoomCamera(self.cfg.get("room_camera_source", "0"), self.auto.covers_in_room,
                                                    saved=self.cfg.get("room_camera_place"), on_placed=placed, log=log)
            self.auto.room_cam.start()
        except Exception:
            log("The room camera can't be used (see bridge.log).")
            traceback.print_exc()

    def has_vmt(self, now: float) -> bool:
        """Is the driver there that shows the trackers in SteamVR? (True when that can't be told.)"""
        if now - getattr(self, "_vmt_at", -1e9) > 5.0:
            self._vmt_at = now
            try:
                import tracker_look

                self._vmt = os.name != "nt" or tracker_look.has_vmt()
            except Exception:
                self._vmt = True
        return self._vmt

    def _camera_names(self, now: float) -> list:
        """The cameras to choose from, looked up now and then while the webcam is switched on."""
        if not self.cfg.get("room_camera", False):
            return []
        if now - getattr(self, "_names_at", -1e9) > 20.0:
            self._names_at, self._names = now, []
            try:
                import roomcam

                self._names = [n for n in roomcam.camera_names() if n]
            except ImportError:
                pass
        return self._names

    def _leave_room(self) -> None:
        if self.auto is not None and self.auto.room_cam is not None:
            self.auto.room_cam.stop()
            self.auto.room_cam = None

    def _tell_light(self, now: float) -> None:
        """Every few minutes, only for the log: how well the hand covers can be seen, in numbers."""
        finder = getattr(getattr(self.auto, "markers", None), "finder", None)
        if finder is None or now < getattr(self, "_light_at", 0.0):
            return
        first, self._light_at = not hasattr(self, "_light_at"), now + 120.0
        light, finder.light = finder.light, {}
        if self.auto.room_cam is not None and not first:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  Room camera: {self.auto.room_cam.note()}", flush=True)
        sides = getattr(self.auto.markers, "sides", None)
        for body, (asked, read, like) in ({} if first or sides is None else dict(sides.count)).items():
            if body in sides.worn or read:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {markers_name(body)}, from any side: looked for {asked} times, read {read}"
                      + (f"; likeness {np.median(like):.2f}" if like else ""), flush=True)
            sides.count.pop(body, None)
        for body, (asked, read, seen) in ({} if first else light).items():
            m = np.median(np.array(seen, float), axis=0) if seen else None
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {markers_name(body)}: looked for {asked} times where it should be, read {read}"
                  + (f"; likeness {m[0]:.2f}, white {m[1]:.0f}, black {m[2]:.0f}, washed out {100 * m[3]:.0f}%" if seen else ""), flush=True)

    def _watch_slimevr(self) -> None:
        if self.slime is None and self.cfg.get("slimevr", True):
            import slimevr_link

            self.slime = slimevr_link.SlimeLink(log)
            self.auto.legs = slimevr_link.Legs(self.slime, log, self.cfg.setdefault("plate_fit", {}), mark_dirty)
            self.slime.start()

    def _leave_slimevr(self) -> None:
        if self.slime is not None:
            self.auto.legs = None
            self.slime.stop()
            self.slime = None

    def _qr_state(self, now: float) -> dict:
        """What the QR card in the window shows."""
        cams = self.auto.markers if self.auto is not None else None
        if cams is None:
            return {"state": "off", "codes": [], "tuned": False}
        codes = []
        for i, (t, seen) in sorted(cams.last_seen.items()):
            x, y, z = seen.pos
            codes.append({"name": HOW.get(f"marker{i}", "QR code"), "side": {0: "left", 1: "right"}.get(i % 3, ""),
                          "seen": now - t < 0.6, "cm": round(float(np.linalg.norm(seen.pos)) * 100),
                          "right": round(float(np.degrees(np.arctan2(x, max(-z, 0.02)))), 1),
                          "up": round(float(np.degrees(np.arctan2(y, max(-z, 0.02)))), 1),
                          "ago": round(max(0.0, now - t))})
        return {"state": cams.state, "codes": codes, "tuned": bool(cams.tuning)}

    def _on_vr_connect(self) -> None:
        self._watch_markers()
        try:
            self._probe_headset()
        except Exception:
            traceback.print_exc()
        self.restart_needed = False  # SteamVR (re)started: earlier changes are live now
        for key in list((self.cfg.get("roles") or {}).keys()):
            try:
                apply_role(self.cfg, key)
            except Exception:
                pass
        self._sync_hands()

    def _sync_hands(self) -> None:
        if self.link is None or self.link.vr is None:
            return  # done when SteamVR connects
        try:
            changed = sync_hand_settings(self.cfg)
        except Exception:
            log("Could not update the hand settings in SteamVR (see bridge.log).")
            traceback.print_exc()
            return
        if changed:
            for c in changed:
                log(f"SteamVR setting: {c}.")
            self.restart_needed = True
            self.voice.say("Restart SteamVR to apply the hand changes.", repeat_after=30)

    def _health_note(self) -> str:
        now, out = time.time(), [f"app held up {1000 * self.longest:.0f} ms"]
        self.longest = 0.0
        if self.frames is not None:
            # (what SteamVR counts as dropped stays 0 with some headsets: how many pictures come is the truth)
            was, self._frames_was = getattr(self, "_frames_was", None), (now, self.frames[0])
            if was is not None and 0.5 < now - was[0] < 60 and self.frames[0] >= was[1]:
                out.append(f"{(self.frames[0] - was[1]) / (now - was[0]):.0f} pictures a second")
            out.append(f"SteamVR frames {self.frames[0]}, dropped {self.frames[1]}, made up {self.frames[2]}")
        for k, s in self.source.snapshot().items():
            if now - s.t < 5:
                out.append(f"{name_for(self.cfg, k)} status {s.status} {self.source.map_state(s.slot)}")
        return "; ".join(out)

    def _prepare(self, comms) -> None:
        """The dongle was opened: how to talk to it, and who shares a room."""
        comms.trace = self.link_log.note
        if self.cfg.get("vive_way", True):
            comms.begin_hub_way()
            comms.has_room = set(self.cfg.get("one_room") or [])
            comms.one_room = len(comms.has_room) > 1

    def _same_room(self, key: str, other: str) -> None:
        now = time.time()
        if self.cont is not None:  # its own spots were learned in another map; the other one's fit
            self.cont.forget_room(key)
            if other in self.cont.rooms:
                self.cont.rooms[key] = RoomMap(self.cont.rooms[other].to_dict())
        if self.auto is not None and self.auto.covers is not None and self.auto.covers.same_room(key, other, now):
            log(f"{name_for(self.cfg, key)} uses the same room as {name_for(self.cfg, other)} now.")
        if self.sender is not None:
            self.sender.runaway.pop(key, None)

    def _joined(self, key: str, host: str, serials: list) -> None:
        self._same_room(key, host)
        self._kept_room(key)
        self._shared_room(serials)
        log(f"{name_for(self.cfg, key)} got the shared room.")
        self.voice.say(f"{name_for(self.cfg, key)} knows the room.")

    def _shared_room(self, serials: list) -> None:
        self.cfg["one_room"] = serials
        mark_dirty()

    def _knows_room(self, key: str) -> bool:
        return key in (self.cfg.get("room_kept") or {}) and key not in (self.cfg.get("room_lost") or {})

    def _kept_room(self, key: str) -> None:
        self.cfg.setdefault("room_kept", {})[key] = time.strftime("%Y-%m-%d %H:%M")
        (self.cfg.get("room_lost") or {}).pop(key, None)
        if isinstance(self.job, sweep.Sweep):
            self.cfg.setdefault("room_seen", {})[key] = self.job.picture(key)
        walk = getattr(self.job, "walk", None)
        if getattr(walk, "only", None) == key and walk.path:  # where it went, for the report on the map
            try:
                (HERE / "sweep_path.json").write_text(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M"), "tracker": name_for(self.cfg, key), "path": walk.path}))
            except OSError as exc:
                log(f"The way of the sweep could not be kept: {exc}")
        mark_dirty()

    def _count_frames(self, vr) -> None:
        """SteamVR's own count since the game started (for health.log)."""
        if vr is None or self.frames == ():
            return
        try:
            c = vr.openvr.VRCompositor().getCumulativeStats(ctypes.sizeof(vr.openvr.Compositor_CumulativeStats))
            self.frames = (int(c.m_nNumFramePresents), int(c.m_nNumDroppedFrames), int(c.m_nNumReprojectedFrames))
        except Exception as exc:
            print(f"SteamVR doesn't tell its frames: {exc!r}", flush=True)
            self.frames = None
            self._count_frames = lambda _vr: None

    TWICE_S = 0.8

    def _mark(self, name: str, now: float) -> bool:
        """Something felt wrong: pressing a tracker's button twice marks the moment in the recording."""
        rec = self.auto.recorder if self.auto is not None else None
        if rec is None:
            return False
        rec.mark(now, name)
        if self.session is not None:
            self.session.mark(name, now)
        log(f"Marked this moment ({name}).")
        return True

    def _summary(self, now: float, snap: dict) -> None:
        """Once a second while SteamVR runs: what the summary of this session needs."""
        if self.auto is None or not self.cfg.get("test_recording", False) or self.link is None or self.link.vr is None:
            return
        if self.session is None:
            import session

            self.session = session.Session(HERE, VERSION, now)
        c = self.auto.covers
        rows = [(name_for(self.cfg, k), has_position(s.status), bool(c and k in c.out and now - c.out[k][3] < 1.0),
                 bool(c and k in c.on), c.live_mm(k, now) if c else None) for k, s in snap.items() if now - s.t < 1.0]
        seen = self.auto.markers.last_seen if self.auto.markers is not None else {}
        # (a cover in sight that isn't matched to a tracker yet counts for the ones still waiting)
        waiting = c is not None and any(f"marker{i}" in c.covers and now - x[0] < 1.0 and c.owner(f"marker{i}") is None
                                        for i, x in seen.items())
        rows = [(n, own, sight or (waiting and not on), on, mm) for n, own, sight, on, mm in rows]
        legs = self.auto.legs
        self.session.tick(now, rows, legs.summary(now) if legs is not None else {})

    # -- one pass of the main loop (call every ~20 ms)
    def step(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        vr = None
        if self.link is not None:
            if self.link.poll_quit(now):
                self.link.close()  # let SteamVR finish closing
                self.link.next_try = now + 12.0  # (knocking again right away would only hold it up)
                if self._any_tracker_on(now) and self.cfg.get("power_off_after_steamvr", True):
                    self.linger_since = now
                    mins = int(self.cfg.get("power_off_minutes", 10))
                    log(f"SteamVR closed. Trackers turn off in {mins} min unless SteamVR comes back.")
                else:
                    log("SteamVR is closing; stopping.")
                    self.stop("steamvr closed")
                    return
            vr = self.link.vr
            if self.linger_since is not None:
                self._linger(now)
                if self.stop_reason:
                    return
            elif (getattr(self.args, "autostarted", False) and self.link.lost_since is not None
                    and now - self.link.lost_since > 20 and vr is None):
                log("SteamVR is gone; stopping the bridge.")
                self.stop("steamvr gone")
                return
        if self.wizard is not None and self.wizard.active:
            self.wizard.tick(now)
        while self.source.button_presses:
            key, t = self.source.button_presses.popleft()
            twice = 0 < t - self.pressed.get(key, 0.0) < self.TWICE_S
            self.pressed[key] = t
            snap = self.source.snapshot().get(key)
            state = "tracking" if snap is not None and has_position(snap.status) else "no position"
            if twice:
                if vr is not None and self._mark(name_for(self.cfg, key), now):
                    self.voice.say("Moment saved.", key=f"mark-{key}", repeat_after=2)
                continue
            anew = self.auto is not None and self.auto.covers is not None and self.auto.covers.reset(key)
            log(f"Button pressed on {name_for(self.cfg, key)}" + (": lining it up afresh with its QR cover." if anew else "."))
            self.voice.say(f"This is {name_for(self.cfg, key)}, {state}."
                           + (f" Battery {self.source.battery[key]} percent." if key in self.source.battery else ""),
                           key=f"btn-{key}", repeat_after=2)
        if self.job is not None and self.job.active:
            try:
                self.job.tick(vr, now)
            except Exception:
                self.job._end("failed", "Calibration error (see bridge.log).")
                traceback.print_exc()
        # (a calibration by hand pauses the automatic one; fine tuning lives from it)
        if self.auto and not (self.job is not None and self.job.active and not getattr(self.job, "with_tracking", False)):
            try:
                self.auto.tick(now)
            except Exception:
                log("Auto-calibration error (see bridge.log).")
                traceback.print_exc()
            if self.cont:
                self.cont.tick(now)
        self._tell_light(now)
        if self.sender is not None and self.auto is not None:
            hmd = self.auto.dev_hist.get("hmd")
            if hmd:
                self.sender.head = (hmd[-1][0], np.array(hmd[-1][2], dtype=float))
            for key in set(self.sender.runaway) - self._told_runaway:
                log(f"{name_for(self.cfg, key)} lost its place and was flying away; holding it next to you.")
                self.voice.say(f"{name_for(self.cfg, key)} lost its place. If it doesn't come back, show it another part of the room.",
                               key=f"runaway-{key}", repeat_after=20)
            for key in self._told_runaway - set(self.sender.runaway):
                log(f"{name_for(self.cfg, key)} found its place again.")
            self._told_runaway = set(self.sender.runaway)

        for hand_name in ("right", "left", "hmd"):
            if self.send and take_request(f"calibrate_{hand_name}.request"):
                self.request({"action": "calibrate", "hand": hand_name,
                              "countdown": float(self.cfg.get("remote_calibration_countdown", 10))})
        if take_request("sweep.request"):
            self.request({"action": "sweep"})
        if take_request("share.request"):
            self.request({"action": "share"})
        if take_request("look.request"):  # what the copies of the room hold: only numbers, into room_look.json
            def look():
                try:
                    import roomclean
                    import roomlook
                    import roomreport

                    roomclean.unchecked(HERE / "room_copies", log)
                    roomreport.write(HERE / "room_copies", HERE / "room_report.json", HERE / "sweep_path.json")
                    roomlook.write(HERE / "room_copies", HERE / "room_look.json")
                    log("Looked at the copies of the room.")
                except Exception:
                    traceback.print_exc()
            threading.Thread(target=look, daemon=True).start()
        if take_request("copy.request"):
            self.request({"action": "copy_room"})
        if take_request("merge.request"):  # the last good copy of each tracker into one, on this PC only
            def merge():
                try:
                    import roommerge

                    home = HERE / "room_copies"
                    log(roommerge.merge(roommerge.newest(home), home / "merged", log)["text"])
                except Exception as exc:
                    log(f"The copies could not be put together: {exc}")
            threading.Thread(target=merge, daemon=True).start()
        if take_request("map_test.request"):
            self.request({"action": "map_test"})
        if take_request("quit.request"):
            self.request({"action": "quit"})
        if take_request("show.request"):
            import utk_web

            utk_web.open_window()
        if take_request("restart.request"):  # after an update: start again with the new files
            code = ("import subprocess,sys,time;time.sleep(5);"
                    "subprocess.Popen([sys.executable,'utk_bridge.py','app','--no-window'])")
            try:
                subprocess.Popen([str(gui_python()), "-c", code], cwd=str(HERE))
                log("Restarting with the updated version.")
                self.request({"action": "quit", "keep_window": True})
            except Exception as exc:
                log(f"Could not restart ({exc}).")
        with self._actions_lock:
            todo, self.actions = self.actions, []
        for a in todo:
            try:
                self._do(a)
            except Exception:
                log(f"Could not do '{a.get('action')}' (see bridge.log).")
                traceback.print_exc()

        if now - self._last["care"] >= 1.0:
            self._last["care"] = now
            snap = self.source.snapshot()
            self._count_frames(self.link.vr if self.link is not None else None)
            try:
                self._summary(now, snap)
            except Exception:
                self.cfg["test_recording"] = False  # only a summary: never get in the way
                traceback.print_exc()
            try:
                self.care.tick(now)
                self.announce.tick(snap, now)
            except Exception:
                log("Status check error (see bridge.log).")
                traceback.print_exc()
            if self.sender:
                self.sender.disable_stale(snap)
            self._idle_exit(now, snap)
        if now - self._last["rates"] >= 2.0:
            self.source.update_rates(now - self._last["rates"])
            self._last["rates"] = now
        if now - self._last["state"] >= 0.25:
            self._last["state"] = now
            st = self._build_state(now)
            with self._state_lock:
                self._state = st
        save_if_dirty(self.cfg)

    def _any_tracker_on(self, now: float) -> bool:
        return any(now - s.t < 5.0 for s in self.source.snapshot().values())

    def _linger(self, now: float) -> None:
        """SteamVR closed with trackers on: wait for it to come back; if it
        doesn't, turn the trackers off (saves their battery) and stop."""
        if self.link is not None and self.link.vr is not None:
            self.linger_since = None
            log("SteamVR is back.")
            return
        if self.power_off_at is not None:
            if now >= self.power_off_at:
                self.stop("trackers off")
            return
        if not self._any_tracker_on(now):
            log("Trackers are off; stopping.")
            self.stop("steamvr closed")
            return
        if now - self.linger_since >= 60.0 * float(self.cfg.get("power_off_minutes", 10)):
            from pyvut.enums_horusd_ack import ACK_POWER_OFF, ACK_STANDBY

            slots = sorted({s.slot for s in self.source.snapshot().values() if now - s.t < 5.0})
            for slot in slots:
                self.source.send_ack(slot, ACK_STANDBY)  # a tracker saves its room map when it goes to sleep
                self.source.send_ack(slot, ACK_POWER_OFF, delay=20.0)
            log(f"SteamVR stayed closed: turned {len(slots)} tracker(s) off to save battery.")
            self.power_off_at = now + 24.0  # stay until the power-off has gone out

    def motion_scores(self, now: float, window: float = 1.0) -> Dict[str, float]:
        """How much each tracker moved lately (m/s plus a bit for turning).
        Used to find "the one you're moving"."""
        out: Dict[str, float] = {}
        for key in self.history.keys():
            if now - self.history.last_time(key) > 0.5:
                continue
            arrays = self.history.arrays(key)
            if arrays is None:
                continue
            t_arr, p_arr, q_arr = arrays
            sel = t_arr >= now - window
            if sel.sum() < 5:
                continue
            p, q, t = p_arr[sel], q_arr[sel], t_arr[sel]
            dist = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            dots = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0)
            turn = float(np.sum(2.0 * np.arccos(dots)))
            span = max(float(t[-1] - t[0]), 0.2)
            out[key] = (dist + 0.15 * turn) / span
        return out

    def _idle_exit(self, now: float, snap: Dict[str, PoseSample]) -> None:
        """App started by hand, window closed, no SteamVR and no trackers for
        10 minutes -> nothing to do, so don't linger in the background."""
        if getattr(self.args, "cmd", "") != "app" or getattr(self.args, "autostarted", False):
            return
        busy = (self.link is not None and self.link.vr is not None) or any(
            now - s.t < 30 for s in snap.values())
        if not busy and now - self.ui_seen > self.UI_IDLE_EXIT_S and now - self.started > self.UI_IDLE_EXIT_S:
            log("Nothing to do (window closed, SteamVR off, trackers off); closing.")
            self.stop("idle")

    def run(self, on_tick: Optional[Callable[[float], None]] = None, key_reader=None) -> None:
        last_tick = 0.0
        be_quick()
        if self.sender is not None:
            self.sender.start_between()
        if self.health is not None:
            self.health.start()
        try:
            while self.stop_reason is None:
                time.sleep(0.01)
                now = time.time()
                if key_reader is not None:
                    key = key_reader.get()
                    if key in ("c", "l", "h"):
                        self.request({"action": "calibrate", "hand": {"c": "right", "l": "left", "h": "hmd"}[key]})
                    elif key == "q":
                        self.request({"action": "quit"})
                    elif key == "\x1b" and self.job is not None:
                        self.request({"action": "cancel_calibration"})
                self.step(now)
                self.longest = max(self.longest, time.time() - now)
                if on_tick is not None and now - last_tick >= 0.5:
                    last_tick = now
                    on_tick(now)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    # -- actions from the window / keys
    def _slot_of(self, key: str) -> Optional[int]:
        s = self.source.snapshot().get(key)
        return None if s is None or time.time() - s.t > 5 else s.slot

    def _do(self, a: dict) -> None:
        act = a.get("action")
        key = str(a.get("key", ""))
        if act == "quit":
            log("Quit requested.")
            self.stop("quit")
            if not a.get("keep_window"):
                import app_window

                app_window.close_open_window()
        elif act == "calibrate":
            if not self.send:
                return
            if self.job is not None and self.job.active:
                return
            self.job = CalibrationJob(self.source, self.cfg, str(a.get("hand", "right")),
                                      seconds=float(self.cfg.get("calibration_seconds", 25)),
                                      countdown=float(a.get("countdown", 5)), voice=self.voice,
                                      history=self.history)
            log(f"Manual calibration with the {HOW[self.job.hand]}.")
        elif act == "fine_tune":
            if not self.send or (self.job is not None and self.job.active):
                return
            covers = self.auto.covers if self.auto is not None else None
            now, snap = time.time(), self.source.snapshot()
            order = [(k, c) for k, c in (covers.on.items() if covers is not None else ())
                     if k in snap and now - snap[k].t < 2.0 and (not key or k == key)]
            order.sort(key=lambda x: name_for(self.cfg, x[0]))
            if not order:
                log("Fine tuning: look at a tracker with a QR cover first, so the app knows which one it is.")
                return
            log("Fine tuning started.")
            self.job = finetune.FineTuning(covers, order, lambda k: name_for(self.cfg, k), lambda c: HOW.get(c, c),
                                           log, self.voice)
        elif act == "sweep" and self.cfg.get("vive_way", True) and a.get("only") != "each":
            self._do({"action": "share", "walk": True})  # one is carried around, the others get its room
        elif act == "sweep":
            if self.job is not None and self.job.active:
                return
            from pyvut.enums_horusd_ack import ACK_END_MAP

            log("Room sweep started.")
            self.job = sweep.Sweep(self.source, lambda k: name_for(self.cfg, k),
                                   lambda slot: self.source.send_ack(slot, ACK_END_MAP), log, self.voice, self._kept_room,
                                   lambda k: self._do({"action": "reset_map", "key": k}))
        elif act == "sweep_save":
            if isinstance(self.job, (sweep.Sweep, share.OneRoom)):
                self.job.save_now()
        elif act == "share":
            if self.job is None or not self.job.active:
                self.job = share.OneRoom(self.source, lambda k: name_for(self.cfg, k), log, self.voice, self._kept_room, self._shared_room,
                                         walk=bool(a.get("walk", False)))
                self.job.landed = self._same_room
                self.job.knew = self._knows_room
        elif act == "copy_room":  # (only when asked for: the PC leaves its own Wi-Fi for it)
            if self.job is None or not self.job.active:
                import wifi_pc

                self.job = vault.Copy(self.source, lambda k: name_for(self.cfg, k), log, HERE / "room_copies", self._knows_room, wifi_pc.PcWifi,
                                      walk=HERE / "sweep_path.json")
        elif act == "map_test":  # gives Spare a room from this PC. Off unless config.json says which one ("as it is", "cleaned", "merged")
            import give

            kind = self.cfg.get("map_test", "off")
            if kind not in give.KINDS:
                log("The map test is switched off.")
            elif self.job is None or not self.job.active:
                import wifi_pc

                name = lambda k: name_for(self.cfg, k)
                self.job = give.GiveTest(self.source, name, log, self.voice, HERE / "room_copies", kind,
                                         lambda k: vault.Copy(self.source, name, log, HERE / "room_copies", self._knows_room, wifi_pc.PcWifi, only=k),
                                         lambda: wifi_pc.PcSpot(log))
        elif act == "cancel_calibration":
            if self.job is not None:
                self.job.cancel()
        elif act == "dismiss_calibration":
            if self.job is not None and not self.job.active:
                self.job = None
        elif act == "hand_setup":
            if self.wizard is None or not self.wizard.active:
                self.wizard = HandWizard(self)
                log("Hand setup started.")
        elif act == "cancel_hand_setup":
            if self.wizard is not None:
                self.wizard.cancel()
                self.wizard = None
        elif act == "smoothing":
            level = str(a.get("value", "medium"))
            if level in dict(SMOOTHING):
                self.cfg["smoothing"] = level
                mark_dirty()
                log(f"Smoothing: {dict(SMOOTHING)[level].lower()}.")
        elif act == "look":
            self.cfg["look"] = clean_look(a, self.cfg.get("look"))
            mark_dirty()
        elif act == "room_camera_source":
            source = str(a.get("value", "")).strip()[:200]
            if source.isdigit() and int(source) < 10 or source.lower().startswith(("name:", "http://", "https://", "rtsp://")):
                self.cfg["room_camera_source"] = source
                mark_dirty()
                self._watch_room()
        elif act == "room_camera_again":  # it stands somewhere else now
            self.cfg["room_camera_place"] = None
            mark_dirty()
            self._watch_room()
        elif act == "kit":
            self.cfg["kit"] = {"trackers": [t for t in KIT_TRACKERS if t in (a.get("trackers") or [])],
                               "headset": a.get("headset") if a.get("headset") in KIT_HEADSETS else ""}
            mark_dirty()
        elif act == "guide":  # opened again from Settings, or finished
            self.guide = bool(a.get("show"))
            self.cfg["guide_done"] = self.cfg.get("guide_done") or not self.guide
            mark_dirty()
        elif act == "open_vmt":
            webbrowser.open(VMT_PAGE)
        elif act == "open_covers":
            if COVERS.is_dir() and hasattr(os, "startfile"):
                os.startfile(COVERS)
        elif act == "rename":
            name = " ".join(str(a.get("name", "")).split())[:24]
            if key and name:
                self.cfg.setdefault("names", {})[key] = name
                mark_dirty()
                log(f"Renamed a tracker to {name}.")
        elif act == "role":
            role = str(a.get("role", ""))
            if key and role in ROLE_IDS:
                roles = self.cfg.setdefault("roles", {})
                if role == "headset":  # only one tracker can be on the headset
                    for k in [k for k, r in roles.items() if r == "headset" and k != key]:
                        roles[k] = ""
                    if self.auto:
                        self.auto.session_done.pop(key, None)
                roles[key] = role
                mark_dirty()
                if self.link is not None and self.link.vr is not None:
                    for k in roles:  # all of them: a knee can change what a thigh counts as
                        apply_role(self.cfg, k)
                label = dict(ROLES).get(role, role)
                log(f"{name_for(self.cfg, key)} is now: {label}.")
                self._sync_hands()
        elif act == "hand_use":
            use = str(a.get("use", ""))
            if key and use in dict(HAND_USES):
                self.cfg.setdefault("hand_use", {})[key] = use
                mark_dirty()
                log(f"{name_for(self.cfg, key)}: {dict(HAND_USES)[use].lower()}.")
                self._sync_hands()
        elif act == "setting":
            name, value = str(a.get("name", "")), bool(a.get("value"))
            if name not in SETTINGS:
                return
            self.cfg[name] = value
            mark_dirty()
            if name == "voice":
                self.voice.enabled = value and os.name == "nt"
            elif name == "auto_calibration" and self.auto:
                self.auto.enabled = value
            elif name == "start_with_steamvr" and self.link is not None:
                self.link.registered = False  # re-register on the next connection
                if self.link.vr is not None:
                    set_autostart(value)
                    self.link.registered = True
            log(f"Setting changed: {SETTINGS[name]} = {'on' if value else 'off'}.")
            if name == "vive_look":
                self._apply_look()
            if name == "test_recording" and self.auto is not None:
                self.auto.recorder = None
                if value:
                    import record

                    self.auto.recorder = record.Recorder(Path(__file__).resolve().parent)
            if name == "slimevr" and self.auto is not None:
                if value and self.auto.markers is not None:
                    self._watch_slimevr()
                elif not value:
                    self._leave_slimevr()
            if name == "room_camera":
                self._watch_room()
            if name == "hand_markers" and self.auto is not None:
                if not value:
                    self._leave_room()
                if value:
                    self._watch_markers()
                elif self.auto.markers is not None:
                    self.auto.markers.stop()
                    self.auto.markers = None
                    self._leave_slimevr()
        elif act in ("reset_map", "restart"):
            from pyvut.enums_horusd_ack import ACK_LAMBDA_COMMAND, ACK_RESET, LAMBDA_CMD_RESET_MAP

            slot = self._slot_of(key)
            if slot is None:
                log("That tracker is not connected.")
                return
            if act == "reset_map" and self.cfg.get("vive_way", True):
                self.source.do(lambda c: c.new_room(slot))  # (a restart would take it most of a minute)
                log(f"{name_for(self.cfg, key)} forgets its room and learns this one.")
            elif act == "reset_map":
                self.source.send_ack(slot, f"{ACK_LAMBDA_COMMAND}{LAMBDA_CMD_RESET_MAP}")
                self.source.send_ack(slot, ACK_RESET, delay=1.5)
                log(f"{name_for(self.cfg, key)}: map thrown away, restarting to build a new one.")
            else:
                self.source.send_ack(slot, ACK_RESET)
                log(f"{name_for(self.cfg, key)}: restarting.")
        elif act == "forget_calibration":
            covers = self.auto.covers if self.auto is not None else None
            if covers is not None and key in covers.on:
                covers.set_mount(covers.on[key], None)
                covers.forget(key)
            if (self.cfg.get("per_tracker_calibration") or {}).pop(key, None) is not None:
                mark_dirty()
                if self.auto:
                    self.auto.session_done.pop(key, None)
                if self.cont:
                    self.cont.info.pop(key, None)
                    self.cont.forget_room(key)
                log(f"{name_for(self.cfg, key)}: calibration cleared.")
        elif act == "forget_tracker":
            for table in ("names", "roles", "per_tracker_calibration"):
                (self.cfg.get(table) or {}).pop(key, None)
            mark_dirty()
            log("Tracker removed from the list.")

    def _follow_text(self, key: str, d: dict, ref: Optional[str], ref_ready: bool, now: float) -> str:
        f = self.cont.following(key, now) if self.cont else None
        if key == ref:
            if not ref_ready:
                return "On the headset: not lined up with it yet."
            return ("Lined up live with the headset; the other trackers follow it." if f else
                    "On the headset: the other trackers follow it.")
        if self.sender is not None and now - self.sender.by_qr.get(key, -1e9) < 1.0:
            return "It lost its place. The headset holds it by its QR cover."
        room = self.cont.rooms.get(key) if self.cont else None
        n = room.spots() if room is not None else 0
        if f:
            learned = f" {n} spots of the room learned." if n else ""
            if is_marker(f["device"]):
                return f"Kept right by the {HOW.get(f['device'], 'QR cover')}.{learned}"
            return f"Corrected live against the {HOW.get(f['device'], f['device'])}.{learned}"
        if n and self.cont.room_for(key) is not None:
            return f"Using what it learned about the room ({n} spots)."
        if (effective_calibration(self.cfg, key) or {}).get("following") == "headset":
            return "Follows the headset tracker live."
        if drives_controller(self.cfg, key):
            return "No live correction while it stands in for the controller; a tracker on the headset adds it."
        return ""

    # -- what the window shows
    def state(self) -> dict:
        self.ui_seen = time.time()
        with self._state_lock:
            return dict(self._state)

    def _build_state(self, now: float) -> dict:
        cfg = self.cfg
        snap = self.source.snapshot()
        per = cfg.get("per_tracker_calibration") or {}
        keys = list(snap.keys())
        for k in (cfg.get("names") or {}):
            if k not in snap and is_serial_key(k):
                keys.append(k)
        trackers, hints = [], []
        ref = headset_tracker(cfg)
        ref_ready = bool(ref and (per.get(ref) or {}).get("device") == "hmd")
        live = self.send and self.cont is not None and self.cont.enabled
        for key in keys:
            s = snap.get(key)
            name = name_for(cfg, key)
            st = self.source.stats.get(key, TrackerStats())
            d = per.get(key)
            on = s is not None and now - s.t < STALE_DISABLE_SECONDS
            side, use = hand_side(cfg, key), hand_use(cfg, key)
            item = {
                "key": key, "name": name, "role": (cfg.get("roles") or {}).get(key, ""),
                "moving": False, "pressed": now - self.pressed.get(key, -1e9) < 3.0,
                "firmware": (self.source.firmware(s.slot) if s is not None else None) or "",
                "side": side or "", "use": use, "use_note": "",
                "battery": self.source.battery.get(key) if on else None,
                "power": self.source.power(key, now) if on else None,
                "on": on, "hz": round(st.rate_hz) if on else 0, "slot": s.slot if s else None,
                "calibrated": bool(d), "cal_mm": round(float(d.get("pos_error_mm", 0)), 1) if d else None,
                "cal_m": round(float(d.get("extent_m", 0)), 1) if d else None,
                "cal_when": d.get("calibrated_at", "") if d else "",
                "needs_cal": False, "state": "off", "kind": "off", "map": "", "hint": "",
            }
            if on:
                map_state = self.source.map_state(s.slot)
                text, hint = tracker_line(cfg, s, st.rate_hz, map_state, now)
                if not self.send and has_position(s.status):
                    hint = ""  # nothing to calibrate in test mode
                item["state"] = text
                item["map"] = MAP_NAMES.get(map_state, "")
                item["needs_cal"] = self.send and needs_calibration(cfg, s)
                item["kind"] = "ok" if has_position(s.status) else (
                    "bad" if (s.status & 0x0F) == 4 else "warn")
                if side and use == "controller" and not drives_controller(cfg, key):
                    hint = (f"Strap {name} to the {side} controller and move them together "
                            "for about 6 seconds.")
                item["hint"] = hint
                if hint:
                    hints.append(hint)
            covers = self.auto.covers if self.auto is not None else None
            fit = (cfg.get("cover_fit") or {}).get(covers.on.get(key)) if covers is not None else None
            item["cover"] = bool(covers is not None and key in covers.on)
            item["tuned"] = fit.get("when", "") if fit else ""
            item["live_mm"] = covers.live_mm(key, now) if covers is not None and on else None
            item["follow"] = self._follow_text(key, d, ref, ref_ready, now) if live and d else ""
            if live and on and key == ref and not ref_ready:
                hints.append(f"Look around and walk a few steps so {name} lines up with the headset.")
            if side and use == "controller":
                item["use_note"] = ("Gives the controller its position, also when the headset can't see it."
                                    if drives_controller(cfg, key) else
                                    f"Needs one calibration with the {side} controller first.")
            elif side and use == "glove":
                item["use_note"] = ("The glove follows this tracker. If the hand sits a bit off, "
                                    "adjust the offset in ContactGlove's app.")
            trackers.append(item)
        trackers.sort(key=lambda t: (not t["on"], t["name"]))
        scores = self.motion_scores(now, window=0.6)
        if scores:
            top, val = max(scores.items(), key=lambda kv: kv[1])
            others = [v for k, v in scores.items() if k != top]
            if val > 0.35 and val > 2.5 * max(others, default=0.0):
                for t in trackers:
                    t["moving"] = t["key"] == top
        if self.linger_since is not None:
            mins = float(self.cfg.get("power_off_minutes", 10))
            left = max(0, int(np.ceil(mins - (now - self.linger_since) / 60.0)))
            hints.insert(0, f"SteamVR is closed. Trackers turn off in {left} min unless it comes back.")
        if self.send and self.link is not None and self.link.vr is None and any(t["on"] for t in trackers):
            hints.insert(0, "Start SteamVR to use the trackers.")
        if self.send and any(t["on"] for t in trackers) and not self.has_vmt(now):
            hints.insert(0, "SteamVR can't show your trackers yet: install the Virtual Motion Tracker driver (Settings > Show the first steps again).")
        if self.restart_needed:
            hints.insert(0, "Restart SteamVR so the hand changes take effect.")
        if not any(t["on"] for t in trackers):
            hints.insert(0, "Turn your trackers on." if self.source.status_text == "connected"
                         else "Plug in the VIVE dongle and close VIVE Hub." if self.source.status_text == "not found"
                         else "Connecting to the dongle...")
        job = None
        if self.job is not None:
            job = self.job.info(now)
            if not self.job.active and self.job.finished_at and now - self.job.finished_at > 20:
                self.job = None
                job = None
        wizard = None
        if self.wizard is not None:
            wizard = self.wizard.info()
            if not self.wizard.active and self.wizard.finished_at and now - self.wizard.finished_at > 8:
                self.wizard = None
                wizard = None
        return {
            "version": VERSION,
            "smoothing": cfg.get("smoothing", "medium"),
            "smoothing_levels": SMOOTHING,
            "wizard": wizard,
            "time": time.strftime("%H:%M:%S"),
            "mode": "run" if self.send else "test",
            "dongle": self.source.status_text,
            "steamvr": bool(self.link is not None and self.link.vr is not None),
            "vmt": self.has_vmt(now),
            "settings": {k: bool(cfg.get(k, DEFAULT_CONFIG.get(k, True))) for k in SETTINGS},
            "setting_labels": SETTINGS,
            "roles": ROLES,
            "guide": self.guide, "kit": cfg.get("kit") or {}, "covers": COVERS.is_dir(),
            "look": clean_look({}, cfg.get("look")),
            "room_camera": {"source": str(cfg.get("room_camera_source", "0")), "names": self._camera_names(now),
                            **(self.auto.room_cam.status() if self.auto is not None and self.auto.room_cam is not None else {"state": ""})},
            "slimevr_up": bool(self.slime is not None and self.slime.connected),
            "hand_uses": HAND_USES,
            "restart_needed": self.restart_needed,
            "trackers": trackers,
            "todo": hints[0] if hints else "",
            "qr": self._qr_state(now) if self.send else None,
            "job": job,
            "rooms": {k: dict(seen, when=(cfg.get("room_kept") or {}).get(k, ""), lost=k in (cfg.get("room_lost") or {}))
                      for k, seen in (cfg.get("room_seen") or {}).items()},
            "log": list(log.lines)[::-1],
        }


def cmd_run(args, send: bool = True) -> int:
    lock = single_instance()
    if lock is None:
        print("Pixel Tracking is already running (it uses the dongle). This copy closes in 5 s.")
        time.sleep(5)
        return 0
    engine = Engine(args, send=send)
    screen = StatusScreen(plain=args.plain or args.verbose)
    engine.start()
    try:
        engine.run(on_tick=lambda now: screen.draw_engine(engine), key_reader=KeyReader())
    finally:
        screen.close()
        print("\nStopped.")
    return 0


OBSOLETE_FILES = ("reset_map.py", "Reset Map.bat", "reset_map_slots.txt", "check_tasks.bat", "tasks.txt")


def remove_obsolete_files() -> None:
    """Helpers from older versions; the app window does their job now."""
    for name in OBSOLETE_FILES:
        try:
            (HERE / name).unlink()
        except OSError:
            pass


def cmd_app(args) -> int:
    """The app: engine + window (a local web page shown in an app window)."""
    redirect_output_if_no_console()
    import utk_web

    if not utk_web.by_its_maker():
        log("The name of this app's maker was taken out of this copy. Please get the original.")
        return 1
    remove_obsolete_files()
    if args.autostarted and not args.apart and os.name == "nt" and not app_is_running():
        if start_outside_steam("app --autostarted --no-window --apart"):
            for _ in range(40):
                time.sleep(0.25)
                if app_is_running():
                    return 0
            # it didn't come up: carry on here instead (if it still does, one of the two stops by itself)
    lock = single_instance()
    if lock is None:
        if not args.no_window:
            utk_web.open_window()
        return 0
    engine = Engine(args, send=True)
    server = utk_web.start_server(engine)
    engine.start()
    ensure_shortcuts(engine.cfg)
    if not args.no_window:
        utk_web.open_window()
    try:
        engine.run()
    finally:
        server.shutdown()
    return 0


def cmd_calibrate(args) -> int:
    cfg = load_config()
    source = TrackerSource(debug=args.verbose, simulate=args.simulate)
    sender = VmtSender(cfg)
    source.listeners.append(sender.send)  # keep trackers visible while calibrating
    source.start()
    vr = SteamVR()
    try:
        time.sleep(SERIAL_WAIT_SECONDS + 1)
        job = CalibrationJob(source, cfg, args.hand, seconds=args.seconds, countdown=5, only_key=args.tracker)
        last = ""
        while job.active:
            job.tick(vr, time.time())
            if job.message != last:
                last = job.message
                print(job.message)
            time.sleep(0.02)
        print(job.message)
        save_if_dirty(cfg)
        return 0 if job.phase == "done" else 1
    finally:
        vr.close()
        source.stop()


def cmd_autostart(args) -> int:
    cfg = load_config()
    enable = args.state == "on"
    vr = SteamVR()
    try:
        set_autostart(enable)
    finally:
        vr.close()
    cfg["start_with_steamvr"] = enable
    save_config(cfg)
    print("The bridge now starts and stops with SteamVR." if enable else "Autostart with SteamVR is off.")
    return 0


def cmd_list(args) -> int:
    import hid

    print("VIVE wireless dongle (0bb4:0350):")
    devs = hid.enumerate(0x0BB4, 0x0350)
    if not devs:
        print("  not found")
    for d in devs:
        print(f"  interface {d.get('interface_number')}  usage_page {d.get('usage_page'):#06x}  {d.get('product_string')}")
    hubs = vive_hub_running()
    print("VIVE Hub running:", ", ".join(hubs) if hubs else "no")
    print("SteamVR devices:")
    try:
        vr = SteamVR()
        try:
            for line in vr.devices():
                print(line)
        finally:
            vr.close()
    except Exception as exc:
        print(f"  {exc}")
    return 0


def cmd_diag(args) -> int:
    """Write what SteamVR sees (devices, render models, positions) to diag.txt."""
    import openvr as ov

    lines = [time.strftime("diag %Y-%m-%d %H:%M:%S")]
    vr = SteamVR()
    try:
        poses = vr.vr.getDeviceToAbsoluteTrackingPose(ov.TrackingUniverseStanding, 0, ov.k_unMaxTrackedDeviceCount)
        raw = vr.vr.getDeviceToAbsoluteTrackingPose(ov.TrackingUniverseRawAndUncalibrated, 0, ov.k_unMaxTrackedDeviceCount)
        for i in range(ov.k_unMaxTrackedDeviceCount):
            cls = vr.vr.getTrackedDeviceClass(i)
            if cls == ov.TrackedDeviceClass_Invalid:
                continue

            def sprop(prop):
                try:
                    return vr.vr.getStringTrackedDeviceProperty(i, prop)
                except Exception as exc:
                    return f"<{type(exc).__name__}>"

            p, r = poses[i], raw[i]
            m, mr = p.mDeviceToAbsoluteTracking, r.mDeviceToAbsoluteTracking
            lines.append(
                f"[{i}] class={cls} sys={sprop(ov.Prop_TrackingSystemName_String)} "
                f"model={sprop(ov.Prop_ModelNumber_String)} serial={sprop(ov.Prop_SerialNumber_String)} "
                f"rendermodel={sprop(ov.Prop_RenderModelName_String)} "
                f"connected={p.bDeviceIsConnected} valid={p.bPoseIsValid} result={p.eTrackingResult} "
                f"standing=({m[0][3]:+.2f},{m[1][3]:+.2f},{m[2][3]:+.2f}) "
                f"raw=({mr[0][3]:+.2f},{mr[1][3]:+.2f},{mr[2][3]:+.2f})"
            )
    finally:
        vr.close()
    out = "\n".join(lines)
    print(out)
    (HERE / "diag.txt").write_text(out + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true", help="print raw pyvut protocol messages")
    parser.add_argument("--simulate", action="store_true", help="fake trackers, for testing without hardware")
    parser.add_argument("--plain", action="store_true", help="scrolling text instead of the status screen")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ap = sub.add_parser("app", help="the app: trackers + window (default)")
    ap.add_argument("--autostarted", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--apart", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-window", action="store_true", help="run in the background without opening the window")
    r = sub.add_parser("run", help="stream trackers into SteamVR, status in this console")
    r.add_argument("--autostarted", action="store_true", help=argparse.SUPPRESS)
    sub.add_parser("test", help="show tracker data without sending")
    c = sub.add_parser("calibrate", help="calibrate and save")
    c.add_argument("--hand", choices=["right", "left", "hmd"], default="right")
    c.add_argument("--seconds", type=float, default=25.0)
    c.add_argument("--tracker", help="tracker serial to use (default: the one you move)")
    a = sub.add_parser("autostart", help="start (or not) together with SteamVR")
    a.add_argument("state", choices=["on", "off"])
    sub.add_parser("list", help="list dongle and SteamVR devices")
    sub.add_parser("diag", help="write SteamVR device info to diag.txt")
    args = parser.parse_args(argv)
    if not hasattr(args, "autostarted"):
        args.autostarted = False

    try:
        if args.cmd == "app":
            return cmd_app(args)
        if args.cmd == "run":
            return cmd_run(args, send=True)
        if args.cmd == "test":
            return cmd_run(args, send=False)
        if args.cmd == "calibrate":
            return cmd_calibrate(args)
        if args.cmd == "autostart":
            return cmd_autostart(args)
        if args.cmd == "list":
            return cmd_list(args)
        if args.cmd == "diag":
            return cmd_diag(args)
    except Exception:
        print("[!] Unexpected error:")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
