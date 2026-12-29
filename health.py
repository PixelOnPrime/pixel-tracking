"""What the PC was doing, written down every few seconds (health.log, only on
this PC): memory, graphics card, SteamVR's dropped frames, how busy this app is.
Each line is on the disk at once, so the last ones survive a freeze. At the start
it also asks Windows what went wrong in the last hours (health_windows.txt)."""

import ctypes
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

EVENTS = """$ErrorActionPreference='SilentlyContinue'
$from=(Get-Date).AddHours(-12)
$a=Get-WinEvent -FilterHashtable @{LogName='System';Level=1,2,3;StartTime=$from} -MaxEvents 400 |
 Where-Object { $_.Level -lt 3 -or $_.ProviderName -match 'Display|nvlddmkm|WHEA|Kernel-Power|disk|Ntfs|stornvme|USB|Resource' }
$b=Get-WinEvent -FilterHashtable @{LogName='Application';Level=1,2;StartTime=$from} -MaxEvents 60
$c=Get-WinEvent -FilterHashtable @{LogName='Application';ProviderName='Windows Error Reporting';StartTime=$from} -MaxEvents 30
@($a)+@($b)+@($c) | Sort-Object TimeCreated | Select-Object -Last 120 | ForEach-Object {
 $m=($_.Message -replace '\\s+',' '); if($m.Length -gt 400){$m=$m.Substring(0,400)}
 '{0:yyyy-MM-dd HH:mm:ss}  {1} {2} (level {3}): {4}' -f $_.TimeCreated,$_.ProviderName,$_.Id,$_.Level,$m }"""

PROGRAMS = """$ErrorActionPreference='SilentlyContinue'
$n=@{}; Get-Process | ForEach-Object { $n[[string]$_.Id]=$_.ProcessName }
$g=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.DedicatedUsage -gt 1e8 } |
 Sort-Object DedicatedUsage -Descending | Select-Object -First 8 | ForEach-Object {
 if($_.Name -match 'pid_(\\d+)'){ '{0} {1:0.0}' -f $n[$Matches[1]],($_.DedicatedUsage/1GB) } }
$r=Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 8 | ForEach-Object { '{0} {1:0.0}' -f $_.ProcessName,($_.WorkingSet64/1GB) }
'graphics GB: '+($g -join ', ')+' | memory GB: '+($r -join ', ')"""


class _Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
               [(n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "virt_total", "virt_free", "ext")]


def memory() -> Optional[tuple]:
    """(used %, free GB, GB that programs may still ask for)"""
    try:
        m = _Memory()
        m.length = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return int(m.load), m.free / 2 ** 30, m.page_free / 2 ** 30
    except Exception:
        return None


def graphics(run: Callable = subprocess.run) -> Optional[dict]:
    try:
        r = run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4, creationflags=NO_WINDOW)
        used, total, busy, warm, watt = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"used": float(used) / 1024, "total": float(total) / 1024, "busy": busy, "warm": warm, "watt": watt}
    except Exception:
        return None


def powershell(script: str, timeout: float) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                           timeout=timeout, creationflags=NO_WINDOW)
        return r.stdout.decode("utf-8", "replace").strip()
    except Exception as exc:
        return f"(could not ask Windows: {type(exc).__name__})"


class Health:
    EVERY_S, PROGRAMS_S, MAX_BYTES = 5.0, 120.0, 3_000_000
    TIGHT = 0.90  # of the graphics memory

    def __init__(self, folder: Path, note: Callable[[], str] = lambda: ""):
        self.path = Path(folder) / "health.log"
        self.windows = Path(folder) / "health_windows.txt"
        self.note = note  # what the app itself has to say (dropped frames, trackers, ...)
        self.stop_it = threading.Event()
        self.asked = -1e9
        self.tight = False
        self.no_card = 0

    def start(self) -> None:
        threading.Thread(target=self._run, name="health", daemon=True).start()

    def stop(self) -> None:
        self.stop_it.set()

    def write(self, text: str) -> None:
        if self.path.exists() and self.path.stat().st_size > self.MAX_BYTES:
            os.replace(self.path, self.path.with_name("health_before.log"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "  " + text + "\n")
            f.flush()
            os.fsync(f.fileno())

    def line(self) -> str:
        parts, m = [], memory()
        if m is not None:
            parts.append(f"memory {m[0]}% ({m[1]:.1f} GB free, {m[2]:.1f} GB left to ask for)")
        g = graphics() if self.no_card < 3 else None
        self.no_card = 0 if g else self.no_card + 1
        self.tight = bool(g and g["total"] and g["used"] / g["total"] > self.TIGHT)
        if g:
            parts.append(f"graphics {g['used']:.1f}/{g['total']:.1f} GB{' FULL' if self.tight else ''}, "
                         f"{g['busy']}% busy, {g['warm']} C, {g['watt']} W")
        try:
            parts.append(self.note())
        except Exception as exc:
            parts.append(f"(note: {type(exc).__name__})")
        return " | ".join(p for p in parts if p)

    def _run(self) -> None:
        if os.name != "nt":
            return
        try:
            self.write("--- started ---")
            self.windows.write_text(powershell(EVENTS, 60), encoding="utf-8")
        except Exception:
            pass
        while not self.stop_it.wait(self.EVERY_S):
            try:
                was = self.tight
                self.write(self.line())
                now = time.monotonic()
                if now - self.asked > self.PROGRAMS_S or (self.tight and not was and now - self.asked > 20):
                    self.asked = now
                    self.write("programs: " + powershell(PROGRAMS, 25))
            except Exception:
                continue  # (a full disk must never get in the way of tracking)
