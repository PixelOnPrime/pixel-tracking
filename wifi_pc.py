"""The PC's own Wi-Fi, through Windows' wlanapi: into a tracker's small network and back
to the one before. The password stays in memory; the profile is deleted afterwards."""

import ctypes
import json
import re
import secrets
import socket
import subprocess
import sys
import time
from ctypes import POINTER, byref, c_byte, c_ubyte, c_uint32, c_void_p, c_wchar, c_wchar_p
from typing import Optional
from xml.sax.saxutils import escape

CONNECTED = 1
CURRENT = 7  # wlan_intf_opcode_current_connection
NAME = "Pixel Tracking (tracker)"
ADDRESS = "192.168.49.222"  # the PC's place in a tracker's network: that hands out none itself

PROFILE = """<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1"><name>{name}</name>
<SSIDConfig><SSID><name>{ssid}</name></SSID><nonBroadcast>true</nonBroadcast></SSIDConfig>
<connectionType>ESS</connectionType><connectionMode>manual</connectionMode>
<MSM><security><authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption><useOneX>false</useOneX></authEncryption>
<sharedKey><keyType>passPhrase</keyType><protected>false</protected><keyMaterial>{key}</keyMaterial></sharedKey></security></MSM></WLANProfile>"""


class Guid(ctypes.Structure):
    _fields_ = [("b", c_byte * 16)]


class Interface(ctypes.Structure):
    _fields_ = [("guid", Guid), ("text", c_wchar * 256), ("state", c_uint32)]


class Interfaces(ctypes.Structure):
    _fields_ = [("count", c_uint32), ("index", c_uint32), ("item", Interface * 1)]


class Now(ctypes.Structure):  # the beginning of WLAN_CONNECTION_ATTRIBUTES
    _fields_ = [("state", c_uint32), ("mode", c_uint32), ("profile", c_wchar * 256), ("ssid_len", c_uint32), ("ssid", c_ubyte * 32)]


class Wanted(ctypes.Structure):
    _fields_ = [("mode", c_uint32), ("profile", c_wchar_p), ("ssid", c_void_p), ("bssids", c_void_p), ("bss", c_uint32), ("flags", c_uint32)]


class NoWifi(Exception):
    pass


class PcWifi:
    address = ADDRESS

    def __init__(self):
        if sys.platform != "win32":
            raise NoWifi("This needs Windows.")
        a = self.api = ctypes.WinDLL("wlanapi")
        g, h, pp = POINTER(Guid), c_void_p, POINTER(c_void_p)
        for name, args in (("WlanOpenHandle", [c_uint32, h, POINTER(c_uint32), pp]), ("WlanCloseHandle", [h, h]),
                           ("WlanEnumInterfaces", [h, h, POINTER(POINTER(Interfaces))]), ("WlanScan", [h, g, h, h, h]),
                           ("WlanQueryInterface", [h, g, c_uint32, h, POINTER(c_uint32), pp, h]),
                           ("WlanSetProfile", [h, g, c_uint32, c_wchar_p, c_wchar_p, c_uint32, h, POINTER(c_uint32)]),
                           ("WlanConnect", [h, g, POINTER(Wanted), h]), ("WlanDeleteProfile", [h, g, c_wchar_p, h])):
            f = getattr(a, name)
            f.argtypes, f.restype = args, c_uint32
        a.WlanFreeMemory.argtypes, a.WlanFreeMemory.restype = [h], None
        self.h, was = c_void_p(), c_uint32()
        if a.WlanOpenHandle(2, None, byref(was), byref(self.h)):
            raise NoWifi("This PC has no Wi-Fi.")
        found = POINTER(Interfaces)()
        if a.WlanEnumInterfaces(self.h, None, byref(found)) or not found.contents.count:
            self.close()
            raise NoWifi("This PC has no Wi-Fi.")
        self.guid = Guid.from_buffer_copy(found.contents.item[0].guid)
        a.WlanFreeMemory(found)
        self.before: Optional[str] = self.current()[0]

    def index(self) -> int:
        """The number Windows gives this Wi-Fi card."""
        ip, luid, out = ctypes.WinDLL("iphlpapi"), ctypes.c_uint64(), c_uint32()
        if ip.ConvertInterfaceGuidToLuid(byref(self.guid), byref(luid)) or ip.ConvertInterfaceLuidToIndex(byref(luid), byref(out)):
            raise NoWifi("Windows doesn't say which card the Wi-Fi is.")
        return out.value

    @staticmethod
    def has_address(seconds: float = 0.0) -> bool:
        end = time.monotonic() + seconds
        while True:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind((ADDRESS, 0))
                return True
            except OSError:
                if time.monotonic() >= end:
                    return False
                time.sleep(0.3)

    def need_address(self) -> None:
        """Once per PC, with Windows' own question: a second address on the Wi-Fi card, next to the one from
        the router (never used as the sender for anything else). Undo: undo_address()."""
        n = self.index()
        self._as_admin(f"netsh interface ipv4 set interface interface={n} dhcpstaticipcoexistence=enabled && "
                       f"netsh interface ipv4 add address name={n} address={ADDRESS} mask=255.255.255.0 skipassource=true")
        if not self.has_address(12.0):
            raise NoWifi("Windows didn't add the address for the tracker's Wi-Fi.")

    def undo_address(self) -> None:
        n = self.index()
        self._as_admin(f"netsh interface ipv4 delete address name={n} address={ADDRESS} & "
                       f"netsh interface ipv4 set interface interface={n} dhcpstaticipcoexistence=disabled")

    @staticmethod
    def _as_admin(line: str) -> None:
        ps = (f"try {{ $p = Start-Process cmd.exe -ArgumentList '/c {line}' -Verb RunAs -WindowStyle Hidden -Wait -PassThru; "
              "exit $p.ExitCode } catch { exit 1223 }")
        code = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=180, capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        if code == 1223:
            raise NoWifi("Windows didn't get your permission. Nothing was changed.")
        if code:
            raise NoWifi(f"Windows didn't take the address for the tracker's Wi-Fi ({code}).")

    def current(self):
        """(profile, network name) it is connected to, or (None, None)."""
        size, data = c_uint32(), c_void_p()
        if self.api.WlanQueryInterface(self.h, byref(self.guid), CURRENT, None, byref(size), byref(data), None):
            return None, None
        now = Now.from_address(data.value)
        out = (now.profile, bytes(now.ssid[:min(32, now.ssid_len)]).decode("utf-8", "replace")) if now.state == CONNECTED else (None, None)
        self.api.WlanFreeMemory(data)
        return out

    def _connect(self, profile: str) -> int:
        return self.api.WlanConnect(self.h, byref(self.guid), byref(Wanted(0, profile, None, None, 1, 0)), None)

    def _until(self, fits, seconds: float, profile: str) -> bool:
        end, again = time.monotonic() + seconds, 0.0
        while time.monotonic() < end:
            if fits(self.current()):
                return True
            if time.monotonic() > again:
                self._connect(profile)
                again = time.monotonic() + 9.0
            time.sleep(0.3)
        return False

    def join(self, ssid: str, key: str, seconds: float = 30.0) -> None:
        why = c_uint32()
        xml = PROFILE.format(name=NAME, ssid=escape(ssid), key=escape(key))
        if self.api.WlanSetProfile(self.h, byref(self.guid), 2, xml, None, 1, None, byref(why)):  # 2: for this user only
            raise NoWifi(f"Windows doesn't take the tracker's network ({why.value}).")
        self.api.WlanScan(self.h, byref(self.guid), None, None, None)
        time.sleep(2.0)
        if not self._until(lambda now: now[1] == ssid, seconds, NAME):
            raise NoWifi("The PC didn't get into the tracker's Wi-Fi.")

    def back(self, seconds: float = 40.0) -> bool:
        """Home again; also when anything went wrong. (Windows itself goes back too: the profile is gone.)"""
        try:
            self.api.WlanDeleteProfile(self.h, byref(self.guid), NAME, None)
            return not self.before or self._until(lambda now: now[0] == self.before, seconds, self.before)
        finally:
            self.close()

    def close(self) -> None:
        self.api.WlanCloseHandle(self.h, None)


SPOT = "192.168.49.1"  # where a tracker looks for the one that has the room

HOTSPOT = r"""$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$as=[System.WindowsRuntimeSystemExtensions].GetMethods()
function Wait-Op($op,$t){$m=($as|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
 $k=$m.MakeGenericMethod($t).Invoke($null,@($op)); if(-not $k.Wait(20000)){throw 'too slow'}; $k.Result}
function Wait-Act($op){$m=($as|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'})[0]
 $k=$m.Invoke($null,@($op)); if(-not $k.Wait(20000)){throw 'too slow'}}
$N='Windows.Networking.NetworkOperators'
$null=[Windows.Networking.Connectivity.NetworkInformation,Windows.Networking.Connectivity,ContentType=WindowsRuntime]
$T=[Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager,Windows.Networking.NetworkOperators,ContentType=WindowsRuntime]
$R=[Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult,Windows.Networking.NetworkOperators,ContentType=WindowsRuntime]
$p=[Windows.Networking.Connectivity.NetworkInformation]::GetInternetConnectionProfile()
if($p -eq $null){throw 'no internet connection'}
$m=$T::CreateFromConnectionProfile($p)
$c=$m.GetCurrentAccessPointConfiguration()
"""


class PcSpot:
    """The PC's own small Wi-Fi (Windows' mobile hotspot) with the address a tracker expects, for giving
    it a room. The PC stays in its own Wi-Fi meanwhile. The hotspot's name and password are put back
    afterwards. NOT TRIED ON A REAL PC YET."""

    def __init__(self, log=lambda t: None):
        if sys.platform != "win32":
            raise NoWifi("This needs Windows.")
        self.log, self.was, self.on = log, None, False
        self.name = "PixelTrk-" + "".join(secrets.choice("abcdefghkmnpqrstuvwxyz23456789") for _ in range(6))
        self.key = "".join(secrets.choice("abcdefghkmnpqrstuvwxyz23456789") for _ in range(12))
        self.freq = self._freq()

    @staticmethod
    def _ps(script: str, stdin: str = "") -> str:  # (names and passwords go in by stdin, not on the command line)
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], input=stdin, text=True, timeout=90,
                             capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if out.returncode:
            raise NoWifi("Windows didn't open the PC's own Wi-Fi.")
        return out.stdout

    def _freq(self) -> int:
        """The hotspot shares the radio with the PC's Wi-Fi, so it sits on the same channel."""
        text = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, timeout=20,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.decode("utf-8", "replace")
        return frequency(text)

    def open(self) -> None:
        was = json.loads(self._ps(HOTSPOT + "if($m.TetheringOperationalState -eq 'On'){throw 'already on'}; "
                                            "@{n=$c.Ssid;k=$c.Passphrase}|ConvertTo-Json -Compress"))
        self.was = (was["n"], was["k"])
        self._set(self.name, self.key)
        self._ps(HOTSPOT + "$r=Wait-Op ($m.StartTetheringAsync()) $R; if($r.Status -ne 'Success'){throw $r.Status}")
        self.on = True
        # one question by Windows: the address a tracker looks for, on the hotspot only and until it closes,
        # and a door in the firewall for this address, these two ports and that small network alone
        n = self._ps("(Get-NetIPAddress -IPAddress 192.168.137.1).InterfaceIndex").strip()  # (Windows' own address for a hotspot)
        if not n.isdigit():
            raise NoWifi("Windows doesn't say which card the PC's own Wi-Fi is.")
        line = spot_line(int(n))
        PcWifi._as_admin(line)
        end = time.monotonic() + 12.0
        while time.monotonic() < end:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind((SPOT, 0))
                return
            except OSError:
                time.sleep(0.3)
        raise NoWifi("Windows didn't take the address for the PC's own Wi-Fi.")

    def _set(self, name: str, key: str) -> None:
        self._ps(HOTSPOT + "$in=[Console]::In.ReadToEnd()|ConvertFrom-Json; $c.Ssid=$in.n; $c.Passphrase=$in.k; Wait-Act ($m.ConfigureAccessPointAsync($c))",
                 json.dumps({"n": name, "k": key}))

    def close(self) -> None:
        for what in ((lambda: self._ps(HOTSPOT + "$null=Wait-Op ($m.StopTetheringAsync()) $R")) if self.on else None,
                     (lambda: self._set(*self.was)) if self.was else None):
            if what is not None:
                try:
                    what()
                except Exception as exc:
                    self.log(f"The PC's own Wi-Fi: {exc!r}")
        self.on, self.was = False, None


def spot_line(n: int) -> str:
    """(no quotes in it: it goes through two shells)"""
    rule = "name=PixelTrackingRoom"
    return (f"netsh interface ipv4 add address name={n} address={SPOT} mask=255.255.255.0 store=active && "
            f"netsh advfirewall firewall delete rule {rule} & "
            f"netsh advfirewall firewall add rule {rule} dir=in action=allow protocol=TCP localport=8053,8054 localip={SPOT} remoteip=192.168.49.0/24")


def frequency(text: str) -> int:
    """MHz out of what netsh says, in any language: the one line whose value is just a channel number."""
    band5 = "5 GHz" in text or "5GHz" in text
    for line in text.splitlines():
        value = line.rsplit(":", 1)[-1].strip()
        if ":" in line and value.isdigit() and re.search(r"(kan|chan|can)", line.lower()):
            n = int(value)
            if n <= 14 and not band5:
                return 2407 + 5 * n if n < 14 else 2484
            if n in (36, 40, 44, 48, 149, 153, 157, 161, 165):
                return 5000 + 5 * n
            raise NoWifi(f"Your Wi-Fi is on channel {n}. The PC can't open its own Wi-Fi there.")
    raise NoWifi("Windows doesn't say on which channel your Wi-Fi is.")
