"""utk-bridge: talk to the trackers the way VIVE's own software does.

What it sends was recorded by others from the USB cable and is described in
github.com/uzugu/vive-ultimate-linux and github.com/Rytaryu/OpenUT (facts only, no code taken):

* a known tracker's place on the dongle is "woken", it isn't paired again. That
  leaves the others alone and it comes back by just being switched on;
* mode 21 is everyday tracking with the room it saved, 11 follows another
  tracker's room, and 20 starts a NEW room (the old one is gone);
* one that follows asks for the Wi-Fi of the one with the room (WS), gets it,
  and FW1 makes it connect and fetch the room."""

import struct
import time

QUERY, CHANGE = 0x1E, 0x1D
PAIR, WAKE = 0, 2  # what CHANGE can do (5 and 6 forget trackers: never sent)
KNOWN, CONNECTING, CONNECTED = 0x02000000, 0x08000000, 0x10000000  # in a slot's state
HOST, CLIENT, NEW_ROOM = 21, 11, 20
HZ60 = ("US", "CA", "MX", "BR", "KR", "TW", "PH", "CO", "PE", "SA")


def slots_in(resp: bytes):
    """The five slot states in the dongle's answer."""
    for at in range(4, 16):
        if len(resp) < at + 20:
            break
        words = struct.unpack("<5L", bytes(resp[at:at + 20]))
        if all(w & 0xFF in (3, 5, 6, 7, 8) and w >> 24 < 0x80 for w in words):
            return list(words)
    return None


class HubWay:
    hub_way = False
    busy = False  # a room is being made or handed over right now
    one_room = False  # all share the room of one of them

    def begin_hub_way(self):
        self.hub_way = True
        self.has_room = set()  # serial numbers of those that have the shared room
        self.due, self.wants, self.asked, self.freed = {}, set(), 0.0, {}
        self.next_look, self.paired_once = 0.0, False
        self.fetching = {}  # slot -> since when it is fetching the shared room
        self.sees = {}  # slot -> False while it says that it sees too little
        self.mine = {}  # slot -> (name, password, frequency) of the PC's own Wi-Fi, for the one that gets its room from the PC
        self.fast = {}  # slot -> when it last said that it was turned too fast

    # -- the dongle's five places
    def look(self):
        out = bytes([0, QUERY, 1])
        try:
            self.device_hid1.send_feature_report(out + bytes(0x41 - len(out)))
            for _ in range(10):
                resp = bytes(self.device_hid1.get_feature_report(0, 0x40))
                if QUERY in resp[:2]:
                    return slots_in(resp)
        except Exception:
            pass
        return None

    def change(self, what, slots):
        self.send_cmd(CHANGE, bytes([what, 1] + [int(i in slots) for i in range(5)]))

    def free(self, idx, now=None):
        """It says it goes off, or is silent: let it connect again when it comes back."""
        now = now or time.time()
        if now - self.freed.get(idx, -1e9) > 10.0:
            self.freed[idx] = now
            self.change(WAKE, [idx])
            print(f"slot {idx}: waiting for its tracker again.", flush=True)

    def tend(self):
        now = time.time()
        for idx, at in list(self.due.items()):
            if now >= at:
                self.start_tracker(idx)
        self.gather(now)
        if self.wants and not self.host_ssid and self.current_host_id >= 0 and self.asked and now - self.asked > 9.0:
            self.asked = 0.0
            self.start_tracker(self.current_host_id, HOST)  # it doesn't tell its Wi-Fi: once more from the start
        if now < self.next_look:
            return
        self.next_look = now + 10.0
        slots = self.look()
        if slots is None:
            return
        sleeping = [i for i, w in enumerate(slots) if w & KNOWN and not w & (CONNECTING | CONNECTED)]
        if sleeping:
            self.change(WAKE, sleeping)
        empty = [i for i, w in enumerate(slots) if not w & KNOWN]
        if empty and not self.paired_once:
            self.change(PAIR, empty)
        if not self.paired_once:
            print("dongle: " + " ".join(f"{w:#010x}" for w in slots) + f", woke {sleeping}, open for new ones {empty}", flush=True)
        self.paired_once = True

    def gather(self, now):
        """One that came on alone made do with a room of its own: once somebody
        with the shared room is on, it gets that one."""
        if not self.one_room or self.busy or not self.running(self.current_host_id) \
                or self.tracker_serial[self.current_host_id] not in self.has_room:
            return
        for i in range(5):
            if i != self.current_host_id and self.running(i) and i in self.host_slots and self.tracker_serial[i] \
                    and self.tracker_serial[i] not in self.has_room and now - self.init_time[i] > 20.0:
                self.start_tracker(i, CLIENT)
                return

    def somebody_with_the_room(self, but):
        for i in [self.current_host_id, *range(5)]:
            if i != but and i >= 0 and self.running(i) and self.tracker_serial[i] in self.has_room:
                return i
        return None

    def fetch_from(self, idx, other):
        """This one has lost the shared room; the other one still has it."""
        self.has_room.discard(self.tracker_serial[idx])
        self.current_host_id, self.host_ssid = other, ""
        self.start_tracker(idx, CLIENT)

    # -- a tracker
    def running(self, idx):
        return idx is not None and idx >= 0 and time.time() - self.pose_at[idx] < 3.0

    def tell(self, idx, *lines):
        for line in lines:
            self.send_ack_to(idx, line)

    def role(self, idx):
        if not self.one_room or self.current_host_id == idx:
            return HOST
        if self.running(self.current_host_id) and (not self.has_room or self.tracker_serial[self.current_host_id] in self.has_room):
            return CLIENT
        if not self.has_room or self.tracker_serial[idx] in self.has_room:
            return HOST
        for i in range(5):  # it doesn't have the room, but another one that is on does
            if i != idx and self.running(i) and self.tracker_serial[i] in self.has_room:
                self.start_tracker(i, HOST)
                return CLIENT
        return HOST

    def start_tracker(self, idx, mode=None):
        self.due.pop(idx, None)
        self.tracker_initialized[idx], self.init_time[idx] = True, time.time()
        mode = self.role(idx) if mode is None else mode
        country = str(self.wifi_info.get("country", "US")).upper()
        if mode == CLIENT:
            self.host_slots.discard(idx)
            if self.current_host_id == idx:
                self.current_host_id = -1
            self.connected_to_host[idx] = self.has_host_map[idx] = False
            self.fetching[idx] = time.time()
        else:
            self.fetching.pop(idx, None)
            self.host_slots.add(idx)
            if self.one_room or self.current_host_id == -1:
                self.current_host_id = idx
            if self.current_host_id == idx:
                self.host_ssid, self.asked = "", time.time() if self.wants else 0.0
        if self.tracker_serial[idx] is None:
            self.tell(idx, "ADS")
        self.tell(idx, f"ANI{idx}", f"ACF{60 if country in HZ60 else 50}", f"ATS{int(time.time())}", f"Wc{country}",
                  "FW2", f"ATM{mode}", "pAS_TS0")

    def new_room(self, idx):
        self.tell(idx, "FW2", f"Wc{str(self.wifi_info.get('country', 'US')).upper()}", f"ATM{NEW_ROOM}")

    def give_wifi(self, idx):
        self.wants.discard(idx)
        name, key, freq = self.mine.get(idx) or (self.host_ssid, self.host_passwd, self.host_freq)
        self.tell(idx, f"Wc{str(self.wifi_info.get('country', 'US')).upper()}", f"Wf{freq}", f"Ws{name[:8]}",
                  *(f"Wt{name[i:i + 8]}" for i in range(8, len(name), 8)), f"Wp{key}", "FW1")

    def heard(self, idx, text):
        """A line from a tracker. True: nothing else has to look at it."""
        if text.startswith("NAZZ"):  # it has said who it is
            if idx in self.due:
                self.start_tracker(idx)
            return True
        if text[:3] in ("APF", "APR"):
            self.free(idx)
            return True
        if text.startswith("WE"):
            if idx == self.current_host_id and self.one_room and not self.host_ssid:
                self.tell(idx, "FW2", "WH")
            return True
        if text.startswith("WH"):
            if text.count(",") >= 2 and (idx == self.current_host_id or self.one_room and self.wants and idx not in self.wants):
                self.current_host_id = idx  # (after a restart of the app it isn't known whose Wi-Fi is open)
                self.host_ssid, self.host_passwd, self.host_freq = text[2:].split(",")[:3]
                self.asked = 0.0
                for i in list(self.wants):
                    self.give_wifi(i)
            return True
        if text.startswith("WS"):
            if self.host_ssid or idx in self.mine:
                self.give_wifi(idx)
            else:
                self.wants.add(idx)
                if self.current_host_id >= 0 and not self.asked:
                    self.asked = time.time()
                    for i in range(5):
                        if i == self.current_host_id or i != idx and i in self.host_slots and self.running(i):
                            self.tell(i, "FW2", "WH")
            return True
        if text.startswith("p94:0:1:"):  # by its timing: 2 when it is too dark or bare to find its place, 1 when it is fine
            self.sees[idx] = text[8:9] != "\x02"
            return True
        if text.startswith("p94:0:2:"):  # came with every turn above 300 degrees a second; off again 3 s later
            if text[8:9] == "\x01":
                self.fast[idx] = time.time()
            return True
        if text.startswith("P61:"):  # may tell several things at once
            for part in text[4:].split(":"):
                if part.startswith("3,"):
                    self.has_host_map[idx] = part[2:].strip("\0 ") not in ("0", "")
            return False
        return text.startswith("LS")
