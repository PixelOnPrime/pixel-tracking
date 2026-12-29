![Pixel Tracking: trackers that stay where your hands are, because your headset can see them](pictures/banner.png)

# Pixel Tracking

Keeps your VR trackers where they belong. It works with VIVE Ultimate Trackers, without running VIVE Hub, and with SlimeVR trackers on your thighs, chest and hip.

**[Download the newest version (ZIP)](https://github.com/PixelOnPrime/pixel-tracking/archive/refs/heads/main.zip)** and follow [Set it up](#set-it-up).

> **Not official.** This is an independent fan project, made by one person. The app and the covers are not made, checked or supported by HTC, VIVE, Valve, SlimeVR or Pimax. VIVE and VIVE Ultimate Tracker are trademarks of HTC, used here only to say what it works with.

- **Drift gets corrected.** A printed cover with a black and white pattern sits on each tracker. Whenever the headset sees it, the app corrects the tracker.
- **Out of sight is fine.** Behind your back, the tracker carries on by itself.
- **Nothing extra to wear.** No base stations and no tracker on your head. An extra camera is optional.
- **SlimeVR too.** Flat printed plates keep SlimeVR trackers from slowly turning away.
- **Set and forget.** It starts and stops with SteamVR.

![The app window: two trackers and how far off they are, and what the headset sees](pictures/app.png)

*The app window, with example values.*

**Made by Pixel. This is the first public version.**

## What you need

- Windows 10 or 11 and SteamVR
- VIVE Ultimate Trackers with their wireless dongle, or SlimeVR trackers, or both
- A headset whose cameras the PC can use (see the table)
- For the covers: a 3D printer, white filament and matte black paint or a black marker

### Which headsets can read the covers

**Only the Pimax Dream Air (SLAM version) has been tested for real.** All other headsets below are untested. They may work, need changes, or not work at all. Reports are welcome.

| Headset | How | State |
|---|---|---|
| Pimax Dream Air (SLAM) | Pimax software | Tested, works |
| Other Pimax headsets with two cameras | Pimax software | Not tested, should work |
| Valve Index, HTC Vive, Vive Pro | SteamVR cameras (turn the camera on in SteamVR's settings) | Not tested on a real headset, only with simulated pictures |
| Quest, Pico and other streamed headsets | | Can't read the covers, they don't share their cameras with the PC |

If SteamVR's Room View works with your headset, there is a good chance this does too.

**No cameras, or no printer?** VIVE Ultimate Trackers also work without covers, with any SteamVR headset. You then line them up by holding them against a controller for a few seconds, and nothing corrects them while you play.

## Set it up

About 15 minutes, plus printing.

**1. Pair your trackers once** *(VIVE Ultimate Trackers only)*
Pair them with the dongle in VIVE Hub, then close VIVE Hub. You don't need it any more after that.

**2. Install the SteamVR driver** *(VIVE Ultimate Trackers only)*
The app shows your trackers in SteamVR through a free driver called [Virtual Motion Tracker](https://gpsnmeajp.github.io/VirtualMotionTrackerDocument/setup/).

1. Download it from its page, unpack it into a folder where it can stay, and start `vmt_manager.exe`. If Windows asks about the firewall, allow it.
2. Click **Install**, then restart SteamVR.
3. Start `vmt_manager.exe` again, open **Room Setup** and click **Set Room Matrix**.

**3. Get Pixel Tracking**
[Download the ZIP](https://github.com/PixelOnPrime/pixel-tracking/archive/refs/heads/main.zip), right-click it and choose **Extract All**. Put the folder where it can stay, because the app runs from there.

**4. Double-click `Start Trackers.bat`**
The first time, it sets itself up inside its folder. That takes a few minutes and needs internet. If Python is missing on your PC, it offers to install it. If Windows shows a warning, click **More info** and **Run anyway**, or **Run**.

**5. Follow the first steps in the app**
It asks which trackers and headset you have, tells you what to print, and shows with green lights when everything is connected and read.

After it has run once together with SteamVR, it starts and stops with SteamVR.

### Something doesn't work?

| What you see | What to do |
|---|---|
| The trackers show up in the app but not in SteamVR | The driver from step 2 is missing, or SteamVR has blocked it: SteamVR Settings > Startup/Shutdown > Manage Add-ons, turn **vmt** on |
| "Plug in the VIVE dongle and close VIVE Hub" | VIVE Hub still runs in the background. Quit it from the taskbar's hidden icons |
| The headset doesn't read a cover | Run `Check Covers.bat` with SteamVR running. More light and matte paint help most |
| A tracker keeps losing its place | Do a **Room sweep** (Room page), and leave a light on |
| Setting up fails | Check your internet and start `Start Trackers.bat` again. It carries on where it stopped |

Still stuck? See [Support](#support).

## Covers

Everything to print is in the [`covers`](covers) folder.

| Files | For | How to print |
|---|---|---|
| `All_Around_Left`, `All_Around_Right`, `All_Around_Spare` | VIVE Ultimate Trackers. A thin skin with a pattern on every side, so it is read from almost any angle. **Take these if you can.** | White, with support |
| `Cover_Left`, `Cover_Right`, `Cover_Third` | VIVE Ultimate Trackers. Easier to print, but only read from above and from the sides | White, standing the way they are in the file, 8 mm brim |
| `Plate_0_left_thigh`, `Plate_1_right_thigh`, `Plate_2_chest`, `Plate_3_hip` | SlimeVR trackers | White, lying flat |

1. Paint only the raised parts black, matte if you can. Shine hides the pattern.
2. Stick each one on its tracker with double-sided tape. Keep the tracker's cameras, buttons and USB port free.
3. Look at a cover and turn your hand slowly for a few seconds. The app works out which cover is on which tracker.
4. Run **Fine tuning** once (Calibration page). It measures how the cover really sits on its tracker.

Playing in the dark? You can try [covers that light themselves with infrared LEDs](docs/glowing_covers.md). This is experimental.

## SlimeVR

SlimeVR trackers know up and down very well, but slowly lose which way is forward. Stick the plates flat on your thigh, chest and hip trackers, only the ones you wear. After a full reset in SlimeVR, look down at them for a moment while you slowly lift each knee. From then on, the app straightens them whenever your headset sees them.

It only turns them sideways. How they tilt stays SlimeVR's job.

## A webcam as an extra eye

A webcam or a phone can watch the hand covers too, a bit like a base station. It helps most when you lie down or your hands are outside the headset's view. It is off by default (Settings).

Put it where it sees you, and then just play: whenever the headset and the webcam see a cover at the same time, the app learns a bit more about where the webcam stands. Its light at the bottom left turns green when it helps. If you move the webcam, it notices and learns again. Its pictures are never saved or sent.

## The room

Trackers find their place by what they remember of your room. The Room page helps them with that:

- **Room sweep** guides you by voice while you carry the trackers around the room, and also around the bed or chair where you play.
- **The others learn it too.** All trackers can share the same room, so you only sweep once.
- **Copy to this PC** keeps a copy of the room, checks how good it is and marks weak spots.

## Privacy and safety

- The app sends nothing to the internet. During setup it downloads its parts from PyPI and GitHub, and the first time its window opens it downloads that window's parts from PyPI.
- Headset camera and webcam pictures are looked at in memory and thrown away. They are never saved or sent.
- "Copy to this PC" keeps a copy of a tracker's room in `room_copies`. That copy holds pictures the tracker took of your room. It stays on your PC, so don't share that folder.
- The app never asks for, looks up or stores where you are. Settings, tracker serial numbers and the log stay in the app's folder. Look through `bridge.log` before you share it.
- The window talks to the app only inside your PC, and requests from websites are refused.
- "Keep a recording of positions" is off unless you turn it on. It stores numbers, never pictures.
- "Show as VIVE Ultimate Trackers" is off unless you turn it on. It copies HTC's 3D model from your own VIVE Hub installation into VMT's folder and keeps the original.

**Removing it:** turn off "Start with SteamVR" in Settings, quit the app and delete its folder and its desktop icon. VMT has its own Uninstall button.

## How it works

`utk_bridge.py` reads the trackers through the dongle and sends their positions to SteamVR through VMT. `markers.py` finds the covers in the camera pictures from `pimax_link.py` or `steamvr_cameras.py`, and `roomcam.py` in those of a webcam. `fusion.py` combines them. `roommap.py` remembers the correction for each part of the room, and `slimevr_link.py` talks to SlimeVR.

Run the tests with `python get_protocol.py` and then `python -m pytest tests` (needs `pytest` and `opencv-python-headless`).

What changed in each version is in the [changelog](CHANGELOG.md).

## Thanks

- [Kokoro](https://github.com/hexgrad/kokoro) (Apache-2.0), the voice that recorded what the app says.
- [pyvut](https://github.com/nijkah/pyvut) by nijkah, built on [vive_ultimate_tracker_re](https://github.com/shinyquagsire23/vive_ultimate_tracker_re) by shinyquagsire23. They worked out how to talk to the trackers. pyvut has no licence file, so it isn't included here: setup downloads it from its author and applies this app's changes.
- [OpenUT](https://github.com/Rytaryu/OpenUT) by Rytaryu (MIT), [UTK-WiFi-MapHub](https://github.com/Kanaeasda-cloud/UTK-WiFi-MapHub) by its contributors (MIT) and [vive-ultimate-linux](https://github.com/uzugu/vive-ultimate-linux) by uzugu. They described how the trackers save and share a room. This app's code for it is its own.
- [Virtual Motion Tracker](https://github.com/gpsnmeajp/VirtualMotionTracker) by gpsnmeajp
- [openxr-steamvr-passthrough](https://github.com/Rectus/openxr-steamvr-passthrough) by Rectus, which showed how different headsets describe their cameras

## Support

Questions or problems? Message me on Discord: **pixel_onprime**

If something doesn't work, tell me which headset you use and what `bridge.log` says. Look through that file first, it holds your trackers' serial numbers.

## Licence

Free to use for yourself. Sharing copies, selling it or passing it off as your own is not allowed, see [LICENSE](LICENSE). This covers the files that come with the app, not the software it downloads.
