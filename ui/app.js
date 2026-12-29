// Pixel Tracking window: polls the bridge for its state and sends actions.
"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

let last = null;
let sweepShown = false;
let failures = 0;
const pendingSettings = new Map(); // setting -> [value, until]
const rows = new Map(); // tracker key -> <li>

async function act(body) {
  try {
    await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (e) { /* the next poll shows the app as offline */ }
  setTimeout(poll, 120);
}

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const st = await r.json();
    failures = 0;
    $("offline").hidden = true;
    if (st && st.time) { last = st; render(st); }
  } catch (e) {
    failures += 1;
    if (failures >= 3) $("offline").hidden = false;
  }
}

function setLink(el, up, label) {
  el.classList.toggle("up", up === true);
  el.classList.toggle("down", up === false);
  el.title = label;
}

// green: it knows where it stands and helps. Grey: still finding that out. Red: it can't be opened.
function linkRoomCam(st) {
  const el = $("link-room-cam"), c = st.room_camera || {}, now = c.source || "";
  el.hidden = !st.settings.room_camera;
  if (el.hidden) return;
  const name = now.startsWith("name:") ? now.slice(5).split("[")[0].trim() : "Webcam";
  const up = { on: true, off: false }[c.state];
  el.lastElementChild.textContent = name + (c.state === "learning" ? ` (learning ${c.learned}%)` : "");
  setLink(el, up === undefined ? null : up, `${name}: ` + ({
    on: c.recent && c.recent.length ? "helping, and sees a cover right now" : "ready to help, no cover in sight",
    learning: "on, but it doesn't know yet where it stands, so it doesn't help yet",
    starting: "starting",
    off: "can't be opened (is another program using it?)",
  }[c.state] || "starts together with VR"));
}

function render(st) {
  // connections
  const dongleOk = st.dongle === "connected" || st.dongle === "SIMULATED";
  setLink($("link-dongle"), dongleOk ? true : (st.dongle === "not found" ? false : null),
    `Dongle: ${st.dongle}`);
  setLink($("link-steamvr"), st.mode === "test" ? null : st.steamvr, st.steamvr ? "SteamVR: connected" : "SteamVR: not running");

  // next step
  const next = $("next");
  const anyOn = st.trackers.some((t) => t.on);
  $("next-text").textContent = st.todo || (anyOn ? "Everything is tracking" : "");
  next.classList.toggle("done", !st.todo && anyOn);
  const cams = st.qr && st.settings.hand_markers ? st.qr.state === "on" : null;
  setLink($("link-qr"), cams === false ? null : cams, cams ? "Headset cameras: on" : "Headset cameras: off");
  linkRoomCam(st);

  $("version").textContent = st.version ? `Version ${st.version}` : "";
  renderWizard(st);
  renderCalibration(st);
  renderRoom(st);
  renderQr(st);
  renderTrackers(st);
  renderFigure(st);
  renderWear(st);
  renderLook(st);
  renderGuide(st);
  renderSettings(st);
  renderSmoothing(st);
  renderRoomCam(st);
  renderLog(st);
}

function renderCalibration(st) {
  const job = st.job;
  const box = $("calib");
  // (the Room page shows the sweep itself, bigger)
  const own = !!job && job.kind === "sweep" && !!job.dials;
  if (own && !sweepShown && job.phase === "waiting") openPage("room");
  sweepShown = own;
  box.hidden = !job || (own && document.body.dataset.page === "room");
  $("calib-live").hidden = !job;
  box.classList.toggle("failed", !!job && job.phase === "failed");
  box.classList.toggle("done", !!job && job.phase === "done");
  const auto = st.settings.auto_calibration;
  $("auto-text").textContent = auto
    ? "Hold the tracker tight against a controller and move them together for about 6 seconds. The app notices and calibrates by itself. Walk a few steps while you do it, so it also fits further away."
    : "Automatic calibration is off. You can turn it on in Settings, or calibrate by hand below.";
  const canCal = st.mode === "run" && st.steamvr;
  document.querySelectorAll("[data-cal]").forEach((b) => { b.disabled = !canCal; });
  $("cal-note").hidden = canCal || st.mode !== "run";
  const covered = st.trackers.filter((t) => t.on && t.cover);
  $("fine-tune").disabled = !canCal || !covered.length || !!(job && job.phase !== "done" && job.phase !== "failed");
  $("fine-note").textContent = !covered.length ? "Look at a tracker with a QR cover first."
    : covered.map((t) => `${t.name}: ${t.tuned ? `fine tuned on ${t.tuned}` : "not fine tuned yet"}.`).join(" ");
  if (!job) return;
  const sweep = job.kind === "sweep";
  const fine = job.kind === "finetune";
  const titles = {
    waiting: `Calibrating with the ${job.how}`,
    countdown: `Get ready: ${job.how}`,
    moving: "Keep moving them together",
    done: "Calibrated",
    failed: "Calibration stopped",
  };
  const fineTitles = { waiting: `Fine tuning ${job.how}`, moving: `Fine tuning ${job.how}`, done: "Fine tuning is done", failed: "Fine tuning didn't work" };
  const sweepTitles = { waiting: "Room sweep", moving: "Room sweep", done: "The room is saved", failed: "Room sweep stopped" };
  const copyTitles = { waiting: "Copying the room", moving: "Copying the room", done: "The room is on this PC", failed: "The room was not copied" };
  const copy = job.kind === "copy";
  $("calib-title").textContent = (copy ? copyTitles : sweep ? sweepTitles : fine ? fineTitles : titles)[job.phase] || "Calibration";
  $("calib-msg").textContent = job.message;
  $("calib-count").textContent =
    job.phase === "done" ? "✓" : job.phase === "failed" ? "!" : fine || sweep || copy ? `${Math.round((job.progress || 0) * 100)}%` : (job.seconds_left || "…");
  $("calib-bar").style.width = `${Math.round((job.progress || 0) * 100)}%`;
  const live = job.phase === "waiting" || job.phase === "countdown" || job.phase === "moving";
  $("calib-cancel").textContent = live ? "Cancel" : "Close";
  $("calib-cancel").dataset.action = live ? "cancel_calibration" : "dismiss_calibration";
}

// One dial per tracker: a ring of twelve directions around the floor it knows.
const RING = Array.from({ length: 12 }, (_, i) => {
  const a = (i * 30 + 2.5) * Math.PI / 180, b = (i * 30 + 27.5) * Math.PI / 180, r = 92;
  const at = (t) => `${(r * Math.sin(t)).toFixed(1)} ${(-r * Math.cos(t)).toFixed(1)}`;
  return `M${at(a)}A${r} ${r} 0 0 1 ${at(b)}`;
});

function dial(d) {
  const spots = d.spots || [], ways = new Set(d.ways || []);
  let floor = "";
  if (spots.length) {
    const xs = spots.map((s) => s[0]), zs = spots.map((s) => s[1]);
    const cx = (Math.min(...xs) + Math.max(...xs) + 1) / 2, cz = (Math.min(...zs) + Math.max(...zs) + 1) / 2;
    const far = Math.max(2.5, ...spots.map((s) => Math.hypot(s[0] + 0.5 - cx, s[1] + 0.5 - cz) + 0.7));
    const u = Math.min(17, 76 / far), gap = Math.min(1.5, u * 0.12);
    floor = spots.map((s) => `<rect x="${((s[0] - cx) * u + gap / 2).toFixed(1)}" y="${((s[1] - cz) * u + gap / 2).toFixed(1)}" ` +
      `width="${(u - gap).toFixed(1)}" height="${(u - gap).toFixed(1)}" rx="${Math.min(3, u / 5).toFixed(1)}"/>`).join("");
    if (d.here) floor += `<circle class="here" cx="${((d.here[0] - cx) * u).toFixed(1)}" cy="${((d.here[1] - cz) * u).toFixed(1)}" r="5"/>`;
  }
  return `<svg viewBox="-100 -100 200 200" aria-hidden="true"><g class="ring">` +
    RING.map((p, i) => `<path d="${p}"${ways.has(i) ? ' class="on"' : ""}/>`).join("") + `</g><g class="floor">${floor}</g></svg>`;
}

function when(text) { // "2026-01-02 04:23" -> "today at 04:23"
  const [day, time] = text.split(" "), d = new Date(`${day}T12:00`), now = new Date();
  const days = Math.round((now.setHours(12, 0, 0, 0) - d) / 864e5);
  return days === 0 ? `today at ${time}` : days === 1 ? `yesterday at ${time}`
    : `on ${d.toLocaleDateString("en-GB", { day: "numeric", month: "long" })}`;
}

function renderRoom(st) {
  const job = st.job && st.job.kind === "sweep" && st.job.dials ? st.job : null;
  const live = !!job && job.phase !== "done" && job.phase !== "failed";
  const page = document.querySelector('.page[data-page="room"]');
  page.classList.toggle("live", live);
  $("room-title").textContent = live ? ["Hold them still", "Walk the room", "Sit or lie down", "Saving the room"][job.step]
    : job ? (job.phase === "done" ? "The room is saved" : "Room sweep stopped") : "Your room";
  $("room-lead").textContent = job ? job.message
    : "Each tracker learns the room with its own cameras. Do a sweep once before you play, with every tracker switched on, the spare too.";
  const button = $("sweep");
  button.textContent = live ? "Stop" : "Start room sweep";
  button.classList.toggle("quiet", live);
  button.dataset.action = live ? "cancel_calibration" : "sweep";
  button.disabled = !live && !(st.dongle === "connected" || st.dongle === "SIMULATED") || !live && !!st.job && !job;
  $("copy-room").hidden = live;
  $("copy-room").disabled = st.dongle !== "connected" || !!(st.job && st.job.phase !== "done" && st.job.phase !== "failed")
    || !Object.values(st.rooms || {}).some((r) => !r.lost);
  $("sweep-save").hidden = !live || job.step === 0 || job.saving;
  $("steps").hidden = !live;
  [...$("steps").children].forEach((li, i) => {
    li.className = live && i < job.step ? "past" : "";
    if (live && i === job.step) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
  });
  const rooms = st.rooms || {};
  const list = job && job.dials.length ? job.dials.map((d) => ({
    ...d, tone: !live ? (rooms[d.key] ? "ok" : "") : d.lost && !job.saving ? "warn" : d.part >= 1 ? "ok" : "",
    note: !live ? (rooms[d.key] ? "Knows the room" : "Not saved") : job.saving ? "Saving" : d.lost ? "Lost, hold it still"
      : job.step === 0 ? "Ready" : d.part >= 1 ? "Seen enough" : `${Math.round(d.part * 100)}% seen`,
  })) : st.trackers.map((t) => {
    const r = rooms[t.key];
    return r && r.lost ? { name: t.name, tone: "warn", note: "Forgot the room, sweep again" }
      : { ...(r || {}), name: t.name, tone: r ? "ok" : "", note: r ? `Saved ${when(r.when)}` : "Doesn't know the room yet" };
  });
  const html = list.map((d) => `<li class="dial ${d.tone}">${dial(d)}<h3>${esc(d.name)}</h3><p>${esc(d.note)}</p></li>`).join("");
  if ($("dials").dataset.html !== html) { $("dials").innerHTML = html; $("dials").dataset.html = html; }
  $("dial-key").hidden = !list.some((d) => (d.spots || []).length || live);
}

function renderQr(st) {
  const q = st.qr;
  $("qr").hidden = !q || !st.settings.hand_markers;
  if ($("qr").hidden) return;
  const seeing = q.codes.filter((c) => c.seen);
  $("qr").classList.toggle("seeing", seeing.length > 0);
  $("qr-msg").textContent =
    q.state !== "on" ? "The headset's cameras are off. Start the headset to use the QR covers."
    : seeing.length ? "The cameras and the trackers are working together."
    : q.codes.length ? "Covers out of sight. The trackers carry on by themselves."
    : "Hold a QR cover in front of the headset.";
  $("qr-list").innerHTML = q.codes.map((c) =>
    `<li class="${c.seen ? "on" : ""}"><b>${esc(c.name.charAt(0).toUpperCase() + c.name.slice(1))}</b>` +
    `<span>${c.seen ? `${c.cm} cm away` : `last seen ${c.ago < 60 ? `${c.ago} s` : `${Math.round(c.ago / 60)} min`} ago`}</span></li>`).join("");
  $("qr-dots").innerHTML = seeing.map((c) => {
    const x = Math.max(-88, Math.min(88, c.right)), y = Math.max(-64, Math.min(64, -c.up));
    const r = Math.max(6, Math.min(16, 420 / Math.max(c.cm, 1)));
    return `<g transform="translate(${x} ${y})"><rect x="${-r}" y="${-r}" width="${2 * r}" height="${2 * r}" rx="2"/>` +
      `<text y="${r + 13}">${c.side === "left" ? "L" : c.side === "right" ? "R" : ""}</text></g>`;
  }).join("");
}

function renderWizard(st) {
  const w = st.wizard;
  $("wizard").hidden = !w;
  $("hand-setup").disabled = st.mode !== "run" || (w && w.phase === "running");
  if (!w) return;
  $("wizard").classList.toggle("done", w.phase === "done");
  $("wizard-step").textContent = w.phase === "done" ? "✓" : w.phase === "failed" ? "!" : (w.side === "left" ? "L" : "R");
  $("wizard-msg").textContent = w.message;
  $("wizard-cancel").textContent = w.phase === "running" ? "Cancel" : "Close";
}

// The big number: how far off the tracker is, live while its cover is seen.
function metric(t, mode) {
  if (mode === "test" || !t.on || t.kind !== "ok" || !t.calibrated || t.needs_cal) return null;
  if (t.live_mm != null) return [t.live_mm, "off, live"];
  return [Math.round(t.cal_mm), "off when calibrated"];
}

function calText(t, mode) {
  if (mode === "test" || !t.on) return ["", false];
  if (!t.calibrated) return ["Needs calibration", true];
  if (t.needs_cal) return ["New room map: calibrate it again", true];
  return [t.follow || "", false];
}

function infoText(t) {
  const parts = [];
  if (t.calibrated) parts.push(`Calibrated to ${t.cal_mm} mm${t.cal_m ? ` over ${t.cal_m} m` : ""}${t.cal_when ? ` on ${t.cal_when}` : ""}`);
  if (t.on && t.hz) parts.push(`${t.hz} updates a second`);
  if (t.on && t.map) parts.push(t.map.charAt(0).toUpperCase() + t.map.slice(1));
  if (t.firmware) parts.push(`Firmware ${t.firmware}`);
  return parts.map((p) => `${p}.`).join(" ");
}

function makeRow(t, st) {
  const li = $("tracker-row").content.firstElementChild.cloneNode(true);
  li.dataset.key = t.key;
  const sel = li.querySelector(".t-role");
  for (const [id, label] of st.roles) {
    const o = document.createElement("option");
    o.value = id; o.textContent = label;
    sel.appendChild(o);
  }
  sel.addEventListener("change", () => act({ action: "role", key: t.key, role: sel.value }));
  const useSel = li.querySelector(".t-use-select");
  for (const [id, label] of st.hand_uses) {
    const o = document.createElement("option");
    o.value = id; o.textContent = label;
    useSel.appendChild(o);
  }
  useSel.addEventListener("change", () => act({ action: "hand_use", key: t.key, use: useSel.value }));
  const more = li.querySelector(".t-more"), extra = li.querySelector(".t-extra");
  more.addEventListener("click", () => {
    extra.hidden = !extra.hidden;
    more.textContent = extra.hidden ? "More" : "Less";
    more.setAttribute("aria-expanded", String(!extra.hidden));
  });
  const nameBtn = li.querySelector(".t-name");
  const input = li.querySelector(".t-rename");
  nameBtn.addEventListener("click", () => {
    input.value = nameBtn.textContent;
    nameBtn.hidden = true; input.hidden = false; input.focus(); input.select();
  });
  const finish = (save) => {
    if (input.hidden) return;
    const v = input.value.trim();
    input.hidden = true; nameBtn.hidden = false;
    if (save && v && v !== nameBtn.textContent) { nameBtn.textContent = v; act({ action: "rename", key: t.key, name: v }); }
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") finish(true);
    if (e.key === "Escape") finish(false);
  });
  input.addEventListener("blur", () => finish(true));
  li.querySelectorAll("[data-act]").forEach((b) => {
    b.addEventListener("click", () => {
      const what = b.dataset.act;
      if (b.dataset.armed !== "1") { // ask once more before doing it
        const label = b.textContent;
        b.dataset.armed = "1"; b.textContent = "Sure?";
        setTimeout(() => { b.dataset.armed = ""; b.textContent = label; }, 3000);
        return;
      }
      b.dataset.armed = "";
      act({ action: what, key: t.key });
    });
  });
  return li;
}

function renderTrackers(st) {
  const list = $("trackers");
  $("empty").hidden = st.trackers.length > 0;
  const seen = new Set();
  st.trackers.forEach((t, i) => {
    seen.add(t.key);
    let li = rows.get(t.key);
    if (!li) { li = makeRow(t, st); rows.set(t.key, li); }
    if (list.children[i] !== li) list.insertBefore(li, list.children[i] || null);
    li.className = `tracker ${t.on ? t.kind : "off"}${t.moving ? " moving" : ""}${t.pressed ? " pressed" : ""}`;
    const badge = li.querySelector(".badge");
    badge.hidden = !(t.moving || t.pressed);
    badge.textContent = t.pressed ? "Button pressed" : "Moving";
    const nameBtn = li.querySelector(".t-name");
    if (!nameBtn.hidden) nameBtn.textContent = t.name;
    const sel = li.querySelector(".t-role");
    if (document.activeElement !== sel) sel.value = t.role || "";
    const role = (st.roles.find(([id]) => id && id === t.role) || [])[1];
    const what = t.on ? t.state.replace(" (map kept)", "") : "Off";
    li.querySelector(".t-state").textContent =
      what.charAt(0).toUpperCase() + what.slice(1) + (role ? `, ${role.charAt(0).toLowerCase()}${role.slice(1)}` : "");
    const m = metric(t, st.mode), box = li.querySelector(".t-metric");
    box.hidden = !m;
    if (m) {
      box.querySelector("b").textContent = `${m[0]} mm`;
      box.querySelector("span").textContent = m[1];
      box.classList.toggle("live", t.live_mm != null);
    }
    const batt = li.querySelector(".t-battery");
    batt.hidden = t.battery == null;
    if (t.battery != null) {
      batt.querySelector(".fill").setAttribute("width", (17 * t.battery / 100).toFixed(1));
      batt.querySelector("span").textContent = `${t.battery}%`;
      batt.querySelector(".bolt").toggleAttribute("hidden", !t.power);
      batt.title = `Battery ${t.battery}%` + (t.power === "charging" ? ", charging" : t.power ? ", on the cable: it holds its battery and fills up once it's switched off" : "");
      batt.classList.toggle("low", t.battery <= 20 && !t.power);
    }
    li.querySelector(".t-info").textContent = infoText(t);
    const [cal, need] = calText(t, st.mode);
    const calEl = li.querySelector(".t-cal");
    calEl.textContent = cal;
    calEl.classList.toggle("need", need && t.on);
    li.querySelector('[data-act="forget_calibration"]').hidden = !t.calibrated;
    const useBox = li.querySelector(".t-use");
    useBox.hidden = !t.side || st.mode !== "run";
    const useSel = li.querySelector(".t-use-select");
    if (document.activeElement !== useSel) useSel.value = t.use || "tracker";
    li.querySelector(".t-use-note").textContent = t.use_note || "";
  });
  for (const [key, li] of rows) {
    if (!seen.has(key)) { li.remove(); rows.delete(key); }
  }
}

function renderFigure(st) {
  const g = $("joints");
  g.textContent = "";
  for (const [role, [x, y]] of Object.entries(SPOTS)) {
    const t = st.trackers.find((o) => o.role === role);
    g.append(svgEl("circle", { class: `joint ${t ? (t.on ? t.kind : "off") : "empty"}`, cx: x, cy: y, r: t ? 13 : 6 }));
  }
  $("figure-note").textContent = st.trackers.some((t) => t.role) ? "" : "Tap the body to say where you wear each one.";
}

// Where each tracker is worn: pick a tracker, then tap the body (seen from behind, so left is left).
const SPOTS = { // role -> [x, y, label x, label y, side of the label]
  headset: [230, 40, 330, 40, 1],
  TrackerRole_LeftShoulder: [178, 116, 100, 88, -1], TrackerRole_RightShoulder: [282, 116, 360, 88, 1],
  TrackerRole_Chest: [230, 142, 230, 166, 0],
  TrackerRole_LeftElbow: [166, 188, 84, 172, -1], TrackerRole_RightElbow: [294, 188, 376, 172, 1],
  TrackerRole_Waist: [230, 230, 230, 254, 0],
  "hand:left": [145, 284, 84, 256, -1], "hand:right": [315, 284, 376, 256, 1],
  "thigh:left": [201, 316, 100, 340, -1], "thigh:right": [259, 316, 360, 340, 1],
  TrackerRole_LeftKnee: [201, 388, 100, 400, -1], TrackerRole_RightKnee: [259, 388, 360, 400, 1],
  TrackerRole_LeftFoot: [200, 474, 100, 474, -1], TrackerRole_RightFoot: [260, 474, 360, 474, 1],
};
let wearing = null; // the tracker that is being placed
const roleName = (st, role) => (st.roles.find(([id]) => id === role) || [])[1] || "";
const part = (name) => name.replace(/^On the h/, "H");

function place(role) {
  const me = last && last.trackers.find((t) => t.key === wearing);
  if (!me) return;
  const other = role && last.trackers.find((t) => t.role === role && t !== me);
  const was = me.role || "", to = was === role ? "" : role; // tapped again: taken off
  if (other) { other.role = was; act({ action: "role", key: other.key, role: was }); } // they swap
  me.role = to;
  act({ action: "role", key: me.key, role: to });
  const next = to && last.trackers.find((t) => !t.role);
  if (next) wearing = next.key;
  renderWear(last); renderFigure(last);
}

function svgEl(name, attrs, text) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}

let wearDrawn = "";
function renderWear(st) {
  if (!$("wear").open) { wearDrawn = ""; return; }
  if (!st.trackers.some((t) => t.key === wearing)) wearing = (st.trackers.find((t) => !t.role) || st.trackers[0] || {}).key;
  const now = JSON.stringify([wearing, st.trackers.map((t) => [t.key, t.name, t.role, t.on, t.moving, t.pressed])]);
  if (now === wearDrawn) return; // keeps what you point at in place
  wearDrawn = now;
  const me = st.trackers.find((t) => t.key === wearing);
  $("wear-help").textContent = me ? `Tap the spot where you wear ${me.name}.` : "Turn your trackers on and they appear here.";
  const ul = $("wear-list");
  ul.textContent = "";
  for (const t of st.trackers) {
    const li = document.createElement("li"), b = document.createElement("button"), n = document.createElement("b"), s = document.createElement("span");
    b.type = "button";
    b.className = t.moving || t.pressed ? "moving" : "";
    b.setAttribute("aria-pressed", String(t.key === wearing));
    n.textContent = t.name;
    s.textContent = part(roleName(st, t.role || "")) + (t.on ? "" : ", off");
    b.append(n, s);
    b.addEventListener("click", () => { wearing = t.key; renderWear(last); });
    li.append(b); ul.append(li);
  }
  const g = $("wear-spots");
  g.textContent = "";
  for (const [role, [x, y, lx, ly, side]] of Object.entries(SPOTS)) {
    const t = st.trackers.find((o) => o.role === role), label = part(roleName(st, role));
    const s = svgEl("g", { class: `spot${t ? " taken" : ""}${t && t.key === wearing ? " mine" : ""}${t && (t.moving || t.pressed) ? " moving" : ""}`,
      role: "button", tabindex: 0, "aria-label": t ? `${label}: ${t.name}` : label });
    if (side) s.append(svgEl("path", { d: `M${x} ${y}L${lx - side * 8} ${ly}` }));
    s.append(svgEl("circle", { class: "hit", cx: x, cy: y, r: 24 }));
    if (side) s.append(svgEl("rect", { class: "hit", x: side > 0 ? lx - 8 : lx - 100, y: ly - 22, width: 108, height: 44 }));
    s.append(svgEl("circle", { class: "pin", cx: x, cy: y, r: t ? 11 : 7 }));
    const anchor = side > 0 ? "start" : side < 0 ? "end" : "middle";
    s.append(svgEl("text", { x: lx, y: ly + (t && side ? -2 : 5), "text-anchor": anchor }, label));
    if (t) s.append(svgEl("text", { class: "who", x: lx, y: ly + (side ? 14 : 20), "text-anchor": anchor }, t.name.length > 15 ? `${t.name.slice(0, 14)}…` : t.name));
    s.addEventListener("click", () => place(role));
    s.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); place(role); } });
    g.append(s);
  }
}
function openWear() { $("wear").showModal(); if (last) renderWear(last); }
for (const id of ["wear-open", "figure"]) $(id).addEventListener("click", openWear);
$("wear-close").addEventListener("click", () => $("wear").close());

// The window's own look.
const COLORS = [["Purple", 295], ["Blue", 260], ["Cyan", 215], ["Green", 155], ["Orange", 55], ["Red", 22], ["Pink", 350]];
let lookHeld = 0; // while it is being changed here, the app's older answer doesn't undo it
let look0 = null;
function showLook(l) {
  const s = document.documentElement;
  s.style.setProperty("--h", l.hue);
  s.dataset.back = l.back;
  s.dataset.size = l.size;
  $("look-hue").value = l.hue;
  if (document.activeElement !== $("look-back")) $("look-back").value = l.back;
  if (document.activeElement !== $("look-size")) $("look-size").value = l.size;
  document.querySelectorAll("#swatches button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.hue) === l.hue)));
}
function setLook(change, save = true) {
  look0 = { ...look0, ...change };
  lookHeld = Date.now() + 2000;
  showLook(look0);
  if (save) act({ action: "look", ...look0 });
}
function renderLook(st) {
  if (!st.look || Date.now() < lookHeld) return;
  if (JSON.stringify(st.look) === JSON.stringify(look0)) return;
  look0 = { ...st.look };
  showLook(look0);
}
for (const [name, hue] of COLORS) {
  const b = document.createElement("button");
  b.type = "button"; b.title = name; b.dataset.hue = hue;
  b.setAttribute("aria-label", name);
  b.style.setProperty("--h", hue);
  b.addEventListener("click", () => setLook({ hue }));
  $("swatches").append(b);
}
$("look-hue").addEventListener("input", (e) => setLook({ hue: Number(e.target.value) }, false));
$("look-hue").addEventListener("change", (e) => setLook({ hue: Number(e.target.value) }));
$("look-back").addEventListener("change", (e) => setLook({ back: e.target.value }));
$("look-size").addEventListener("change", (e) => setLook({ size: e.target.value }));

// The first steps: what you have, what to print, and a live check that it works.
const TRACKERS = [["ultimate", "VIVE Ultimate Tracker", "On your hands, or anywhere on your body"], ["slimevr", "SlimeVR", "On your thighs, chest and hip"]];
const HEADSETS = [["pimax", "Pimax", "With cameras for tracking"], ["steamvr", "Index, Vive or Vive Pro", "Should work, not tested yet"], ["other", "Quest, Pico or another one", "Can't share its cameras with the PC"]];
const kit = { trackers: [], headset: "" };
let step = 0, guideOpen = false, guideDrawn = "";
const has = (t) => kit.trackers.includes(t);
const codes = () => kit.headset !== "other";

function guideSteps(st) {
  const s = [["You", drawKit]];
  if (codes()) s.push(["Print", drawPrint], ["Put on", drawStick]);
  s.push(["Connect", drawConnect]);
  if (has("ultimate")) s.push(["Body", drawBody]);
  s.push(["Check", codes() ? drawLook : drawByHand]);
  return s;
}
function el(name, cls, text) { const e = document.createElement(name); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function choices(title, list, on, pick, many) {
  const box = el("fieldset", "choices"); box.append(el("legend", "", title));
  for (const [id, name, note] of list) {
    const l = el("label"), i = el("input"); i.type = many ? "checkbox" : "radio"; i.name = many ? "kit-t" : "kit-h"; i.checked = on(id);
    i.addEventListener("change", () => { pick(id, i.checked); act({ action: "kit", ...kit }); guideDrawn = ""; renderGuide(last); });
    const s = el("span"); s.append(el("b", "", name), el("small", "", note)); l.append(i, s); box.append(l);
  }
  return box;
}
function drawKit() {
  const c = [choices("Which trackers do you use? Pick all that you have.", TRACKERS, has, (id, on) => { kit.trackers = on ? [...kit.trackers, id] : kit.trackers.filter((t) => t !== id); }, true),
    choices("Which headset do you use?", HEADSETS, (id) => kit.headset === id, (id) => { kit.headset = id; }, false)];
  if (kit.headset === "other" && has("slimevr")) c.push(el("p", "guide-note", has("ultimate") ? "The SlimeVR plates need headset cameras, so with this headset the app can only help your VIVE trackers." : "The SlimeVR plates need headset cameras, so with this headset the app can't help your trackers yet."));
  return ["Welcome to Pixel Tracking", "Two questions, then you know exactly what to print and what to do.", c];
}
function printCard(img, alt, name, text) {
  const d = el("div", "print"), i = el("img"), t = el("div"); i.src = img; i.alt = alt;
  t.append(el("b", "", name), el("p", "", text)); d.append(i, t); return d;
}
function drawPrint(st) {
  const c = [];
  if (has("ultimate")) c.push(printCard("covers.png", "Two white covers with a black pattern", "All_Around_Left and All_Around_Right", "Print them with support. The headset can read these from any side. Easier to print, but only read from above and the sides: Cover_Left and Cover_Right, standing up with an 8 mm brim."));
  if (has("slimevr")) c.push(printCard("plates.png", "Two flat white plates with a black pattern", "Plate_0_left_thigh, Plate_1_right_thigh, Plate_2_chest and Plate_3_hip", "Print them lying flat. You only need the ones for the trackers you wear."));
  if (st.covers) { const b = el("button", "small", "Open the print files"); b.type = "button"; b.addEventListener("click", () => act({ action: "open_covers" })); c.push(b); }
  else c.push(el("p", "guide-note", "You find the print files in the covers folder of your download."));
  c.push(el("p", "guide-note", has("ultimate") ? "No 3D printer? You can go on without covers. Then you line your VIVE trackers up by hand, and nothing corrects them while you play." : "Use white filament. The patterns on the real files look different from these pictures."));
  return ["Print these", "In white. The headset's cameras read the black and white pattern to see where your trackers really are.", c];
}
function drawStick() {
  const ul = el("ul", "tips");
  for (const t of ["Paint only the raised parts black. Matte paint works best, because shine hides the pattern.",
    ...(has("ultimate") ? ["Stick each cover on its VIVE tracker with double-sided tape. Keep the tracker's cameras, buttons and USB port free."] : []),
    ...(has("slimevr") ? ["Stick each plate flat on its tracker, pattern facing out."] : [])]) ul.append(el("li", "", t));
  return ["Paint them and put them on", "Let the paint dry first.", [ul]];
}
function drawConnect(st) {
  const ul = el("ul", "checks");
  const on = st.trackers.filter((t) => t.on).length;
  const row = (ok, name, todo) => { const li = el("li", ok ? "ok" : ""), s = el("div"); s.append(el("b", "", name), el("p", "", ok ? "Ready" : todo)); li.append(el("i"), s); ul.append(li); };
  if (has("ultimate")) row(st.dongle === "connected" || st.dongle === "SIMULATED", "Wireless dongle", "Plug it in, and close VIVE Hub if it is open.");
  if (has("ultimate") && !st.vmt) {
    const li = el("li"), s = el("div"), b = el("button", "small", "Open its download page");
    b.type = "button"; b.addEventListener("click", () => act({ action: "open_vmt" }));
    s.append(el("b", "", "Virtual Motion Tracker"), el("p", "", "This free driver shows your trackers in SteamVR. Download it, start vmt_manager, click Install, restart SteamVR, then click Set Room Matrix on its Room Setup page."), b);
    li.append(el("i"), s); ul.append(li);
  } else if (has("ultimate")) row(true, "Virtual Motion Tracker", "");
  row(!!st.steamvr, "SteamVR", "Start SteamVR with your headset connected.");
  if (has("ultimate")) row(on > 0, on === 1 ? "1 VIVE tracker" : on ? `${on} VIVE trackers` : "VIVE trackers", "Turn them on. New ones have to be paired once in VIVE Hub.");
  if (has("slimevr")) row(st.slimevr_up, "SlimeVR", "Start the SlimeVR app on this PC.");
  return ["Connect everything", "Each line turns green by itself.", [ul]];
}
function drawBody(st) {
  const ul = el("ul", "worn");
  for (const t of st.trackers) { const li = el("li"); li.append(el("b", "", t.name), el("span", "", t.role ? part(roleName(st, t.role)) : "Not chosen yet")); ul.append(li); }
  const b = el("button", "", st.trackers.some((t) => t.role) ? "Change it on the body" : "Choose on the body");
  b.type = "button"; b.disabled = !st.trackers.length; b.addEventListener("click", openWear);
  return ["Where do you wear them?", st.trackers.length ? "Tell the app which tracker goes where." : "Turn your trackers on and they appear here.", [ul, b]];
}
function drawLook(st) {
  const seen = (st.qr && st.qr.codes) || [], ul = el("ul", "checks");
  for (const q of seen) { const li = el("li", "ok"), s = el("div"); s.append(el("b", "", q.name.charAt(0).toUpperCase() + q.name.slice(1)), el("p", "", q.seen ? "Your headset sees it now" : "Read")); li.append(el("i"), s); ul.append(li); }
  if (!seen.length) { const li = el("li"), s = el("div"); s.append(el("b", "", "Waiting for a pattern"), el("p", "", st.steamvr ? "Hold it about 40 cm away, in good light." : "Start SteamVR first.")); li.append(el("i"), s); ul.append(li); }
  const c = [ul];
  if (has("ultimate")) c.push(el("p", "guide-note", "Look at a cover and turn your hand slowly for a few seconds. After that, run Fine tuning once on the Calibration page."));
  if (has("slimevr")) c.push(el("p", "guide-note", "For SlimeVR: do a full reset, then look at your thighs while you slowly lift each knee."));
  return ["Put on your headset and look at them", "What your headset reads shows up here.", c];
}
function drawByHand() {
  if (!has("ultimate")) return ["That's it for now", "With this headset the app can't correct SlimeVR trackers. If you get a headset with cameras the PC can use, open these steps again in Settings.", []];
  const ul = el("ul", "tips");
  for (const t of ["Open the Calibration page.", "Hold a tracker firmly against one of your controllers.", "Press the button for that controller and move both together for 25 seconds."]) ul.append(el("li", "", t));
  return ["Line your trackers up by hand", "Your headset can't read covers, so you show the app where each tracker is.", [ul]];
}

function renderGuide(st) {
  const d = $("guide");
  if (st.guide && !guideOpen && Date.now() > guideHeld) {
    guideOpen = true; step = 0; guideDrawn = "";
    kit.trackers = [...((st.kit && st.kit.trackers) || [])]; kit.headset = (st.kit && st.kit.headset) || "";
    d.showModal();
  } else if (!st.guide && guideOpen && Date.now() > guideHeld) { guideOpen = false; d.close(); }
  if (!d.open) return;
  const steps = guideSteps(st); step = Math.min(step, steps.length - 1);
  const [title, lead, content] = steps[step][1](st);
  const now = JSON.stringify([step, title, lead, steps.length, kit, content.map((c) => c.outerHTML)]);
  if (now === guideDrawn) return; // a click never lands on something that was just redrawn
  const focus = document.activeElement && $("guide-content").contains(document.activeElement) ? [...$("guide-content").querySelectorAll("input,button")].indexOf(document.activeElement) : -1;
  guideDrawn = now;
  $("guide-title").textContent = title; $("guide-lead").textContent = lead;
  $("guide-content").replaceChildren(...content);
  if (focus >= 0) { const f = $("guide-content").querySelectorAll("input,button")[focus]; if (f) f.focus(); }
  const known = kit.trackers.length && kit.headset;
  $("guide-steps").replaceChildren(...(known ? steps : steps.slice(0, 1)).map(([name], i) => { const li = el("li", i < step ? "past" : "", name); if (i === step) li.setAttribute("aria-current", "step"); return li; }));
  $("guide-back").hidden = step === 0;
  $("guide-next").disabled = !known;
  $("guide-next").textContent = step === steps.length - 1 ? "Done" : "Next";
}
let guideHeld = 0;
function closeGuide() { guideOpen = false; guideHeld = Date.now() + 2000; $("guide").close(); if (last) last.guide = false; act({ action: "guide", show: false }); }
$("guide").addEventListener("cancel", (e) => { e.preventDefault(); closeGuide(); });
$("guide-skip").addEventListener("click", closeGuide);
$("guide-back").addEventListener("click", () => { step -= 1; renderGuide(last); $("guide-title").focus(); });
$("guide-next").addEventListener("click", () => {
  const steps = guideSteps(last);
  if (step < steps.length - 1) { step += 1; renderGuide(last); $("guide-title").focus(); return; }
  closeGuide();
  if (!codes() && has("ultimate")) openPage("calibration");
});
$("guide-again").addEventListener("click", () => { guideHeld = 0; act({ action: "guide", show: true }); last.guide = true; renderGuide(last); guideHeld = Date.now() + 2000; });

const GROUPS = [
  ["Tracking", ["hand_markers", "room_camera", "slimevr", "continuous_calibration", "room_memory", "auto_calibration", "motion_filter"]],
  ["Trackers", ["save_maps", "auto_rebuild_map", "restart_silent_trackers", "power_off_after_steamvr", "vive_look"]],
  ["App", ["voice", "start_with_steamvr", "test_recording"]],
];

function renderSettings(st) {
  const ul = $("settings");
  if (!ul.children.length) {
    const left = new Set(Object.keys(st.setting_labels));
    const add = (title, names) => {
      if (!names.length) return;
      const h = document.createElement("h3");
      h.textContent = title;
      const list = document.createElement("ul");
      list.className = "settings";
      for (const name of names) {
        left.delete(name);
        const li = document.createElement("li");
        li.innerHTML = `<label><span></span><span class="switch"><input type="checkbox" role="switch"><span></span></span></label>`;
        li.querySelector("label > span").textContent = st.setting_labels[name];
        const box = li.querySelector("input");
        box.dataset.name = name;
        box.addEventListener("change", () => {
          pendingSettings.set(name, [box.checked, Date.now() + 2000]);
          act({ action: "setting", name, value: box.checked });
        });
        list.appendChild(li);
      }
      ul.append(h, list);
    };
    for (const [title, names] of GROUPS) add(title, names.filter((n) => left.has(n)));
    add("More", [...left]);
    ul.querySelector('[data-name="room_camera"]').closest("ul").after($("room-cam"));
  }
  ul.querySelectorAll("input").forEach((box) => {
    const p = pendingSettings.get(box.dataset.name);
    if (p && p[1] > Date.now()) { box.checked = p[0]; return; }
    pendingSettings.delete(box.dataset.name);
    box.checked = !!st.settings[box.dataset.name];
    box.disabled = st.mode !== "run" && box.dataset.name !== "voice";
  });
}

function renderRoomCam(st) {
  const box = $("room-cam"), c = st.room_camera || {}, pick = $("room-cam-pick");
  box.hidden = !st.settings.room_camera;
  if (box.hidden) return;
  const now = c.source || "0", web = /^(https?|rtsp):/i.test(now), plain = (n) => n.split("[")[0].trim().toLowerCase();
  const named = (c.names || []).map((n) => [`name:${n}`, n]);
  const list = named.length ? named : [["0", "First camera"], ["1", "Second camera"], ["2", "Third camera"]];
  let mine = web ? "web" : now;
  if (now.startsWith("name:")) {
    const same = named.find(([id]) => plain(id) === plain(now));
    if (same) mine = same[0]; else list.push([now, `${now.slice(5)} (not plugged in)`]);
  } else if (!web && named.length) {
    if (named[+now]) mine = named[+now][0]; else list.push([now, `Camera ${+now + 1}`]);
  }
  list.push(["web", "A phone (web address)"]);
  const key = JSON.stringify(list);
  if (pick.dataset.list !== key && document.activeElement !== pick) {
    pick.dataset.list = key;
    pick.replaceChildren(...list.map(([id, label]) => new Option(label, id)));
  }
  if (!box.dataset.touched && document.activeElement !== pick) {
    pick.value = mine;
    $("room-cam-web").hidden = !web;
    if (web && document.activeElement !== $("room-cam-url")) $("room-cam-url").value = now;
  }
  $("room-cam-state").textContent = {
    on: c.recent && c.recent.length ? "It knows where it stands, and sees a cover right now." : "It knows where it stands. No cover in sight.",
    learning: `It is finding out where it stands: ${c.learned}%. Hold a tracker where the headset and the camera both see its cover. Move it to another place, hold it still for a second, and again.`,
    starting: "Starting the camera...",
    off: "The camera can't be opened. Is another program using it?",
  }[c.state] || "It starts together with VR.";
}
$("room-cam-pick").addEventListener("change", (e) => {
  const web = e.target.value === "web";
  $("room-cam").dataset.touched = web ? "1" : "";
  $("room-cam-web").hidden = !web;
  if (web) $("room-cam-url").focus(); else act({ action: "room_camera_source", value: e.target.value });
});
$("room-cam-url").addEventListener("change", (e) => {
  $("room-cam").dataset.touched = "";
  if (e.target.value.trim()) act({ action: "room_camera_source", value: e.target.value.trim() });
});
$("room-cam-again").addEventListener("click", () => act({ action: "room_camera_again" }));

function renderSmoothing(st) {
  const sel = $("smoothing");
  if (!sel.options.length) {
    for (const [id, label] of st.smoothing_levels) {
      const o = document.createElement("option");
      o.value = id; o.textContent = label;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => act({ action: "smoothing", value: sel.value }));
  }
  if (document.activeElement !== sel) sel.value = st.smoothing;
  sel.disabled = !st.settings.motion_filter;
}

function renderLog(st) {
  const ol = $("log");
  const html = st.log.map((line) => {
    const t = line.slice(0, 8), rest = line.slice(10);
    return `<li><time>${esc(t)}</time>${esc(rest)}</li>`;
  }).join("");
  if (ol.dataset.html !== html) { ol.innerHTML = html; ol.dataset.html = html; }
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// buttons that don't belong to a tracker
document.querySelectorAll("[data-cal]").forEach((b) =>
  b.addEventListener("click", () => act({ action: "calibrate", hand: b.dataset.cal })));
$("sweep-save").addEventListener("click", () => act({ action: "sweep_save" }));
$("copy-room").addEventListener("click", () => act({ action: "copy_room" }));
$("sweep").addEventListener("click", (e) => act({ action: e.currentTarget.dataset.action || "sweep" }));
$("fine-tune").addEventListener("click", () => act({ action: "fine_tune" }));
$("hand-setup").addEventListener("click", () => act({ action: "hand_setup" }));
$("wizard-cancel").addEventListener("click", () => act({ action: "cancel_hand_setup" }));
$("calib-cancel").addEventListener("click", (e) =>
  act({ action: e.currentTarget.dataset.action || "cancel_calibration" }));
$("quit").addEventListener("click", (e) => {
  const b = e.currentTarget;
  if (b.dataset.armed === "1") { act({ action: "quit" }); b.textContent = "Quitting..."; return; }
  b.dataset.armed = "1"; b.textContent = "Click again to quit";
  setTimeout(() => { b.dataset.armed = ""; b.textContent = "Quit"; }, 3000);
});

// pages
function openPage(name) {
  document.body.dataset.page = name;
  document.querySelectorAll("nav [data-page]").forEach((b) => {
    if (b.dataset.page === name) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  document.querySelectorAll(".page").forEach((p) => { p.hidden = p.dataset.page !== name; });
  document.querySelector("main").scrollTop = 0;
  if (last) renderCalibration(last);
}
document.querySelectorAll("nav [data-page]").forEach((b) => b.addEventListener("click", () => openPage(b.dataset.page)));
openPage("trackers");

// A new look on disk shows up by itself, without restarting the tracking.
let look = null;
async function checkLook() {
  try {
    const files = await Promise.all(["index.html", "app.css", "app.js"].map(async (f) => {
      const r = await fetch(`/${f}`, { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      return r.text();
    }));
    const now = files.join("\n");
    if (look !== null && look !== now) location.reload();
    look = now;
  } catch (e) { /* not running: try again later */ }
}
checkLook();
setInterval(checkLook, 15000);

poll();
setInterval(poll, 500);
