/* OpenDive Settings: the page. It draws the state the host sends (window.opendive.update(state)) and sends one
   small command per change (send({cmd: ...})); the host (fastcu/ui/prefs.py, through the Mac shell) applies it at
   once and sends the new state back. Nothing is decided here; nothing secret is ever in the state.
   In a browser (preview.html) a mock host (preview.js) stands in. */
(function () {
  "use strict";

  var S = null;                 // the last state
  var drafts = {};              // what is typed into fields, kept across redraws
  var recording = null;         // the shortcut being recorded: "ui.shortcut" | "ui.type_shortcut" | null
  var toastTimer = null;
  var app = document.getElementById("app");

  // ------------------------------------------------------------------ the host
  function send(c) {
    var h = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.opendive;
    if (h) h.postMessage(c);
    else if (window.__mockHost) window.__mockHost(c);
  }
  window.opendive = {
    update: function (state) {
      if (editing && state.flash && state.flash.kind === "info" && /^Saved /.test(state.flash.text || "")) { editing = null; drafts["p-for"] = null; }
      if (!state.contacts) picked = {};
      S = state; render();
    },
    pane: function (p) { if (S) { S.pane = p; render(); } send({ cmd: "pane", pane: p }); }
  };

  // ------------------------------------------------------------------ small helpers
  // The app icon (the final A3 bird), served next to this page; the browser preview inlines it.
  function appIcon(px) {
    var src = (window.__icons && window.__icons[px]) || ('icon-' + px + '.png');
    return '<img class="app-icon" alt="" draggable="false" src="' + src + '">';
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function attr(o) {
    var out = "";
    for (var k in o) if (o[k] !== undefined && o[k] !== null && o[k] !== false) out += " " + k + '="' + esc(o[k] === true ? "" : o[k]) + '"';
    return out;
  }
  var SYM = { ctrl: "⌃", control: "⌃", opt: "⌥", option: "⌥", alt: "⌥", cmd: "⌘", command: "⌘", shift: "⇧" };
  var KEYNAME = { space: "Space", "return": "↩", tab: "⇥", esc: "Esc", "delete": "⌫", comma: ",", period: ".",
    slash: "/", semicolon: ";", quote: "'", minus: "-", equal: "=", left_bracket: "[", right_bracket: "]",
    backslash: "\\", grave: "`", left: "←", right: "→", up: "↑", down: "↓" };
  function keycaps(s) {
    if (!s || s === "none") return '<span class="off">Off</span>';
    if (s === "esc-esc") return "<kbd>Esc</kbd><kbd>Esc</kbd>";
    var parts = s.toLowerCase().replace(/\+/g, "-").split("-");
    var html = "";
    parts.forEach(function (p, i) {
      var isMod = SYM[p] && (i < parts.length - 1 || recordingHold(s));
      html += "<kbd>" + esc(isMod ? SYM[p] : (KEYNAME[p] || p.toUpperCase())) + "</kbd>";
    });
    return html;
  }
  function recordingHold(s) { return s.split("-").every(function (p) { return SYM[p]; }); }
  function label(s) {
    if (!s || s === "none") return "Off";
    var parts = s.toLowerCase().split("-");
    return parts.map(function (p, i) { return SYM[p] && (i < parts.length - 1 || recordingHold(s)) ? SYM[p] : (KEYNAME[p] || p.toUpperCase()); }).join("");
  }

  // ------------------------------------------------------------------ icons (strokes, currentColor)
  var I = {
    general: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"><path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="6" cy="4.5" r="1.7" fill="var(--knob)"/><circle cx="10.5" cy="8" r="1.7" fill="var(--knob)"/><circle cx="5" cy="11.5" r="1.7" fill="var(--knob)"/></svg>',
    // brain (after Lucide's "brain", ISC licence)
    models: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/><path d="M17.599 6.5a3 3 0 0 0 .399-1.375M6.003 5.125A3 3 0 0 0 6.401 6.5M3.477 10.896a4 4 0 0 1 .585-.396M19.938 10.5a4 4 0 0 1 .585.396M6 18a4 4 0 0 1-1.967-.516M19.967 17.484A4 4 0 0 1 18 18"/></svg>',
    shortcuts: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"><rect x="1.8" y="4" width="12.4" height="8" rx="1.8"/><path d="M4.5 6.6h.01M7 6.6h.01M9.5 6.6h.01M12 6.6h.01M5.5 9.4h5" stroke-width="1.6"/></svg>',
    privacy: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M8 1.8 13 3.6v4c0 3.1-2.1 5.3-5 6.6-2.9-1.3-5-3.5-5-6.6v-4z"/><path d="m5.8 8 1.5 1.5 2.9-3" stroke-linecap="round"/></svg>',
    accounts: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="5.5" cy="10.5" r="3"/><path d="m7.6 8.4 5.4-5.4M11 5l1.6 1.6M9.6 6.4l1.4 1.4"/></svg>',
    people: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="5.4" r="2.4"/><path d="M1.9 13.4c.5-2.3 2.1-3.6 4.1-3.6s3.6 1.3 4.1 3.6"/><path d="M10.6 3.3a2.3 2.3 0 0 1 0 4.4M12.3 9.9c1 .6 1.6 1.8 1.8 3.5"/></svg>',
    search: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="7" cy="7" r="4.3"/><path d="m10.3 10.3 3.2 3.2"/></svg>',
    pointer: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M3.5 2.5 12.5 7l-4 1.2-1.6 4.3z"/></svg>',
    about: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="8" r="6"/><path d="M8 7.2v4"/><path d="M8 4.8h.01" stroke-width="2"/></svg>',
    mac: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.2"><rect x="1.5" y="2" width="9" height="6" rx="1"/><path d="M.5 10h11" stroke-linecap="round"/></svg>',
    cloud: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"><path d="M3.4 9.5h5.4a2.1 2.1 0 0 0 .2-4.2 3 3 0 0 0-5.8.6 1.8 1.8 0 0 0 .2 3.6z"/></svg>',
    info: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="8" cy="8" r="6.2"/><path d="M8 7.3v3.9M8 4.9h.01" /></svg>',
    warn: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"><path d="M8 2.2 14.3 13H1.7z"/><path d="M8 6.5v3M8 11.3h.01"/></svg>',
    mic: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><rect x="5.8" y="2" width="4.4" height="7.5" rx="2.2"/><path d="M3.6 7.8a4.4 4.4 0 0 0 8.8 0M8 12.3V14"/></svg>',
    hand: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="3.4" r="1.6"/><path d="M3 6.2h10M8 6.2v8M5.4 14l2.6-4 2.6 4"/></svg>',
    screen: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><rect x="1.8" y="2.8" width="12.4" height="8.4" rx="1.5"/><path d="M5.5 13.6h5" stroke-linecap="round"/></svg>',
    // a sticky note ("Maybe a sticky note for icon?")
    memory: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M2.6 2.6h10.8v6.9l-3.9 3.9H2.6z"/><path d="M13.4 9.5H9.5v3.9"/><path d="M5 5.6h6M5 8h3.4" stroke-linecap="round"/></svg>',
    wave: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 7v2M5.5 5v6M8 3v10M10.5 5.5v5M13 7v2"/></svg>',
    // the providers' own marks (Anthropic, OpenAI), one colour so they sit with the line icons
    claude: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M17.3041 3.541h-3.6718l6.696 16.918H24Zm-10.6082 0L0 20.459h3.7442l1.3693-3.5527h7.0052l1.3693 3.5528h3.7442L10.5363 3.5409Zm-.3712 10.2232 2.2914-5.9456 2.2914 5.9456Z"/></svg>',
    openai: '<svg viewBox="0 0 320 320" fill="currentColor"><path d="m297.06 130.97c7.26-21.79 4.76-45.66-6.85-65.48-17.46-30.4-52.56-46.04-86.84-38.68-15.25-17.18-37.16-26.95-60.13-26.81-35.04-.08-66.13 22.48-76.91 55.82-22.51 4.61-41.94 18.7-53.31 38.67-17.59 30.32-13.58 68.54 9.92 94.54-7.26 21.79-4.76 45.66 6.85 65.48 17.46 30.4 52.56 46.04 86.84 38.68 15.24 17.18 37.16 26.95 60.13 26.8 35.06.09 66.16-22.49 76.94-55.86 22.51-4.61 41.94-18.7 53.31-38.67 17.57-30.32 13.55-68.51-9.94-94.51zm-120.28 168.11c-14.03.02-27.62-4.89-38.39-13.88.49-.26 1.34-.73 1.89-1.07l63.72-36.8c3.26-1.85 5.26-5.32 5.24-9.07v-89.83l26.93 15.55c.29.14.48.42.52.74v74.39c-.04 33.08-26.83 59.9-59.91 59.97zm-128.84-55.03c-7.03-12.14-9.56-26.37-7.15-40.18.47.28 1.3.79 1.89 1.13l63.72 36.8c3.23 1.89 7.23 1.89 10.47 0l77.79-44.92v31.1c.02.32-.13.63-.38.83l-64.41 37.19c-28.69 16.52-65.33 6.7-81.92-21.95zm-16.77-139.09c7-12.16 18.05-21.46 31.21-26.29 0 .55-.03 1.52-.03 2.2v73.61c-.02 3.74 1.98 7.21 5.23 9.06l77.79 44.91-26.93 15.55c-.27.18-.61.21-.91.08l-64.42-37.22c-28.63-16.58-38.45-53.21-21.95-81.89zm221.26 51.49-77.79-44.92 26.93-15.54c.27-.18.61-.21.91-.08l64.42 37.19c28.68 16.57 38.51 53.26 21.94 81.94-7.01 12.14-18.05 21.44-31.2 26.28v-75.81c.03-3.74-1.96-7.2-5.2-9.06zm26.8-40.34c-.47-.29-1.3-.79-1.89-1.13l-63.72-36.8c-3.23-1.89-7.23-1.89-10.47 0l-77.79 44.92v-31.1c-.02-.32.13-.63.38-.83l64.41-37.16c28.69-16.55 65.37-6.7 81.91 22 6.99 12.12 9.52 26.31 7.15 40.1zm-168.51 55.43-26.94-15.55c-.29-.14-.48-.42-.52-.74v-74.39c.02-33.12 26.89-59.96 60.01-59.94 14.01 0 27.57 4.92 38.34 13.88-.49.26-1.33.73-1.89 1.07l-63.72 36.8c-3.26 1.85-5.26 5.31-5.24 9.06l-.04 89.79zm14.63-31.54 34.65-20.01 34.65 20v40.01l-34.65 20-34.65-20z"/></svg>',
  };

  // ------------------------------------------------------------------ the frame
  var PANES = [
    ["general", "General", "gray"], ["models", "Models", "blue"], ["memory", "Memory", "gray"], ["accounts", "Accounts", "gray"], ["shortcuts", "Shortcuts", "slate"],
    ["privacy", "Privacy", "indigo"], ["about", "About", "gray"]
  ];

  function sidebar() {
    var h = S.handoff, online = S.settings["handoff.mode"] === "online";
    var cloud = [];
    if (S.actions && S.actions.current === "jev") cloud.push("Jev");
    if (h.ready && online) cloud.push(providerName(h.provider));
    var foot = online && !h.ready ? '<span class="dot orange"></span>Hand-off needs setup'
      : cloud.length ? '<span class="dot cloud"></span>Online: ' + esc(cloud.join(", "))
      : '<span class="dot green"></span>Everything on this Mac';
    return '<nav class="sidebar"><div class="drag" data-drag></div>' +
      '<div class="brand" data-drag><div class="brand-mark">' + appIcon(64) + '</div><div><div class="brand-name">OpenDive</div>' +
      '<div class="brand-sub">Settings</div></div></div>' +
      '<div class="nav" role="tablist" aria-orientation="vertical">' + PANES.map(function (p) {
        return '<button' + attr({ role: "tab", "data-pane": p[0], "aria-current": S.pane === p[0] ? "page" : null,
          "aria-selected": S.pane === p[0] ? "true" : "false" }) + '><span class="ico ' + p[2] + '">' + I[p[0]] + '</span>' + p[1] + '</button>';
      }).join("") + '</div><div class="sidebar-foot">' + foot + '</div></nav>';
  }

  function section(title, body, opts) {
    opts = opts || {};
    return '<section class="section"' + (opts.id ? ' id="' + opts.id + '"' : "") + '>' +
      (title ? '<div class="section-head"><div class="section-title">' + title + '</div>' +
        (opts.side ? '<div class="section-side">' + opts.side + '</div>' : "") + '</div>' : "") +
      body + (opts.note ? '<p class="section-note">' + opts.note + '</p>' : "") + '</section>';
  }
  function row(title, desc, end, cls) {
    return '<div class="row' + (cls ? " " + cls : "") + '"><div class="row-main"><div class="row-title">' + title + '</div>' +
      (desc ? '<div class="row-desc">' + desc + '</div>' : "") + '</div>' + (end ? '<div class="row-end">' + end + '</div>' : "") + '</div>';
  }
  function sw(key, on, labelText) {
    return '<button class="switch" role="switch"' + attr({ "aria-checked": on ? "true" : "false", "data-switch": key, "aria-label": labelText }) + '></button>';
  }
  function seg(name, options, value, wide) {
    return '<div class="seg' + (wide ? " wide" : "") + '" role="radiogroup">' + options.map(function (o) {
      return '<button role="radio"' + attr({ "aria-checked": o[0] === value ? "true" : "false", "data-seg": name, "data-value": o[0] }) + '>' + esc(o[1]) + '</button>';
    }).join("") + '</div>';
  }
  function where(local) {
    return '<span class="where' + (local ? "" : " cloud") + '">' + (local ? I.mac + "On this Mac" : I.cloud + "In the cloud") + '</span>';
  }
  function statusLine(kind, text) {
    var dot = { ok: "green", warn: "orange", err: "red", busy: "busy" }[kind] || "";
    return '<span class="status ' + kind + '"><span class="dot ' + dot + '"></span>' + esc(text) + '</span>';
  }
  function providerName(id) {
    var p = (S.handoff.providers || []).filter(function (x) { return x.id === id; })[0];
    return p ? p.name : id;
  }
  function modelName(provider, id) {
    var m = (S.handoff.models[provider] || []).filter(function (x) { return x.id === id; })[0];
    return m ? m.name : id;
  }

  // ------------------------------------------------------------------ General
  function general() {
    var v = S.settings, hold = v["ui.hold"] !== "none";
    return '<h1 class="pane-title">General</h1><p class="pane-lede">How you talk to OpenDive. It acts on your screen as you speak, and asks first before sending, deleting or buying anything.</p>' +
      section("Talking",
        '<div class="group">' +
        row("Hold to talk", "Hold " + esc(label(v["ui.hold"] === "none" ? "ctrl-opt" : v["ui.hold"])) + ", speak, and let go. OpenDive acts as you speak.", sw("hold", hold, "Hold to talk")) +
        row("Listen on and off", "Press once to start listening, again to stop.", '<span class="keys">' + keycaps(v["ui.shortcut"]) + '</span>') +
        row("Type instead", "Opens a text field for a command.", '<span class="keys">' + keycaps(v["ui.type_shortcut"]) + '</span>') +
        '</div>', { note: 'Change these in <a data-goto="shortcuts">Shortcuts</a>.' });
  }

  // ------------------------------------------------------------------ Models: what is in use, changed in a sheet
  // (option D, a summary with a Change sheet per job, plus option A's Accounts pane for keys/sign-ins.)
  var sheet = null;            // "speech" | "actions" | "reasoning" | null
  var adding = null;           // the Accounts row whose key field is open

  function pick(name, options, value, labelText) {          // a compact menu: [[value, label], ...]
    return '<span class="select"><select' + attr({ "data-pick": name, "aria-label": labelText }) + '>' + options.map(function (o) {
      return '<option' + attr({ value: o[0], selected: o[0] === value }) + '>' + esc(o[1]) + '</option>';
    }).join("") + '</select></span>';
  }
  function status(kind, text) { return '<div class="row-status">' + statusLine(kind, text) + '</div>'; }
  function byId(list, id) { return (list || []).filter(function (m) { return m.id === id; })[0]; }
  function radio(on) { return '<span class="radio' + (on ? " on" : "") + '" aria-hidden="true"></span>'; }

  // the derived facts every part of the pane reads
  function facts() {
    var v = S.settings, h = S.handoff, ac = S.actions, k = ac.key || {};
    var goalOn = !!v["goal.on"];
    var gp = v["goal.picker"] === "auto" ? (ac.chosen === "jev" ? "jev" : "kinglet") : v["goal.picker"];
    var online = v["handoff.mode"] === "online";
    return { v: v, h: h, ac: ac, jevKey: !!k.saved, goalOn: goalOn, gp: gp, online: online,
      goalUses: goalOn && gp === "handoff", prov: byId(h.providers, h.provider) || h.providers[0] };
  }
  function reasoningName(f) { return modelName(f.h.provider, f.v["handoff.model"]); }

  function job(icon, label, value, side, under, btn, name) {
    return '<div class="job"><span class="job-ico" aria-hidden="true">' + icon + '</span><div class="job-main">' +
      '<div class="job-label">' + label + '</div><div class="job-value">' + value + '</div>' + (under || "") + '</div>' +
      '<div class="job-end">' + (side || "") + '<button class="btn"' + attr({ "data-sheet": name, "aria-haspopup": "dialog" }) + '>' + btn + '</button></div></div>';
  }

  function models() {
    var f = facts(), sp = S.speech, ac = f.ac, h = f.h;

    var chosen = sp.loading || f.v["speech.model"], sm = byId(sp.models, chosen) || sp.models[0];
    var dl = sp.loading && sp.download;
    var sunder = dl ? '<div class="row-status dl"><div class="dl-line">' + statusLine("busy", "Downloading " + sm.name + "…") +
        '<span class="dl-amount">' + esc(dl.text) + '</span></div><div class="dl-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' +
        Math.round(dl.fraction * 100) + '"><span style="width:' + (dl.fraction * 100).toFixed(1) + '%"></span></div></div>'
      : sp.loading ? status("busy", "Loading " + sm.name + "…") : sp.error ? status("err", sp.error)
      : !sp.voice ? '<div class="row-status muted">Voice is off in this run.</div>' : "";

    var am = byId(ac.models, ac.chosen) || ac.models[0], r = ac.running;
    var aunder = ac.chosen !== "jev" ? ""
      : !f.jevKey ? status("warn", "Needs a TypeSafe key. Kinglet picks until then.")
      : r && r.error ? status("warn", "Jev isn't answering. Kinglet picks meanwhile.") : "";
    var jevLive = ac.chosen === "jev" && f.jevKey;

    var rValue, rSide, rUnder = "", rBtn = "Change";
    if (f.online) {
      rValue = esc(reasoningName(f)) + ' <span class="job-sub">' + esc(f.prov.name) + '</span>';
      rSide = where(false);
      if (!h.ready) rUnder = status("warn", "Connect " + f.prov.name + " in Accounts to use it.");
      // on the row itself, not in the sheet (owner, 12-18)
      rUnder += '<div class="row-status row-check">' + check("ask_first", !!f.v["handoff.ask_first"], "Ask before each hand-off") + '</div>';
    } else {
      rValue = '<span class="muted">Off</span>'; rSide = '<span class="where">Optional</span>'; rBtn = "Set Up";
    }

    return '<h1 class="pane-title">Models</h1><p class="pane-lede">The models OpenDive uses for each job.</p>' +
      '<div class="jobs">' +
      job(I.mic, "Speech to text", esc(sm.name), where(true), sunder, "Change", "speech") +
      job(I.pointer, "Computer use", esc(am.name), where(!jevLive), aunder, "Change", "actions") +
      job(I.models, "Reasoning, for hard requests", rValue, rSide, rUnder, rBtn, "reasoning") +
      '</div>';
  }

  // one choice in a sheet: a radio row; `data` is the attribute that makes the click do it
  function choice(on, data, title, desc, side, extra, disabled, compact) {
    var sideHtml = side ? '<span class="opt-side">' + side + '</span>' : "", inner = side && side.indexOf("<button") < 0;
    return '<div class="opt' + (on ? " on" : "") + (compact ? " compact" : "") + '"><div class="opt-top">' +
      '<button class="opt-hit"' + attr(Object.assign({ role: "radio", "aria-checked": on ? "true" : "false", "aria-disabled": disabled ? "true" : null }, data)) + '>' +
      radio(on) + '<span class="opt-main"><span class="opt-title">' + title + '</span>' + (desc ? '<span class="opt-desc">' + desc + '</span>' : "") + '</span>' +
      (inner ? sideHtml : "") + '</button>' + (inner ? "" : sideHtml) + '</div>' + (extra ? '<div class="opt-extra">' + extra + '</div>' : "") + '</div>';
  }
  function connectBtn(id, text) { return '<button class="btn" data-connect="' + id + '">' + (text || "Connect in Accounts") + '</button>'; }

  function sheetBody(name) {
    var f = facts(), sp = S.speech, ac = f.ac, h = f.h;
    if (name === "speech") {
      var cur = sp.loading || f.v["speech.model"];
      return ['Speech to text', 'Turns your voice into words, on this Mac.', '<div role="radiogroup">' + sp.models.map(function (m) {
        var need = m.id === "parakeet" && !sp.parakeet_ready;
        return choice(m.id === cur, { "data-speech": m.id }, esc(m.name) + (m.tag ? ' <span class="tag">' + esc(m.tag) + '</span>' : ""),
          esc(m.note), where(true), need ? '<span class="muted">Needs one install first.</span> <a data-copy="pip install parakeet-mlx">Copy the command</a>' : "", need);
      }).join("") + '</div>', ""];
    }
    if (name === "actions") {
      return ['Computer use', 'Picks what to click and type. Timing, clicks and typing always run on this Mac.', '<div role="radiogroup">' + ac.models.map(function (m) {
        var jev = m.id === "jev", side = where(m.local !== false);
        if (jev) side = ac.chosen === "jev" ? acctState("typesafe", f.jevKey) : f.jevKey ? statusLine("ok", "Connected") : side;
        var extra = jev && ac.chosen === "jev" && !f.jevKey ? '<span class="muted">Needs a TypeSafe account. Kinglet picks until then.</span>' : "";
        return choice(m.id === ac.chosen, { "data-actions": m.id }, esc(m.name) + (jev ? ' <span class="where cloud">' + I.cloud + 'Cloud</span>' : ""),
          esc(m.note), side, extra);
      }).join("") + '</div>', ac.chosen === "jev" ? "With Jev, what you say and the names of buttons, menus and links on screen go to TypeSafe. Screenshots stay here." : ""];
    }
    return reasoningSheet(f);
  }

  // The Reasoning sheet: a Provider menu (Off, or one of the providers) and a Model menu ("dropdown for
  // provider, and then a dropdown for model"). Choices apply at once, like the rest.
  var CONNECT = { anthropic: "Add Key", openai: "Add Key", chatgpt: "Sign In", typesafe: "Add Key", "vercel-gateway": "Add Key" };
  function acctState(id, conn) { return conn ? statusLine("ok", "Connected") : connectBtn(id, CONNECT[id]); }
  function modelsOf(p) { return S.handoff.models[p] || []; }

  function reasoningSheet(f) {
    var h = f.h, v = f.v, p = f.prov, conn = !!h.connected[p.id];
    var provMenu = pick("reason.provider", [["off", "Off"]].concat(h.providers.map(function (x) { return [x.id, x.name]; })),
      f.online ? h.provider : "off", "Provider");
    var rows = row("Provider", f.online ? esc(p.via) + (conn ? " · connected" : "") : "Off. Everything stays on this Mac.",
      (f.online && !conn && CONNECT[p.id] ? connectBtn(p.id, CONNECT[p.id]) : "") + provMenu);
    if (f.online) {
      var list = modelsOf(p.id), cur = byId(list, v["handoff.model"]), opts = list.map(function (m) { return [m.id, m.name]; });
      if (!cur) opts.unshift([v["handoff.model"], v["handoff.model"]]);
      rows += row("Model", cur ? esc(cur.note) : "", pick("handoff.model", opts, v["handoff.model"], "Model"));
    } else {
      rows += row("Model", "Pick a provider first.", '<span class="select"><select disabled aria-label="Model"><option>None</option></select></span>', "disabled");
    }
    var whom = providerName(h.provider);
    var note = f.online ? "Each step sends a screenshot and the names of what's on screen to " + whom + "." : "";
    return ['Reasoning', "For long or open-ended requests Kinglet can't do alone.", '<div class="group">' + rows + '</div>' +
      (note ? '<p class="sheet-privacy">' + esc(note) + '</p>' : ""), ""];
  }
  function check(key, on, text) {
    return '<label class="check"><button class="checkbox' + (on ? " on" : "") + '" role="checkbox"' + attr({ "aria-checked": on ? "true" : "false", "data-switch": key }) + '></button>' + esc(text) + '</label>';
  }

  function sheetHtml() {
    if (!sheet || S.pane !== "models") return "";
    var b = sheetBody(sheet);
    return '<div class="sheet-backdrop" data-sheet-close><div class="sheet" role="dialog" aria-modal="true" aria-labelledby="sheet-title">' +
      '<div class="sheet-head"><h2 id="sheet-title">' + b[0] + '</h2><p>' + b[1] + '</p></div><div class="sheet-body">' + b[2] + '</div>' +
      '<div class="sheet-foot"><span class="sheet-note">' + (b[4] || esc(b[3] || "")) + '</span><button class="btn primary" id="sheet-done" data-sheet-done>Done</button></div></div></div>';
  }

  // ------------------------------------------------------------------ Accounts
  var ACCOUNTS = [
    { id: "anthropic", secret: "anthropic-api-key", name: "Anthropic", icon: "claude", desc: "Claude models, billed to your Claude Console account. Claude plans can't be used by other apps.", env: "ANTHROPIC_API_KEY", ph: "sk-ant-…" },
    { id: "chatgpt", name: "OpenAI (ChatGPT plan)", icon: "openai", desc: "Uses your ChatGPT Plus or Pro plan. No API key needed." },
    { id: "openai", secret: "openai-api-key", name: "OpenAI (API key)", icon: "openai", desc: "GPT models, billed to your OpenAI API account.", env: "OPENAI_API_KEY", ph: "sk-…" },
    { id: "vercel-gateway", secret: "ai-gateway-api-key", name: "Vercel AI Gateway", icon: "cloud", desc: "Use your Vercel or Token Pass API key for cloud hand-offs.", env: "AI_GATEWAY_API_KEY", ph: "Paste your Gateway key" },
    { id: "typesafe", secret: "typesafe-api-key", name: "TypeSafe", icon: "pointer", desc: "For Jev, a computer-use model in the cloud.", env: "TYPESAFE_API_KEY", ph: "Paste your key" }
  ];

  function acctRow(a, desc, end) {
    return '<div class="row acct" id="acct-' + a.id + '"><span class="acct-ico" aria-hidden="true">' + I[a.icon] + '</span><div class="row-main"><div class="row-title">' + esc(a.name) + '</div>' +
      '<div class="row-desc">' + desc + '</div></div>' + (end ? '<div class="row-end">' + end + '</div>' : "") + '</div>';
  }
  function keyAccount(a) {
    var k = S.handoff.keys[a.secret] || {}, t = testStatus(a.id);
    var under = t ? '<div class="row-status">' + t + '</div>' : "";
    if (k.saved) {
      if (adding === a.id) adding = null;
      var src = k.where === "env" ? "from " + a.env : k.where === "dotenv" ? "from .env.local" : "in your Keychain";
      return acctRow(a, esc(a.desc) + '<div class="row-status">' + statusLine("ok", "Connected") + ' <span class="mono muted">' + esc(k.masked) + '</span> <span class="muted">· ' + src + '</span></div>' + under,
        '<button class="btn" data-test="' + a.id + '">Test</button>' + (["env", "dotenv"].indexOf(k.where) >= 0 ? "" : '<button class="btn" data-remove="' + a.id + '">Remove</button>'));
    }
    if (adding === a.id) {
      var dk = "key-" + a.id;
      return acctRow(a, esc(a.desc) + ' <a data-open="' + a.id + '-keys">Get a key</a>' + under +
        '<div class="key-entry"><input class="field mono key" type="password" autocomplete="off" spellcheck="false"' +
        attr({ id: dk, "data-draft": dk, placeholder: a.ph, "aria-label": a.name + " API key" }) + '>' +
        '<button class="btn primary" data-save="' + a.id + '">Save</button><button class="btn" data-add-cancel>Cancel</button></div>', "");
    }
    return acctRow(a, esc(a.desc) + under, '<button class="btn" data-add="' + a.id + '">Add Key</button>');
  }
  function chatgptAccount(a) {
    var c = S.handoff.chatgpt, t = testStatus("chatgpt");
    if (c.signed_in && c.plan) {
      return acctRow(a, esc(a.desc) + '<div class="row-status">' + statusLine("ok", c.email ? "Signed in as " + c.email : "Signed in") + ' <a data-open="chatgpt-usage">Set a usage cap</a></div>' +
        (t ? '<div class="row-status">' + t + '</div>' : ""), '<button class="btn" data-test="chatgpt">Test</button><button class="btn" data-signout>Sign Out</button>');
    }
    if (c.busy) return acctRow(a, "Sign in on the page that opened, then come back here.", '<span class="dot busy"></span><button class="btn" data-cancel-signin>Cancel</button>');
    return acctRow(a, esc(a.desc) + (c.message ? status(c.signed_in ? "warn" : "err", c.message) : ""), '<button class="btn" data-signin>Sign In</button>');
  }

  function accounts() {
    var by = {}; ACCOUNTS.forEach(function (a) { by[a.id] = a; });
    var gateway = keyAccount(by["vercel-gateway"]);
    var onlyGateway = !!S.settings["privacy.gateway_only"];
    return '<h1 class="pane-title">Accounts</h1><p class="pane-lede">Connect a cloud model once, then pick it in <a data-goto="models">Models</a>. Keys stay in your Mac\'s Keychain, never in the settings file.</p>' +
      section("Reasoning", '<div class="group">' + (onlyGateway ? gateway :
        keyAccount(by.anthropic) + chatgptAccount(by.chatgpt) + keyAccount(by.openai) + gateway) + '</div>') +
      (onlyGateway ? "" : section("Computer use", '<div class="group">' + keyAccount(by.typesafe) + '</div>'));
  }

  // ------------------------------------------------------------------ Memory › People (the pane is
  // "Memory" so more can join People later): the names OpenDive
  // listens for, with a number and/or email, for "text Sam that …" and "write a draft to Sam". Contacts are read
  // only when Import is clicked, and only the people ticked in its sheet are kept.
  var editing = null;           // null | "new" | a person's key
  var picked = {};              // Import sheet: contact id -> true
  function initials(n) {
    var w = String(n || "").trim().split(/\s+/);
    return esc(((w[0] || "").charAt(0) + (w.length > 1 ? w[w.length - 1].charAt(0) : "")).toUpperCase() || "?");
  }
  function personForm(p) {
    var k = p ? p.key : "new", d = function (f) { return "p-" + f; };
    if (drafts["p-for"] !== k) { drafts["p-for"] = k; drafts[d("name")] = p ? p.name : ""; drafts[d("phone")] = p ? p.phone_shown || p.phone : ""; drafts[d("email")] = p ? p.email : ""; }
    return '<div class="row person editing"><span class="avatar" aria-hidden="true">' + (p ? initials(p.name) : I.people) + '</span><div class="row-main"><div class="person-fields">' +
      '<input class="field"' + attr({ id: "p-name", "data-draft": "p-name", placeholder: "Name, as you say it", "aria-label": "Name", autocomplete: "off", spellcheck: "false" }) + '>' +
      '<input class="field num"' + attr({ id: "p-phone", "data-draft": "p-phone", placeholder: "Phone number", "aria-label": "Phone number", autocomplete: "off", inputmode: "tel" }) + '>' +
      '<input class="field"' + attr({ id: "p-email", "data-draft": "p-email", placeholder: "Email (optional)", "aria-label": "Email", autocomplete: "off", spellcheck: "false" }) + '>' +
      '</div></div><div class="row-end"><button class="btn" data-person-cancel>Cancel</button><button class="btn primary" data-person-save="' + esc(k) + '">Save</button></div></div>';
  }
  function personRow(p) {
    if (editing === p.key) return personForm(p);
    var how = [p.phone ? '<span class="num">' + esc(p.phone_shown || p.phone) + '</span>' : "", p.email ? esc(p.email) : ""].filter(Boolean).join('<span class="sep">·</span>');
    return '<div class="row person"><span class="avatar" aria-hidden="true">' + initials(p.name) + '</span><div class="row-main"><div class="row-title">' + esc(p.name) + '</div>' +
      '<div class="row-desc">' + how + '</div></div><div class="row-end">' +
      '<button class="btn" data-person-edit="' + esc(p.key) + '">Edit</button><button class="btn" data-person-remove="' + esc(p.key) + '" aria-label="Remove ' + esc(p.name) + '">Remove</button></div></div>';
  }
  function memoryPane() {
    var list = S.people || [];
    var tools = '<button class="btn" data-contacts-load>Import from Contacts…</button><button class="btn primary" data-person-add' + (editing === "new" ? " disabled" : "") + '>Add Person</button>';
    var q = (drafts["m-search"] || "").trim().toLowerCase();
    var shown = !q ? list : list.filter(function (p) {       // search (owner 12-18): name, number or email
      return [p.name, p.phone, p.phone_shown, p.email].join(" ").toLowerCase().indexOf(q) >= 0 ||
        (q.replace(/\D/g, "").length > 2 && String(p.phone || "").replace(/\D/g, "").indexOf(q.replace(/\D/g, "")) >= 0);
    });
    var search = list.length ? '<div class="search people-search"><span class="search-ico">' + I.search + '</span><input class="field"' + attr({ id: "m-search", "data-draft": "m-search", "data-redraw": true, placeholder: "Search " + list.length + (list.length === 1 ? " person" : " people"), "aria-label": "Search people", autocomplete: "off", spellcheck: "false" }) + '></div>' : "";
    var body = (editing === "new" ? personForm(null) : "") + shown.map(personRow).join("");
    if (list.length && !shown.length && editing !== "new") body = '<div class="empty small">No one matches “' + esc(q) + '”.</div>';
    if (!list.length && editing !== "new") {
      body = '<div class="empty"><span class="empty-ico">' + I.people + '</span><div class="empty-title">No one yet</div>' +
        '<div class="empty-desc">Add the people you text or email, or import them from Contacts.</div></div>';
    }
    return '<h1 class="pane-title">Memory</h1><p class="pane-lede">What OpenDive remembers about you, saved on this Mac.</p>' +
      section("People", '<p class="section-lede">The names you say, with a number or an email. OpenDive listens for these names so it hears them right, and uses them when you say \u201ctext Sam that I\u2019m on my way\u201d.</p>' + search + '<div class="group">' + body + '</div>', { side: '<span class="tools">' + tools + '</span>',
        note: 'A text is typed into Messages and waits for you: press Return or say \u201csend it\u201d. You can also say \u201cremember that Sam\u2019s number is 555 123 4567\u201d.' });
  }
  function contactsSheet() {
    var c = S.contacts;
    if (!c || S.pane !== "memory") return "";
    var q = (drafts["c-search"] || "").trim().toLowerCase();
    var known = {}; (S.people || []).forEach(function (p) { known[p.name.toLowerCase()] = 1; });
    var body;
    if (c.busy) body = '<div class="empty small"><span class="dot busy"></span> Reading Contacts… macOS may ask you first.</div>';
    else if (c.error) body = '<div class="empty small">' + statusLine("err", c.error) + '</div>';
    else {
      var rows = c.list.filter(function (r) {
        return !q || r.name.toLowerCase().indexOf(q) >= 0 || r.phones.join(" ").indexOf(q) >= 0 || r.emails.join(" ").toLowerCase().indexOf(q) >= 0;
      });
      body = '<div class="search"><span class="search-ico">' + I.search + '</span><input class="field"' + attr({ id: "c-search", "data-draft": "c-search", "data-redraw": true, placeholder: "Search " + c.list.length + " contacts", "aria-label": "Search contacts", autocomplete: "off", spellcheck: "false" }) + '></div>' +
        '<div class="contact-list" role="listbox" aria-multiselectable="true">' + (rows.length ? rows.slice(0, 300).map(function (r) {
          var on = !!picked[r.id], had = known[r.name.toLowerCase()];
          return '<button class="contact' + (on ? " on" : "") + '" role="option"' + attr({ "aria-selected": on ? "true" : "false", "data-contact": r.id }) + '>' +
            '<span class="checkbox' + (on ? " on" : "") + '" aria-hidden="true"></span><span class="avatar sm" aria-hidden="true">' + initials(r.name) + '</span>' +
            '<span class="contact-main"><span class="contact-name">' + esc(r.name) + (had ? ' <span class="tag">In People</span>' : "") + '</span>' +
            '<span class="contact-how">' + esc([r.phones[0], r.emails[0]].filter(Boolean).join(" · ")) + '</span></span></button>';
        }).join("") : '<div class="empty small">No contacts match.</div>') + '</div>';
    }
    var n = Object.keys(picked).filter(function (k) { return picked[k]; }).length;
    return '<div class="sheet-backdrop" data-contacts-close><div class="sheet" role="dialog" aria-modal="true" aria-labelledby="sheet-title">' +
      '<div class="sheet-head"><h2 id="sheet-title">Import from Contacts</h2><p>Pick the people you text or email. Only the ones you pick are kept.</p></div>' +
      '<div class="sheet-body">' + body + '</div><div class="sheet-foot"><span class="sheet-note">' + (n ? n + " selected" : "") + '</span>' +
      '<button class="btn" data-contacts-close>Cancel</button><button class="btn primary" data-contacts-add' + (n ? "" : " disabled") + '>Add ' + (n === 1 ? "1 Person" : (n || "") + " People") + '</button></div></div></div>';
  }

  function sentence(s) { s = String(s || ""); s = s.charAt(0).toUpperCase() + s.slice(1); return /[.!?]$/.test(s) ? s : s + "."; }

  function testStatus(id) {
    var t = (S.handoff.tests || {})[id];
    if (!t) return "";
    return statusLine(t.busy ? "busy" : t.ok ? "ok" : "err", t.message);
  }

  // ------------------------------------------------------------------ Shortcuts
  function recorder(key) {
    var v = S.settings[key];
    if (recording === key) return '<button class="recorder recording" data-record="' + key + '">Type a shortcut…</button>';
    return '<button class="recorder" data-record="' + key + '" aria-label="Change shortcut">' + keycaps(v) + '</button>';
  }
  function shortcuts() {
    var v = S.settings;
    var holdOn = v["ui.hold"] !== "none";
    var holdSel = '<span class="keys' + (holdOn ? "" : " dim") + '">' + keycaps(holdOn ? v["ui.hold"] : "ctrl-opt") + '</span>' + sw("hold", holdOn, "Hold to talk");
    return '<h1 class="pane-title">Shortcuts</h1><p class="pane-lede">These work in every app. Click a shortcut, then press the new keys.</p>' +
      section("", '<div class="group">' +
        row("Hold to talk", "Hold the keys alone, speak, and let go.", holdSel) +
        row("Listen on and off", "Starts and stops listening.", recorder("ui.shortcut")) +
        row("Type a command", "Opens a text field.", recorder("ui.type_shortcut") +
          (v["ui.type_shortcut"] !== "none" ? '<button class="btn" data-clear="ui.type_shortcut" aria-label="Turn off">Off</button>' : "")) +
        '</div>', { note: recording ? "Press the keys you want, with at least one of ⌃ ⌥ ⌘. Esc cancels." : "" }) +
      section("Speech", '<div class="group">' +
        row("Spoken shortcuts", "Replace misheard words or expand phrases. Reopen OpenDive after editing.",
          '<button class="btn" data-open="spoken-shortcuts">Edit File</button>') + '</div>') +
      section("Always", '<div class="group">' + S.shortcuts.fixed.map(function (f) {
        return row(esc(f[0]), "", '<span class="keys">' + (f[1] === "cmd-comma" ? "<kbd>⌘</kbd><kbd>,</kbd>" : keycaps(f[1])) + '</span>');
      }).join("") + '</div>', { note: "Moving the mouse or typing yourself also takes control back at any time." });
  }

  // ------------------------------------------------------------------ Privacy
  function permRow(id, ico, color, title, why, target) {
    var st = (S.permissions || {})[id];
    var end = st === true ? statusLine("ok", "Allowed") : st === false ? statusLine("warn", "Not allowed") + '<button class="btn" data-open="' + target + '">Open Settings</button>'
      : '<button class="btn" data-open="' + target + '">Open Settings</button>';
    return '<div class="row"><span class="perm-ico ' + color + ' ico">' + ico + '</span><div class="row-main"><div class="row-title">' + title +
      '</div><div class="row-desc">' + why + '</div></div><div class="row-end">' + end + '</div></div>';
  }
  function privacy() {
    var v = S.settings, h = S.handoff, m = S.memory || {}, c = m.counts || {};
    var online = v["handoff.mode"] === "online";
    var mem = [c.people ? c.people + (c.people === 1 ? " person" : " people") : "", c.apps ? c.apps + (c.apps === 1 ? " app" : " apps") : "",
      c.sites ? c.sites + (c.sites === 1 ? " site" : " sites") : ""].filter(Boolean).join(", ") || "Nothing yet";
    var hand = online
      ? (h.ready ? "On. Only requests Kinglet can't plan go to " + esc(providerName(h.provider)) + ", with screenshots of your main display."
        : "Turned on, but not set up yet, so nothing is sent.")
      : "Nothing is sent anywhere.";
    return '<h1 class="pane-title">Privacy</h1><p class="pane-lede">OpenDive runs on this Mac. This is everything it uses, and where it goes.</p>' +
      section("On this Mac", '<div class="group">' +
        '<div class="row"><span class="perm-ico ico blue">' + I.wave + '</span><div class="row-main"><div class="row-title">Your voice</div><div class="row-desc">Turned into words by ' +
          esc(S.speech.current === "parakeet" ? "Parakeet" : "Earlybird") + ' on this Mac. Audio is not sent anywhere.</div></div></div>' +
        '<div class="row"><span class="perm-ico ico indigo">' + I.screen + '</span><div class="row-main"><div class="row-title">Your screen</div><div class="row-desc">' + (S.actions && S.actions.current === "jev"
          ? "Read on this Mac. The names of buttons, menus and links, and what you said, go to TypeSafe so Jev can pick the action. Screenshots stay here."
          : "Read by Kinglet on this Mac to find what to click.") + '</div></div></div>' +
        '<div class="row"><span class="perm-ico ico gray">' + I.memory + '</span><div class="row-main"><div class="row-title">Memory</div><div class="row-desc">' + esc(mem) +
          '. Say “remember that Sam’s email is …” to add, “forget …” to remove.</div></div><div class="row-end">' +
          '<button class="btn" data-goto="memory">Open</button>' + (m.exists ? '<button class="btn" data-open="memory">Show in Finder</button>' : "") + '</div></div>' +
        '</div>') +
      section("Online", '<div class="group">' +
        row("Computer use", esc((S.actions && S.actions.current === "jev" ? "On. Jev, by TypeSafe, picks the actions from the names of what's on screen and what you said."
        : S.actions && S.actions.chosen === "jev" ? "Chosen, but no TypeSafe key yet, so nothing is sent." : "Off. Kinglet picks the actions on this Mac.")), '<button class="btn" data-goto="models">Change</button>') +
        row("Reasoning hand-off", hand, '<button class="btn" data-goto="models">Change</button>') + '</div>') +
      section("Permissions", '<div class="group">' +
        permRow("microphone", I.mic, "green", "Microphone", "To hear you.", "privacy-microphone") +
        permRow("accessibility", I.hand, "blue", "Accessibility", "To click, type and read what's on screen.", "privacy-accessibility") +
        permRow("screen", I.screen, "indigo", "Screen Recording", "To see apps that don't describe themselves, like Spotify.", "privacy-screen") +
        '</div>', { note: "macOS asks for these the first time they are needed. You can change them any time in System Settings." });
  }

  // ------------------------------------------------------------------ Welcome (the first run, once)
  function welcome() {
    var v = S.settings, p = S.permissions || {};
    var holdOn = v["ui.hold"] !== "none";
    var allowed = ["microphone", "accessibility"].every(function (k) { return p[k] === true; });
    var online = v["handoff.mode"] === "online";
    return '<div class="welcome"><div class="mark">' + appIcon(256) + '</div><h1>Welcome to OpenDive</h1>' +
      '<p>Say what you want done. OpenDive does it on your Mac while you\'re still talking.' +
      '</p></div>' +
      section('<span class="step">1</span>Allow access', '<div class="group">' +
        permRow("microphone", I.mic, "green", "Microphone", "To hear you.", "privacy-microphone") +
        permRow("accessibility", I.hand, "blue", "Accessibility", "To click, type and read what's on screen.", "privacy-accessibility") +
        permRow("screen", I.screen, "indigo", "Screen Recording", "Optional. For apps like Spotify.", "privacy-screen") +
        '</div>', { note: allowed ? "" : "macOS asks the first time OpenDive needs each one. Come back here once you've allowed them." }) +
      section('<span class="step">2</span>Try it', '<div class="group">' +
        (holdOn ? row("Hold to talk", "Hold the keys, say “open Safari and search for the weather”, and let go.",
          '<span class="keys">' + keycaps(v["ui.hold"]) + '</span>') : "") +
        row("Listen on and off", "Listens until you pause. Esc twice stops anything.",
          '<span class="keys">' + keycaps(v["ui.shortcut"]) + '</span>') +
        '</div>') +
      section('<span class="step">3</span>Long tasks <span class="optional">Optional</span>', '<div class="group">' +
        row("Hand off to Claude or ChatGPT", online ? "On. Long, open-ended tasks go to " + esc(providerName(S.handoff.provider)) + "."
          : "Off. Quick tasks run on this Mac with Kinglet.",
          '<button class="btn" data-goto="models">' + (online ? "Change…" : "Set Up…") + '</button>') +
        '</div>') +
      '<div class="welcome-foot"><button class="btn primary big" data-welcomed>Get Started</button></div>';
  }

  // ------------------------------------------------------------------ About
  function about() {
    var a = S.about || {};
    return '<div class="about"><div class="mark">' + appIcon(256) + '</div><h2>OpenDive</h2><p>Talk to your Mac. It acts while you\'re still talking.</p>' +
      '<p class="small">' + esc(a.version ? "Version " + a.version : "Research preview") + '</p></div>' +
      section("", '<div class="group">' +
        row("Speech to text", esc(S.speech.current === "parakeet" ? "Parakeet 0.6B (NVIDIA), on this Mac" : "Earlybird 29M, on this Mac"), '<button class="btn" data-open="' + (S.speech.current === "parakeet" ? "parakeet" : "earlybird") + '">Model card</button>') +
        row("Computer use", "Kinglet, on this Mac", "") +
        row("Source code", "Open source, MIT license.", '<button class="btn" data-open="github">GitHub</button>') +
        row("Getting started", "The short tour from the first start: try a command, find the menu.", '<button class="btn" data-onboarding>Show Welcome</button>') +
        row("Settings file", '<span class="mono">' + esc(S.path) + '</span>', "") +
        '</div>');
  }

  // ------------------------------------------------------------------ render
  var lastView = null, lastFlash = null;
  function render() {
    if (!S) return;
    var focus = document.activeElement && document.activeElement.id;
    var sel = focus && document.activeElement.selectionStart;
    var body = { welcome: welcome, general: general, models: models, memory: memoryPane, accounts: accounts, shortcuts: shortcuts, privacy: privacy, about: about }[S.pane] || models;
    var scroll = (document.querySelector(".content") || {}).scrollTop || 0;
    var samePane = app.getAttribute("data-shown") === S.pane;
    // a re-render of the same view (every click saves and the state comes back) must not replay the sheet's,
    // the toast's or the revealed rows' entrance: it read as the page reloading (the owner, 12-17)
    var view = S.pane + "|" + (sheet || "") + "|" + (adding || "") + "|" + (editing ? 1 : 0);
    var flashKey = S.flash ? S.flash.kind + ":" + S.flash.text : "";
    app.classList.toggle("steady", view === lastView);
    app.classList.toggle("steady-toast", flashKey === lastFlash);
    lastView = view; lastFlash = flashKey;
    app.innerHTML = sidebar() + '<main class="content" role="tabpanel"><div class="drag" data-drag></div><div class="content-inner"><div class="pane' +
      (samePane ? " still" : "") + '">' + body() + '</div></div></main>' + sheetHtml() + contactsSheet() + toast();
    app.setAttribute("data-shown", S.pane);
    app.removeAttribute("aria-busy");
    document.querySelectorAll("[data-draft]").forEach(function (el) {
      var k = el.getAttribute("data-draft");
      if (drafts[k] != null) el.value = drafts[k];
    });
    var c = document.querySelector(".content");
    if (c && samePane) c.scrollTop = scroll;
    if (sheet && !(focus && document.getElementById(focus) && closest(document.getElementById(focus), ".sheet"))) {
      var first = document.querySelector('.sheet [aria-checked="true"]') || document.getElementById("sheet-done");
      if (first) first.focus();
      focus = null;
    }
    if (editing && !focus && document.getElementById("p-name")) { document.getElementById("p-name").focus(); }
    if (adding && focus !== "key-" + adding && !sheet) { var kf = document.getElementById("key-" + adding); if (kf) { kf.focus(); focus = null; } }
    if (focus) {
      var el = document.getElementById(focus);
      if (el) { el.focus(); try { if (sel != null) el.setSelectionRange(sel, sel); } catch (e) { /* not a text field */ } }
    }
  }

  function toast() {
    var f = S.flash;
    if (!f || !f.text || f.kind === "open") return "";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { var t = document.querySelector(".toast"); if (t) t.remove(); S.flash = null; }, 4200);
    return '<div class="toast ' + esc(f.kind) + '" role="status"><span class="dot"></span>' + esc(f.text) + '</div>';
  }

  // ------------------------------------------------------------------ events
  function closest(el, sel) { return el && el.closest ? el.closest(sel) : null; }

  document.addEventListener("click", function (e) {
    var t = e.target, el;
    if ((el = closest(t, "[data-pane]"))) { sheet = null; adding = null; return window.opendive.pane(el.getAttribute("data-pane")); }
    if ((el = closest(t, "[data-sheet]"))) { sheet = el.getAttribute("data-sheet"); return render(); }
    if (closest(t, "[data-sheet-done]") || (t.hasAttribute && t.hasAttribute("data-sheet-close"))) { sheet = null; return render(); }
    if ((el = closest(t, "[data-connect]"))) {
      var cid = el.getAttribute("data-connect");
      sheet = null; adding = ["anthropic", "openai", "typesafe", "vercel-gateway"].indexOf(cid) >= 0 ? cid : null;
      return window.opendive.pane("accounts");
    }
    if (closest(t, "[data-person-add]")) { editing = "new"; drafts["p-for"] = null; return render(); }
    if ((el = closest(t, "[data-person-edit]"))) { editing = el.getAttribute("data-person-edit"); drafts["p-for"] = null; return render(); }
    if (closest(t, "[data-person-cancel]")) { editing = null; drafts["p-for"] = null; return render(); }
    if ((el = closest(t, "[data-person-save]"))) {
      var pk = el.getAttribute("data-person-save");
      send({ cmd: "person_save", old: pk === "new" ? "" : pk, name: (drafts["p-name"] || "").trim(),
        phone: (drafts["p-phone"] || "").trim(), email: (drafts["p-email"] || "").trim() });
      return;
    }
    if ((el = closest(t, "[data-person-remove]"))) return send({ cmd: "person_remove", name: el.getAttribute("data-person-remove") });
    if (closest(t, "[data-contacts-load]")) { picked = {}; drafts["c-search"] = ""; return send({ cmd: "contacts_load" }); }
    if ((el = closest(t, "[data-contact]"))) { var cid2 = el.getAttribute("data-contact"); picked[cid2] = !picked[cid2]; return render(); }
    if (closest(t, "[data-contacts-add]")) {
      return send({ cmd: "contacts_add", people: Object.keys(picked).filter(function (k) { return picked[k]; }).map(function (k) { return { id: k }; }) });
    }
    if ((t.hasAttribute && t.hasAttribute("data-contacts-close")) || closest(t, "button[data-contacts-close]")) { picked = {}; return send({ cmd: "contacts_close" }); }
    if ((el = closest(t, "[data-add]"))) { adding = el.getAttribute("data-add"); return render(); }
    if (closest(t, "[data-add-cancel]")) { if (adding) drafts["key-" + adding] = ""; adding = null; return render(); }
    if ((el = closest(t, "[data-goalpick]"))) return send({ cmd: "set", key: "goal.picker", value: el.getAttribute("data-goalpick") });
    if ((el = closest(t, "[data-goto]"))) { e.preventDefault(); return window.opendive.pane(el.getAttribute("data-goto")); }
    if ((el = closest(t, "[data-speech]"))) {
      if (el.getAttribute("aria-disabled") === "true" && !closest(t, "[data-copy]")) return;
      if (closest(t, "[data-copy]")) return send({ cmd: "copy", text: closest(t, "[data-copy]").getAttribute("data-copy") });
      return send({ cmd: "set", key: "speech.model", value: el.getAttribute("data-speech") });
    }
    if ((el = closest(t, "[data-copy]"))) return send({ cmd: "copy", text: el.getAttribute("data-copy") });
    if ((el = closest(t, "[data-actions]"))) return send({ cmd: "set", key: "actions.model", value: el.getAttribute("data-actions") });
    if ((el = closest(t, "[data-seg]"))) {
      var k = el.getAttribute("data-seg"), val = el.getAttribute("data-value");
      if (k === "handoff.mode") return send({ cmd: "online", on: val === "online" });
      return send({ cmd: "set", key: k, value: val });
    }
    if ((el = closest(t, "[data-switch]"))) {
      var on = el.getAttribute("aria-checked") !== "true";
      el.setAttribute("aria-checked", on ? "true" : "false");          // move at once; the state follows
      var key = el.getAttribute("data-switch");
      if (key === "hold") return send({ cmd: "set", key: "ui.hold", value: on ? "ctrl-opt" : "none" });
      if (key === "ask_first") return send({ cmd: "set", key: "handoff.ask_first", value: on });
      if (key === "goal") return send({ cmd: "goal", on: on });
      if (key === "handoff") return send({ cmd: "online", on: on });
    }
    if ((el = closest(t, "[data-provider]"))) return send({ cmd: "provider", provider: el.getAttribute("data-provider") });
    if ((el = closest(t, "[data-save]"))) {
      var p = el.getAttribute("data-save"), v = (drafts["key-" + p] || "").trim();
      drafts["key-" + p] = "";
      return send({ cmd: "save_key", provider: p, value: v });
    }
    if ((el = closest(t, "[data-remove]"))) return send({ cmd: "remove_key", provider: el.getAttribute("data-remove") });
    if ((el = closest(t, "[data-test]"))) return send({ cmd: "test", provider: el.getAttribute("data-test") });
    if (closest(t, "[data-welcomed]")) return send({ cmd: "welcomed" });
    if (closest(t, "[data-onboarding]")) return send({ cmd: "onboarding" });
    if (closest(t, "[data-signin]")) return send({ cmd: "signin" });
    if (closest(t, "[data-cancel-signin]")) return send({ cmd: "cancel_signin" });
    if (closest(t, "[data-signout]")) return send({ cmd: "signout" });
    if ((el = closest(t, "[data-open]"))) { e.preventDefault(); return send({ cmd: "open", target: el.getAttribute("data-open") }); }
    if ((el = closest(t, "[data-record]"))) {
      var r = el.getAttribute("data-record");
      recording = recording === r ? null : r;
      send({ cmd: "recording", on: !!recording });
      return render();
    }
    if ((el = closest(t, "[data-clear]"))) return send({ cmd: "set", key: el.getAttribute("data-clear"), value: "none" });
    if (recording && !closest(t, ".recorder")) { recording = null; send({ cmd: "recording", on: false }); render(); }
  });

  document.addEventListener("change", function (e) {
    var t = e.target;
    if (t.hasAttribute("data-model")) send({ cmd: "model", model: t.value });
    if (t.hasAttribute("data-goal-picker")) send({ cmd: "set", key: "goal.picker", value: t.value });
    if (t.hasAttribute("data-pick")) {
      var pk = t.getAttribute("data-pick");
      if (pk === "reason.provider") {
        if (t.value === "off") send({ cmd: "online", on: false });
        else { send({ cmd: "provider", provider: t.value }); send({ cmd: "online", on: true }); }
      }
      else if (pk === "provider") send({ cmd: "provider", provider: t.value });
      else if (pk === "handoff.model") send({ cmd: "model", model: t.value });
      else send({ cmd: "set", key: pk, value: t.value });
    }
    if (t.hasAttribute("data-hold")) send({ cmd: "set", key: "ui.hold", value: t.value });
    if (t.hasAttribute("data-commit")) { drafts[t.getAttribute("data-draft")] = null; send({ cmd: "set", key: t.getAttribute("data-commit"), value: t.value.trim() }); }
  });

  document.addEventListener("input", function (e) {
    var t = e.target;
    if (t.hasAttribute("data-draft")) drafts[t.getAttribute("data-draft")] = t.value;
    if (t.hasAttribute("data-redraw")) render();
  });

  document.addEventListener("mousedown", function (e) {
    if (e.button === 0 && e.target.hasAttribute && e.target.hasAttribute("data-drag")) send({ cmd: "drag" });
  });

  var CODE = { Space: "space", Enter: "return", Tab: "tab", Backspace: "delete", Comma: "comma", Period: "period",
    Slash: "slash", Semicolon: "semicolon", Quote: "quote", Minus: "minus", Equal: "equal", BracketLeft: "left_bracket",
    BracketRight: "right_bracket", Backslash: "backslash", Backquote: "grave", ArrowLeft: "left", ArrowRight: "right",
    ArrowUp: "up", ArrowDown: "down" };
  function keyName(e) {
    if (/^Key[A-Z]$/.test(e.code)) return e.code.slice(3).toLowerCase();
    if (/^Digit[0-9]$/.test(e.code)) return e.code.slice(5);
    if (/^F([1-9]|1[0-2])$/.test(e.code)) return e.code.toLowerCase();
    return CODE[e.code] || null;
  }

  document.addEventListener("keydown", function (e) {
    if (recording) {
      e.preventDefault();
      if (e.key === "Escape") { recording = null; send({ cmd: "recording", on: false }); return render(); }
      if (["Control", "Alt", "Meta", "Shift"].indexOf(e.key) >= 0) return;
      var k = keyName(e);
      var mods = (e.ctrlKey ? "ctrl-" : "") + (e.altKey ? "opt-" : "") + (e.metaKey ? "cmd-" : "") + (e.shiftKey ? "shift-" : "");
      if (!k || !(e.ctrlKey || e.altKey || e.metaKey)) return;     // needs a modifier besides Shift
      var key = recording;
      recording = null;
      send({ cmd: "recording", on: false });
      send({ cmd: "set", key: key, value: mods + k });
      return;
    }
    if (e.key === "Escape" && sheet) { e.preventDefault(); sheet = null; return render(); }
    if (e.key === "Escape" && S && S.contacts) { e.preventDefault(); picked = {}; return send({ cmd: "contacts_close" }); }
    if (e.key === "Escape" && editing) { e.preventDefault(); editing = null; drafts["p-for"] = null; return render(); }
    if (e.key === "Enter" && editing && e.target && /^p-/.test(e.target.id || "")) {
      var sv = document.querySelector("[data-person-save]");
      if (sv) { e.preventDefault(); return sv.click(); }
    }
    if (e.key === "Escape" && adding && e.target && e.target.id === "key-" + adding) { e.preventDefault(); drafts["key-" + adding] = ""; adding = null; return render(); }
    if (e.metaKey && (e.key === "w" || e.key === "W")) { e.preventDefault(); send({ cmd: "close" }); }
    if ((e.key === "Enter" || e.key === " ") && e.target && e.target.getAttribute && e.target.getAttribute("role") === "button" &&
        e.target.tagName === "SPAN") { e.preventDefault(); e.stopPropagation(); return send({ cmd: "copy", text: e.target.getAttribute("data-copy") }); }
    if (e.key === "Enter" && e.target && e.target.id && e.target.id.indexOf("key-") === 0) {
      var save = document.querySelector('[data-save="' + e.target.id.slice(4) + '"]');
      if (save) save.click();
    }
    if (e.key === "Enter" && e.target && e.target.hasAttribute && e.target.hasAttribute("data-commit")) e.target.blur();
  });

  send({ cmd: "ready" });
})();
