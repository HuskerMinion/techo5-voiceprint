"""VoicePrint's web page: who is enrolled, and enrolling a new person on a device.

As a Home Assistant app it is the sidebar page (ingress): its links are relative, so they work under
the path HA serves it from.
"""

from __future__ import annotations

import re

from aiohttp import web

import asyncio

from .enrollment import SENTENCES, Enrollment
from .store import Store

INGRESS_PROXY = "172.30.32.2"  # the Supervisor's ingress address, the only one an app's page should answer
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,31}$")


def make_app(store: Store, enrollment: Enrollment, devices: dict[str, str], conductor=None,
             settings=None, setup=None, answer=None) -> web.Application:
    """`conductor`, if given, makes the device lead enrollment (see conduct.py)."""
    password = getattr(settings, "web_password", "") or ""

    ingress = bool(getattr(settings, "ingress", False))

    @web.middleware
    async def guard(request, handler):
        """As a Home Assistant app, only HA's ingress proxy reaches the page (behind HA's own login).
        Otherwise, with web_password set, the page asks for it (user "voiceprint")."""
        if ingress and request.remote != INGRESS_PROXY:
            return web.Response(status=403, text="VoicePrint's page opens from Home Assistant's sidebar")
        if password and not ingress:
            import base64
            import hmac
            got = request.headers.get("Authorization", "")
            ok = False
            if got.startswith("Basic "):
                try:
                    user, _, pw = base64.b64decode(got[6:]).decode().partition(":")
                    ok = user == "voiceprint" and hmac.compare_digest(pw, password)
                except Exception:
                    ok = False
            if not ok:
                return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="VoicePrint"'})
        return await handler(request)

    app = web.Application(middlewares=[guard])

    async def page(_):
        return web.Response(text=PAGE, content_type="text/html")

    async def state(_):
        return web.json_response({
            "people": store.summary(),
            "devices": [{"id": k, "name": v} for k, v in sorted(devices.items(), key=lambda kv: kv[1].lower())],
            "sessions": {d: s.view() for d, s in enrollment.sessions.items()},
            "last": enrollment.last,
            "sentences": len(SENTENCES),
        })

    async def start(req):
        body = await req.json()
        label, device = str(body.get("label", "")).strip(), str(body.get("device", ""))
        if not LABEL_RE.match(label):
            return web.json_response({"error": "Use 1-32 letters, digits, spaces, - or _."}, status=400)
        if device not in devices:
            return web.json_response({"error": "Pick a device."}, status=400)
        action = enrollment.start(label, device)
        if conductor is not None:
            asyncio.get_running_loop().create_task(conductor.carry_out(device, action))
        return web.json_response({"ok": True, "led": conductor is not None})

    async def cancel(req):
        device = str((await req.json()).get("device", ""))
        if enrollment.cancel(device) and conductor is not None:
            from .enrollment import Action
            asyncio.get_running_loop().create_task(conductor.carry_out(
                device, Action(reply="", ended=True, show=("VoicePrint", "Canceled. Nothing was saved."))))
        return web.json_response({"ok": True})

    async def remove(req):
        label = str((await req.json()).get("label", ""))
        store.remove(label)
        store.save()
        if answer is not None:
            answer.forget(label)
        return web.json_response({"ok": True})

    async def answer_state(_):
        return web.json_response({"rules": answer.rules if answer is not None else {}})

    async def answer_set(req):
        if answer is None:
            return web.json_response({"error": "not available"}, status=503)
        body = await req.json()
        device = str(body.get("device", ""))
        if device not in devices:
            return web.json_response({"error": "unknown device"}, status=400)
        known = {p["label"] for p in store.summary()}
        people = body.get("people")
        people = [str(x) for x in people if str(x) in known] if isinstance(people, list) else None
        if people is not None and set(people) == known:
            people = None  # everyone enrolled: answer everyone, including people enrolled later
        answer.set(device, people)
        return web.json_response({"ok": True, "rules": answer.rules})

    async def setup_state(_):
        if setup is None:
            return web.json_response({"error": "no Home Assistant connection configured"}, status=503)
        try:
            return web.json_response(await setup.status())
        except Exception as e:
            return web.json_response({"error": str(e)}, status=502)

    async def setup_do(req):
        if setup is None:
            return web.json_response({"error": "no Home Assistant connection configured"}, status=503)
        step = req.match_info["step"]
        body = await req.json() if req.can_read_body else {}
        try:
            if step == "connect":
                msg = await setup.connect()
            elif step == "replies":
                msg = await setup.replies()
            elif step == "copy":
                msg = await setup.copy_pipeline(str(body.get("name", "")))
            elif step == "use":
                msg = await setup.use(str(body.get("select", "")), str(body.get("option", "")))
            else:
                return web.json_response({"error": "unknown step"}, status=404)
            return web.json_response({"ok": True, "message": msg})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=502)

    app.router.add_get("/api/setup", setup_state)
    app.router.add_post("/api/setup/{step}", setup_do)
    app.router.add_get("/", page)
    app.router.add_get("/api/state", state)
    app.router.add_post("/api/enroll/start", start)
    app.router.add_post("/api/enroll/cancel", cancel)
    app.router.add_post("/api/people/remove", remove)
    app.router.add_get("/api/answer", answer_state)
    app.router.add_post("/api/answer", answer_set)
    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VoicePrint</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#1b1f24; --muted:#5d6670; --line:#dde1e6; --accent:#2f6fde; --ok:#1d8a4a; --bad:#c0392b; }
@media (prefers-color-scheme: dark) { :root { --bg:#14171b; --card:#1d2126; --ink:#e7eaee; --muted:#9aa3ad; --line:#2d333a; --accent:#6ea0ff; --ok:#4cc27e; --bad:#ff7b6b; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, sans-serif; }
main { max-width: 720px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 1.5rem; margin: 0 0 4px; } h2 { font-size: 1.1rem; margin: 0 0 12px; }
p.sub { color: var(--muted); margin: 0 0 24px; }
section { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
table { width: 100%; border-collapse: collapse; } td, th { text-align: left; padding: 6px 4px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 500; font-size: .9rem; }
label { display:block; font-size:.9rem; color:var(--muted); margin: 8px 0 4px; }
input, select { width: 100%; font: inherit; padding: 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); color: var(--ink); min-height: 44px; }
button { font: inherit; padding: 10px 16px; min-height: 44px; border-radius: 8px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.row { display:flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
.read { font-size: 1.25rem; line-height: 1.6; padding: 16px; border-left: 4px solid var(--accent); background: var(--bg); border-radius: 8px; margin: 12px 0; }
.ok { color: var(--ok); } .bad { color: var(--bad); } .muted { color: var(--muted); }
.err { color: var(--bad); min-height: 1.5em; margin-top: 8px; }
ol.steps { padding-left: 20px; margin: 8px 0 0; }
</style></head>
<body><main>
<h1>VoicePrint</h1>
<p class="sub">Knows who is speaking to each device.</p>

<section id="enroll-card">
  <h2>Add a person</h2>
  <div id="enroll-form">
    <label for="label">Name (as it should appear in Home Assistant)</label>
    <input id="label" maxlength="32" autocomplete="off">
    <label for="device">Device to record on (the one they talk to most)</label>
    <select id="device"></select>
    <ol class="steps muted">
      <li>Stand where you usually talk to the device.</li>
      <li>Press Start. The device says a short sentence; repeat it in your normal voice.</li>
      <li>It says "Got it" and the next one, eight in all. No wake word needed.</li>
      <li>You can also start on any device by saying the wake word and "learn my voice". Say "stop" to end it.</li>
    </ol>
    <div class="row"><button class="primary" id="start">Start</button></div>
    <div class="err" id="err"></div>
  </div>
  <div id="enroll-live" hidden></div>
</section>

<section>
  <h2>People</h2>
  <div id="people"></div>
</section>

<section>
  <h2>Who each device answers</h2>
  <p class="muted">Every device answers everyone unless you choose. A device set to some people says
  "Sorry, I only answer certain people here" to anyone else, and to a voice it can't name.
  "Learn my voice" always works.</p>
  <div id="answer"></div>
</section>

<section id="setup-card">
  <h2>Set up in Home Assistant</h2>
  <div id="setup"><p class="muted">Checking…</p></div>
  <div class="err" id="setup-err"></div>
</section>
</main>
<script>
const $ = (id) => document.getElementById(id);
let current = null; // device being enrolled from this page
async function post(path, body) {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  return [r.ok, await r.json()];
}
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function renderPeople(people) {
  if (!people.length) { $("people").innerHTML = '<p class="muted">Nobody yet.</p>'; return; }
  $("people").innerHTML = '<table><tr><th>Name</th><th>Voiceprints</th><th></th></tr>' + people.map(p =>
    '<tr><td>' + esc(p.label) + '</td><td>' + Object.entries(p.prints).map(([d, v]) => esc(d) + ' <span class="muted">(' + v.n + ')</span>').join('<br>') +
    '</td><td><button data-rm="' + esc(p.label) + '">Remove</button></td></tr>').join('') + '</table>';
  document.querySelectorAll("[data-rm]").forEach(b => b.onclick = async () => {
    if (confirm("Remove " + b.dataset.rm + "'s voiceprints?")) { await post("api/people/remove", {label: b.dataset.rm}); refresh(); }
  });
}
function renderDevices(devices) {
  const sel = $("device"), keep = sel.value;
  if (sel.options.length === devices.length) return;
  sel.innerHTML = '<option value="">Choose…</option>' + devices.map(d => '<option value="' + esc(d.id) + '">' + esc(d.name) + '</option>').join('');
  sel.value = keep;
}
function renderLive(st) {
  const s = current && st.sessions[current], last = current && st.last[current];
  $("enroll-form").hidden = !!s; $("enroll-live").hidden = !s && !last;
  if (!s && !last) return;
  const v = s || last;
  const takes = v.takes.map(t => '<li class="' + (t.ok ? 'ok' : 'bad') + '">Take ' + t.n + ': ' + esc(t.why) + '</li>').join('');
  let html = '<h2>' + esc(v.label) + '</h2>';
  if (s) {
    if (v.sentence) html += '<p>Sentence ' + (v.step + 1) + ' of ' + v.of + '. Repeat after the device:</p><div class="read">' + esc(v.sentence) + '</div>';
    else html += '<p>Waiting for the name…</p>';
  } else {
    html += v.note === "saved" ? '<p class="ok">Saved. ' + esc(v.label) + ' is recognized from the next command on.</p>' : '<p class="bad">' + esc(v.note) + '</p>';
  }
  if (takes) html += '<ul>' + takes + '</ul>';
  html += '<div class="row">' + (s ? '<button id="cancel">Cancel</button>' : '<button id="again">Add another person</button>') + '</div>';
  $("enroll-live").innerHTML = html;
  if ($("cancel")) $("cancel").onclick = async () => { await post("api/enroll/cancel", {device: current}); current = null; refresh(); };
  if ($("again")) $("again").onclick = () => { current = null; $("label").value = ""; $("enroll-live").hidden = true; $("enroll-form").hidden = false; };
}
let answerSig = "";
async function renderAnswer(st) {
  let rules = {};
  try { rules = (await (await fetch("api/answer")).json()).rules || {}; } catch (e) { return; }
  const people = st.people.map(p => p.label);
  const sig = JSON.stringify([rules, people, st.devices.map(d => d.id)]);
  if (sig === answerSig) return;  // don't redraw under someone's finger
  answerSig = sig;
  if (!people.length) { $("answer").innerHTML = '<p class="muted">Enroll someone first.</p>'; return; }
  $("answer").innerHTML = '<table><tr><th>Device</th><th>Answers</th></tr>' + st.devices.map(d => {
    const only = rules[d.id];
    return '<tr><td>' + esc(d.name) + '</td><td>' + people.map(p =>
      '<label style="display:inline-flex;gap:6px;align-items:center;margin:0 12px 0 0;color:var(--ink)">' +
      '<input type="checkbox" style="width:auto;min-height:0" data-dev="' + esc(d.id) + '" value="' + esc(p) + '"' +
      (!only || only.includes(p) ? ' checked' : '') + '>' + esc(p) + '</label>').join('') +
      (only ? '' : ' <span class="muted">(everyone)</span>') + '</td></tr>';
  }).join('') + '</table>';
  document.querySelectorAll("[data-dev]").forEach(b => b.onchange = async () => {
    const dev = b.dataset.dev;
    const chosen = [...document.querySelectorAll('[data-dev="' + CSS.escape(dev) + '"]')].filter(x => x.checked).map(x => x.value);
    if (!chosen.length) { b.checked = true; return; }  // at least one person; "everyone" is all of them
    await post("api/answer", {device: dev, people: chosen}); answerSig = ""; refresh();
  });
}
async function refresh() {
  try {
    const st = await (await fetch("api/state")).json();
    if (!current) { const ks = Object.keys(st.sessions); if (ks.length) current = ks[0]; }
    renderDevices(st.devices); renderPeople(st.people); renderLive(st); renderAnswer(st);
  } catch (e) { /* keep the last view */ }
}
$("start").onclick = async () => {
  $("err").textContent = "";
  const [ok, r] = await post("api/enroll/start", {label: $("label").value, device: $("device").value});
  if (!ok) { $("err").textContent = r.error; return; }
  current = $("device").value; refresh();
};
function mark(done) { return done ? '<span class="ok">Done</span>' : '<span class="muted">Not yet</span>'; }
function copyName(st, pipeline) {
  const base = pipeline === "preferred" ? st.preferred : pipeline;
  return base ? base + st.suffix : null;
}
async function step(path, body) {
  $("setup-err").textContent = "";
  const [ok, r] = await post("api/setup/" + path, body || {});
  if (!ok) $("setup-err").textContent = r.error || "That didn't work.";
  loadSetup();
}
async function loadSetup() {
  let st;
  try { const r = await fetch("api/setup"); st = await r.json(); if (!r.ok) throw new Error(st.error); }
  catch (e) { $("setup").innerHTML = '<p class="bad">' + esc(e.message || e) + '</p>'; return; }
  const names = new Set(st.pipelines.map(p => p.name));
  let h = '<table>';
  h += '<tr><td>1. VoicePrint in Home Assistant (Wyoming, ' + esc(st.connect.address) + ':' + st.connect.port + ')</td><td>' + mark(st.connect.done) + '</td><td>' +
       (st.connect.done ? '' : '<button data-step="connect">Connect</button>') + '</td></tr>';
  h += '<tr><td>2. Spoken replies and speaker helpers</td><td>' + mark(st.replies.done) + '</td><td><button data-step="replies">' + (st.replies.done ? 'Redo' : 'Set up') + '</button></td></tr>';
  h += '</table><h2 style="margin-top:16px">3. Pipelines</h2><p class="muted">A VoicePrint copy is the same pipeline with VoicePrint as its speech-to-text.</p><table>';
  st.pipelines.filter(p => !p.is_copy).forEach(p => {
    h += '<tr><td>' + esc(p.name) + '</td><td>' + mark(p.copy) + '</td><td><button data-copy="' + esc(p.name) + '">' + (p.copy ? 'Update copy' : 'Make a copy') + '</button></td></tr>';
  });
  h += '</table><h2 style="margin-top:16px">4. Devices</h2><table><tr><th>Device</th><th>Wake word</th><th>Pipeline</th><th></th></tr>';
  st.devices.forEach(d => {
    let btn = '';
    if (d.voiceprint) {
      const back = d.pipeline.replace(/ VoicePrint( test)?$/, "");
      if (d.options.includes(back)) btn = '<button data-select="' + esc(d.select) + '" data-option="' + esc(back) + '">Stop using VoicePrint</button>';
    } else {
      const base = copyName(st, d.pipeline);
      const c = base && [...names].find(n => n.startsWith(base));
      btn = c ? '<button class="primary" data-select="' + esc(d.select) + '" data-option="' + esc(c) + '">Use VoicePrint</button>'
                              : '<span class="muted">make a copy of ' + esc(d.pipeline === "preferred" ? st.preferred : d.pipeline) + ' first</span>';
    }
    h += '<tr><td>' + esc(d.name) + '</td><td>' + esc(d.wake) + '</td><td>' + esc(d.pipeline) + '</td><td>' + btn + '</td></tr>';
  });
  h += '</table><h2 style="margin-top:16px">5. Tell the assistant</h2><p class="muted">Add this line to your assistant\'s instructions (Settings, Voice assistants, the conversation agent) so “my” means the person speaking:</p><div class="read" style="font-size:1rem">' + esc(st.agent_line) + '</div>';
  $("setup").innerHTML = h;
  document.querySelectorAll("[data-step]").forEach(b => b.onclick = () => step(b.dataset.step));
  document.querySelectorAll("[data-copy]").forEach(b => b.onclick = () => step("copy", {name: b.dataset.copy}));
  document.querySelectorAll("[data-select]").forEach(b => b.onclick = () => step("use", {select: b.dataset.select, option: b.dataset.option}));
}
refresh(); setInterval(refresh, 1500); loadSetup();
</script>
</body></html>
"""
