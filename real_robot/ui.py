"""Local read-only visual interface (stdlib HTTP server + inline HTML/JS + MJPEG).

The web server exposes only read-only GET endpoints and never accepts motion commands.
Bind to 127.0.0.1 by default; use an SSH tunnel to view it from another machine.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from .runtime import DryRunRuntime


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NOSD Real Robot — Read-only Dry-run Monitor</title>
<style>
  :root { --bg:#0f1419; --panel:#171e26; --panel2:#1d2733; --text:#e6edf3; --muted:#8b98a5; --good:#2ea043; --warn:#d29922; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
  header { padding:12px 18px; background:#111820; border-bottom:1px solid #263241; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  h1 { font-size:16px; margin:0 12px 0 0; font-weight:600; }
  .badge { padding:2px 8px; border-radius:10px; font-size:12px; border:1px solid #303d4d; background:#1b2430; }
  .badge.good { border-color:var(--good); color:#7ee787; }
  .badge.warn { border-color:var(--warn); color:#f2cc60; }
  .badge.bad { border-color:var(--bad); color:#ffa198; }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; padding:14px 18px 28px; }
  section { background:var(--panel); border:1px solid #263241; border-radius:8px; padding:12px 14px; min-height:120px; }
  h2 { font-size:13px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 10px; font-weight:600; }
  .camera-wrap { background:#000; border:1px solid #263241; border-radius:6px; overflow:hidden; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center; }
  .camera-wrap img { width:100%; height:100%; object-fit:contain; display:block; }
  table.kv { width:100%; border-collapse:collapse; }
  table.kv td { padding:3px 4px; vertical-align:top; border-bottom:1px solid #202b37; }
  table.kv td:first-child { color:var(--muted); width:38%; white-space:nowrap; }
  .mono { white-space:pre-wrap; word-break:break-all; }
  .row { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0; }
  .chip { background:var(--panel2); border:1px solid #2e3b4b; border-radius:5px; padding:3px 7px; font-size:12px; }
  .muted { color:var(--muted); }
  .small { font-size:12px; }
  ul.events { margin:0; padding-left:18px; max-height:150px; overflow:auto; }
  ul.events li { margin-bottom:3px; font-size:12px; }
  .err { color:#ffa198; }
  .ok { color:#7ee787; }
  .warn-text { color:#f2cc60; }
  select { background:var(--panel2); color:var(--text); border:1px solid #344354; border-radius:4px; padding:2px 6px; }
</style>
</head>
<body>
<header>
  <h1>NOSD Real-Robot Monitor</h1>
  <span id="badge-dry" class="badge warn">DRY-RUN</span>
  <span id="badge-write" class="badge good">WRITES DISABLED</span>
  <span id="badge-ro" class="badge">READ-ONLY UI</span>
  <span id="config-version" class="badge"></span>
  <span id="software" class="badge"></span>
</header>
<main>
  <section>
    <h2>Camera</h2>
    <div class="row">
      <select id="camera-select"></select>
      <span id="camera-info" class="small muted"></span>
    </div>
    <div class="camera-wrap"><img id="camera-stream" alt="camera stream"></div>
    <table class="kv small" id="camera-stats"></table>
  </section>

  <section>
    <h2>Robot Feedback (read-only)</h2>
    <table class="kv" id="robot-table"></table>
  </section>

  <section>
    <h2>Joystick &amp; Candidate Action</h2>
    <div class="row" id="joystick-chips"></div>
    <table class="kv small" id="teleop-table"></table>
  </section>

  <section>
    <h2>Recording</h2>
    <table class="kv" id="recording-table"></table>
    <div class="small muted" id="recording-cameras"></div>
  </section>

  <section>
    <h2>Sync &amp; Drop Diagnostics</h2>
    <table class="kv" id="sync-table"></table>
  </section>

  <section>
    <h2>Recent Events</h2>
    <ul class="events" id="events-list"></ul>
  </section>
</main>
<script>
function esc(x) {
  return String(x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmt(v, digits=2) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(digits);
  return esc(v);
}
function fmtNumList(arr, digits=2) {
  if (!Array.isArray(arr)) return '—';
  return arr.map(v => fmt(v, digits)).join(', ');
}
function fmtAge(ns) {
  if (!ns) return '—';
  const ageMs = (Date.now() * 1e6 - ns) / 1e6;
  return ageMs >= 0 ? ageMs.toFixed(0) + ' ms ago' : '—';
}
function kvRows(pairs) {
  return pairs.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('');
}
let currentCamera = null;
let cameraList = [];
async function refresh() {
  try {
    const r = await fetch('/state', {cache:'no-store'});
    const s = await r.json();
    document.getElementById('badge-dry').textContent = s.dry_run ? 'DRY-RUN' : 'MOCK-WRITE';
    document.getElementById('badge-dry').className = 'badge ' + (s.dry_run ? 'warn' : 'bad');
    document.getElementById('badge-write').textContent = s.write_enabled ? 'MOCK WRITES' : 'WRITES DISABLED';
    document.getElementById('badge-write').className = 'badge ' + (s.write_enabled ? 'warn' : 'good');
    document.getElementById('config-version').textContent = 'cfg ' + s.config_version;
    document.getElementById('software').textContent = 'v' + s.software_version;
    // cameras
    const cams = s.cameras || {};
    const names = Object.keys(cams).sort();
    const sel = document.getElementById('camera-select');
    if (JSON.stringify(names) !== JSON.stringify(cameraList)) {
      cameraList = names;
      sel.innerHTML = names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
      if (!currentCamera || !names.includes(currentCamera)) currentCamera = names[0] || null;
      if (currentCamera) { sel.value = currentCamera; setStream(); }
    }
    const cam = currentCamera ? cams[currentCamera] : null;
    if (cam) {
      const info = cam.info || {};
      const st = cam.stats || {};
      document.getElementById('camera-info').textContent =
        `${info.width || '?'}x${info.height || '?'} ${info.pixel_format || ''} ${info.path_source || ''}`;
      document.getElementById('camera-stats').innerHTML = kvRows([
        ['frames', fmt(st.frames_valid)], ['invalid', fmt(st.frames_invalid)],
        ['dropped', fmt(st.dropped_frames)], ['actual fps', fmt(st.actual_fps, 1)],
        ['last frame', fmt(cam.latest_frame_index)], ['capture age', fmtAge(cam.latest_t_wall_ns)],
        ['last error', `<span class="${cam.last_error ? 'err' : 'muted'}">${esc(cam.last_error || 'none')}</span>`],
      ]);
    } else {
      document.getElementById('camera-info').textContent = 'no camera';
      document.getElementById('camera-stats').innerHTML = '';
    }
    // robot
    const rb = s.robot || {};
    const st = rb.state;
    let robotRows = [];
    if (st) {
      const errCls = st.error_code === 0 ? 'ok' : 'err';
      const connCls = st.controller_connected === 1 ? 'ok' : 'err';
      robotRows = [
        ['source', esc(st.source)],
        ['controller_connected', `<span class="${connCls}">${esc(st.controller_connected)}</span>`],
        ['power_on', esc(st.power_on)],
        ['error_code', `<span class="${errCls}">${esc(st.error_code)}</span>`],
        ['fresh_mode', esc(st.fresh_mode)],
        ['joints_deg', `<span class="mono">${fmtNumList(st.joints_deg)}</span>`],
        ['gripper_value', fmt(st.gripper_value)],
        ['eef_pose mm/deg', `<span class="mono">${fmtNumList(st.eef_pose_mm_deg)}</span>`],
        ['is_moving / paused', `${esc(st.is_moving)} / ${esc(st.is_paused)}`],
        ['read_latency_ms', fmt(st.read_latency_ms, 1)],
        ['last read error', `<span class="${rb.last_error ? 'err' : 'muted'}">${esc(rb.last_error || 'none')}</span>`],
        ['consecutive errors', esc(rb.consecutive_errors)],
      ];
    } else {
      robotRows = [['state', '<span class="muted">waiting for read-only state…</span>'],
                   ['last read error', `<span class="err">${esc(rb.last_error || 'none')}</span>`]];
    }
    document.getElementById('robot-table').innerHTML = kvRows(robotRows);
    // joystick/teleop
    const js = s.joystick || {};
    const snap = js.snapshot || {};
    const axes = snap.axes || {};
    const btns = snap.buttons || {};
    const chips = [];
    chips.push(`<span class="chip ${snap.connected ? 'ok' : 'err'}">joystick ${snap.connected ? 'connected' : 'disconnected'}</span>`);
    chips.push(`<span class="chip">${esc(snap.device || '—')}</span>`);
    for (const k of Object.keys(axes).sort((a,b)=>+a-+b)) chips.push(`<span class="chip">axis${esc(k)}=${esc(axes[k])}</span>`);
    const pressed = Object.keys(btns).filter(k => btns[k]).sort((a,b)=>+a-+b);
    chips.push(`<span class="chip">pressed: ${pressed.length ? pressed.map(k=>'btn'+esc(k)).join(' ') : 'none'}</span>`);
    document.getElementById('joystick-chips').innerHTML = chips.join('');
    const tp = s.teleop || {};
    const cand = tp.candidate_action || {};
    const viol = tp.violations || [];
    document.getElementById('teleop-table').innerHTML = kvRows([
      ['candidate joints_deg', `<span class="mono">${fmtNumList(cand.joint_targets_deg)}</span>`],
      ['candidate gripper', fmt(cand.gripper_target)],
      ['step_deg', fmt(tp.step_deg)],
      ['accepted', tp.accepted === null || tp.accepted === undefined ? '—' : (tp.accepted ? '<span class="ok">yes</span>' : '<span class="err">rejected</span>')],
      ['violations', `<span class="mono ${viol.length ? 'err' : 'muted'}">${viol.length ? esc(viol.join('; ')) : 'none'}</span>`],
      ['dry_run / dispatched', `${esc(tp.dry_run)} / ${esc(tp.dispatched)}`],
    ]);
    // recording
    const rec = s.recording || {};
    document.getElementById('recording-table').innerHTML = kvRows([
      ['active', rec.active ? '<span class="ok">YES</span>' : '<span class="muted">no</span>'],
      ['status', esc(rec.status || '—')],
      ['episode_id', esc(rec.episode_id || '—')],
      ['task_id', esc(rec.task_id || '—')],
      ['instruction', esc(rec.instruction || '—')],
      ['state samples', esc(rec.state_samples ?? 0)],
      ['action requests', esc(rec.action_requests ?? 0)],
      ['dispatched / rejected', `${esc(rec.actions_dispatched ?? 0)} / ${esc(rec.actions_rejected ?? 0)}`],
      ['success mark', rec.success === null || rec.success === undefined ? '—' : esc(rec.success)],
      ['last episode', `${esc(rec.last_episode_id || '—')} (${esc(rec.last_episode_status || '—')}, success=${esc(rec.last_episode_success)})`],
    ]);
    const rcams = rec.cameras || {};
    document.getElementById('recording-cameras').innerHTML = Object.keys(rcams).sort().map(n => {
      const c = rcams[n];
      return `<span class="chip">${esc(n)}: frames=${esc(c.frames)} dropped=${esc(c.dropped)} qdrop=${esc(c.queue_dropped)}</span>`;
    }).join(' ') || '<span class="muted">no active episode frames</span>';
    // sync
    const sync = s.sync || {};
    const camRows = Object.keys(cams).sort().map(n => {
      const st2 = (cams[n] || {}).stats || {};
      return [n, `fps=${fmt(st2.actual_fps,1)} frames=${esc(st2.frames_valid)} dropped=${esc(st2.dropped_frames)} invalid=${esc(st2.frames_invalid)}`];
    });
    document.getElementById('sync-table').innerHTML = kvRows([
      ['camera count', esc(sync.camera_count ?? 0)],
      ['latest frame skew ms', fmt(sync.max_latest_frame_skew_ms)],
      ...camRows,
    ]);
    // events
    const evs = (s.recent_events || []).slice().reverse().slice(0, 25);
    document.getElementById('events-list').innerHTML = evs.map(e => {
      const extra = Object.keys(e).filter(k => !['t_mono_ns','t_wall_ns','type'].includes(k))
        .map(k => `${esc(k)}=${esc(typeof e[k] === 'object' ? JSON.stringify(e[k]) : e[k])}`).join(' ');
      return `<li><span class="muted">${esc(e.type)}</span> ${extra}</li>`;
    }).join('') || '<li class="muted">none</li>';
  } catch (err) {
    console.error(err);
  }
}
function setStream() {
  if (!currentCamera) return;
  const img = document.getElementById('camera-stream');
  img.src = '/stream?camera=' + encodeURIComponent(currentCamera) + '&t=' + Date.now();
}
document.getElementById('camera-select').addEventListener('change', e => {
  currentCamera = e.target.value; setStream();
});
setInterval(refresh, 500);
refresh();
</script>
</body>
</html>
"""


class UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: DryRunRuntime, *, jpeg_quality: int = 80, stream_fps: float = 10.0) -> None:
        super().__init__(server_address, UIHandler)
        self.runtime = runtime
        self.jpeg_quality = int(jpeg_quality)
        self.stream_fps = float(stream_fps)
        self.stopping = threading.Event()


class UIHandler(BaseHTTPRequestHandler):
    server: UIServer

    def log_message(self, fmt: str, *args: Any) -> None:  # keep console quiet
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/healthz":
            self._send_json({"ok": True, "read_only": True})
        elif path == "/state":
            self.server.runtime.refresh_counts()
            self._send_json(self.server.runtime.hub.snapshot())
        elif path == "/stream":
            cam = (qs.get("camera") or [None])[0]
            max_frames = int((qs.get("max_frames") or ["0"])[0])
            self._serve_stream(cam, max_frames)
        else:
            self._send_json({"error": "not_found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        # The UI is deliberately read-only: no motion/recording control endpoints exist.
        self._send_json({"error": "read_only_ui"}, status=405)

    def _serve_stream(self, camera_name: Optional[str], max_frames: int) -> None:
        runtime = self.server.runtime
        import cv2

        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
        except Exception:
            return
        sent = 0
        last_seq = -1
        period = 1.0 / max(1.0, self.server.stream_fps)
        while not self.server.stopping.is_set():
            names = runtime.camera_names()
            name = camera_name if camera_name in names else (names[0] if names else None)
            if name is None:
                time.sleep(0.1)
                continue
            stream = runtime.camera_streams.get(name)
            frame, seq = stream.latest_with_seq() if stream is not None else (None, -1)
            if frame is None:
                time.sleep(0.05)
                continue
            if seq == last_seq and max_frames <= 0:
                time.sleep(0.01)
                continue
            last_seq = seq
            ok, buf = cv2.imencode(".jpg", frame.image, [int(cv2.IMWRITE_JPEG_QUALITY), self.server.jpeg_quality])
            if not ok:
                continue
            data = buf.tobytes()
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            sent += 1
            if max_frames > 0 and sent >= max_frames:
                break
            time.sleep(period)


def make_server(runtime: DryRunRuntime, host: str = "127.0.0.1", port: int = 8765) -> UIServer:
    return UIServer(
        (host, int(port)),
        runtime,
        jpeg_quality=runtime.cfg.ui.jpeg_quality,
        stream_fps=runtime.cfg.ui.stream_fps,
    )


def serve_ui(runtime: DryRunRuntime, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = make_server(runtime, host, port)
    print(f"Read-only UI listening on http://{host}:{port}/ (no motion endpoints)", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.stopping.set()
        server.server_close()
