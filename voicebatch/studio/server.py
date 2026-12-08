"""Optional stdlib HTTP duty panel.

Run with ``python -m voicebatch.studio.cli serve --case-dir DIR`` and open
http://127.0.0.1:8765/.  The same :class:`~voicebatch.studio.system.StudioSystem`
object backs the JSON API and the tiny vanilla-JS page, so the panel is a real
operator surface for auditioning and dispatching/cancelling tickets.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .reviewer import DutyOfficer
from .system import StudioSystem

PANEL_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>录音棚检修面板</title>
<style>
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",monospace;margin:0;background:#101418;color:#e6edf3}
header{padding:14px 20px;background:#161b22;border-bottom:1px solid #30363d;display:flex;gap:16px;align-items:center}
h1{font-size:18px;margin:0}.muted{color:#8b949e;font-size:12px}
.wrap{padding:16px 20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
.studio{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px}
.studio h2{font-size:15px;margin:0 0 8px}.dev{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;font-size:13px}
.dev:nth-child(even){background:#1c232b}.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.ok{background:#3fb950}.lost{background:#f85149}.silent{background:#d29922}.suspect,.missing{background:#db6d28}.closed{background:#6e7681}
.ticket{border-top:1px solid #30363d;padding:10px 0;font-size:13px}
.ticket .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:6px}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:5px 12px;cursor:pointer;font-size:12px}
button.cancel{background:#9e6a03}button.aud{background:#1f6feb}button:disabled{opacity:.4;cursor:default}
.badge{padding:1px 8px;border-radius:10px;font-size:11px;background:#30363d}
a{color:#58a6ff}
</style></head><body>
<header><h1>录音棚 · 检修单面板</h1><span class="muted" id="updated"></span>
<button onclick="load()">刷新</button><span class="muted">每 2 秒自动刷新</span></header>
<div class="wrap" id="panels"></div>
<script>
async function load(){
  const r=await fetch('/api/state'); const d=await r.json();
  const root=document.getElementById('panels'); root.innerHTML='';
  for(const [sid,s] of Object.entries(d.studios)){
    const box=document.createElement('div'); box.className='studio';
    let html=`<h2>棚 ${sid} · 本机 ${s.panel.machine_id} <span class="muted">${s.panel.devices.length} 路</span></h2>`;
    for(const dev of s.panel.devices){
      html+=`<div class="dev"><span class="dot ${dev.state}"></span><b>${dev.device_id}</b>
        <span class="muted">ch${(dev.channel??-1)+1}</span>
        <span class="badge">${({ok:'正常',lost:'失联',silent:'静默',suspect:'可疑',missing:'缺轨',closed:'已关闭'})[dev.state]||dev.state}</span>
        ${dev.lost_at!=null?`<span class="muted">@${dev.lost_at.toFixed(3)}s</span>`:''}
        ${dev.latency_ms?`<span class="muted">定位 ${dev.latency_ms.toFixed(1)}ms</span>`:''}
        ${dev.ticket_id?`<span class="muted">${dev.ticket_id}</span>`:''}</div>`;
    }
    html+='<div style="margin-top:10px">';
    for(const t of s.book.tickets){
      const zh={open:'待处理',reviewing:'试听中',dispatched:'已派修',cancelled:'已撤单',cleared:'已解除'};
      html+=`<div class="ticket"><b>${t.ticket_id}</b> · ${t.device_id} · ${t.kind==='mic_disconnect'?'话筒失联':t.kind==='actor_silence'?'演员静默':'迟到缺轨'}
        <span class="badge">${zh[t.status]||t.status}</span>
        ${t.lost_at!=null?`<span class="muted">失联时间 ${t.lost_at.toFixed(3)}s</span>`:''}
        <div class="row">
        <button class="aud" onclick="aud('${t.ticket_id}')">试听前后段</button>
        <button onclick="decide('${t.ticket_id}','dispatch')">派修</button>
        <button class="cancel" onclick="decide('${t.ticket_id}','cancel')">撤单</button>
        <span class="muted" id="msg-${t.ticket_id}"></span></div></div>`;
    }
    html+='</div>'; box.innerHTML=html; root.appendChild(box);
  }
  document.getElementById('updated').textContent='更新于 '+new Date().toLocaleTimeString();
}
async function aud(id){ const w=window.open('/api/audition/'+encodeURIComponent(id)+'?before=2&after=2','_blank'); }
async function decide(id,action){
  const note=action==='dispatch'?'值班员确认话筒失联，派修':'值班员试听确认演员静默，撤单';
  const r=await fetch('/api/tickets/'+encodeURIComponent(id)+'/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,officer:'值班员',note})});
  const d=await r.json(); document.getElementById('msg-'+id).textContent=d.ok?'已处理：'+d.status:d.error; load();
}
load(); setInterval(load,2000);
</script></body></html>"""


def make_handler(system: StudioSystem) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "StudioPanel/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path == "/" or path == "/index.html":
                return self._html(PANEL_HTML)
            if path == "/api/state":
                with lock:
                    return self._json(system.snapshot())
            if path == "/api/tickets":
                out = []
                for sid, rt in system.studios.items():
                    for t in rt.book.tickets.values():
                        out.append(t.to_dict())
                return self._json({"tickets": out})
            if path.startswith("/api/audition/"):
                ticket_id = path.rsplit("/", 1)[-1]
                before = float(qs.get("before", ["2"])[0])
                after = float(qs.get("after", ["2"])[0])
                for rt in system.studios.values():
                    ticket = rt.book.get(ticket_id)
                    if ticket is None:
                        continue
                    try:
                        aud = DutyOfficer(rt.book).review(ticket_id, before_s=before, after_s=after)
                        with open(aud.path, "rb") as fh:
                            body = fh.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    except Exception as exc:  # pragma: no cover
                        return self._json({"error": str(exc)}, 500)
                return self._json({"error": f"ticket not found: {ticket_id}"}, 404)
            return self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path.startswith("/api/tickets/") and path.endswith("/decide"):
                ticket_id = path.split("/")[3]
                length = int(self.headers.get("Content-Length", 0))
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    return self._json({"ok": False, "error": "bad json"}, 400)
                action = payload.get("action")
                if action not in ("dispatch", "cancel"):
                    return self._json({"ok": False, "error": "action must be dispatch|cancel"}, 400)
                with lock:
                    for rt in system.studios.values():
                        if rt.book.get(ticket_id) is not None:
                            try:
                                ticket = DutyOfficer(
                                    rt.book, officer=payload.get("officer", "值班员")
                                ).decide(
                                    ticket_id, action, note=payload.get("note", ""), audition=False
                                )
                                return self._json({"ok": True, "ticket": ticket.to_dict(),
                                                   "status": ticket.status})
                            except Exception as exc:
                                return self._json({"ok": False, "error": str(exc)}, 500)
                return self._json({"ok": False, "error": "ticket not found"}, 404)
            return self._json({"error": "not found"}, 404)

    return Handler


def serve(system: StudioSystem, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(system))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
