"""The Gadget: a self-contained HTML widget served by the agent at ``/ui`` (loopback only).

No CDN, no web fonts: a system font stack that approximates Geist, monospace for
numbers. Polls ``/local/state`` every second and posts to ``/local/approve``,
``/local/reject`` and ``/local/revoke`` (JSON bodies; loopback only, no token).
"""

from __future__ import annotations

_HTML = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Split-LoRA · Gadget</title>
<style>
  :root {
    --bg: #000; --card: #0a0a0a; --card2: #111; --line: #1f1f1f; --line2: #2e2e2e;
    --fg: #ededed; --mute: #8f8f8f; --dim: #5c5c5c;
    --blue: #0a72ef; --green: #45dc7a; --amber: #f5a524; --red: #ee4444; --violet: #a78bfa;
    --sans: "Geist", "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: "Geist Mono", ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--fg); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
  body { display: flex; justify-content: center; padding: 18px 10px; }
  .w { width: 100%; max-width: 380px; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
       box-shadow: 0 0 0 1px rgba(255,255,255,.02), 0 24px 60px -12px rgba(0,0,0,.8); overflow: hidden; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-bottom: 1px solid var(--line); }
  .dots { display: flex; gap: 6px; }
  .dots i { width: 10px; height: 10px; border-radius: 50%; background: #2a2a2a; display: block; }
  .ttl { flex: 1; min-width: 0; }
  .ttl b { display: block; font-size: 13px; font-weight: 600; letter-spacing: -.01em; }
  .ttl span { display: block; font-size: 11px; color: var(--mute); font-family: var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .badge { font: 600 10px/1 var(--mono); letter-spacing: .06em; padding: 5px 8px; border-radius: 999px; border: 1px solid var(--line2);
           color: var(--mute); display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
  .badge.idle { color: var(--mute); }
  .badge.pending { color: var(--amber); border-color: rgba(245,165,36,.35); background: rgba(245,165,36,.08); }
  .badge.pending::before, .badge.fetch::before, .badge.train::before { animation: pulse 1.2s ease-in-out infinite; }
  .badge.ok { color: var(--blue); border-color: rgba(10,114,239,.4); background: rgba(10,114,239,.1); }
  .badge.fetch { color: var(--violet); border-color: rgba(167,139,250,.35); background: rgba(167,139,250,.08); }
  .badge.serve { color: var(--green); border-color: rgba(69,220,122,.35); background: rgba(69,220,122,.08); }
  .badge.train { color: var(--green); border-color: rgba(69,220,122,.5); background: rgba(69,220,122,.14); }
  .badge.err { color: var(--red); border-color: rgba(238,68,68,.4); background: rgba(238,68,68,.1); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
  .sec { padding: 14px; border-bottom: 1px solid var(--line); }
  .sec:last-child { border-bottom: 0; }
  .lbl { font-size: 11px; color: var(--mute); text-transform: uppercase; letter-spacing: .06em; margin-bottom: 8px; display: flex; justify-content: space-between; }
  .lbl em { font-style: normal; color: var(--dim); text-transform: none; letter-spacing: 0; font-family: var(--mono); }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .kv { background: var(--card2); border: 1px solid var(--line); border-radius: 8px; padding: 8px 9px; min-width: 0; }
  .kv span { display: block; font-size: 10px; color: var(--mute); margin-bottom: 3px; }
  .kv b { display: block; font: 500 13px/1.2 var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .mem { margin-top: 12px; }
  .track { position: relative; height: 8px; background: #161616; border: 1px solid var(--line); border-radius: 999px; overflow: hidden; }
  .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; transition: width .35s ease; }
  .fill.cap { background: repeating-linear-gradient(45deg, #202020 0 4px, #191919 4px 8px); }
  .fill.don { background: var(--blue); }
  .fill.don.live { background: linear-gradient(90deg, var(--blue), var(--green)); }
  .fill.prog { background: var(--violet); }
  .legend { display: flex; justify-content: space-between; margin-top: 6px; font: 11px var(--mono); color: var(--mute); }
  .legend i { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
  .card { background: var(--card2); border: 1px solid var(--line2); border-radius: 10px; padding: 12px; }
  .card.req { border-color: rgba(245,165,36,.35); box-shadow: inset 0 0 0 1px rgba(245,165,36,.05); }
  .row { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-size: 12px; padding: 4px 0; }
  .row span { color: var(--mute); }
  .row b { font: 500 12px var(--mono); text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 62%; }
  .big { font: 600 28px/1 var(--mono); letter-spacing: -.02em; }
  .big small { font-size: 13px; color: var(--mute); font-weight: 500; margin-left: 4px; }
  .slider { margin: 12px 0 4px; }
  .slider .top { display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 8px; }
  .slider .top > span { font-size: 11px; color: var(--mute); }
  input[type=range] { -webkit-appearance: none; appearance: none; width: 100%; height: 6px; border-radius: 999px; outline: none;
                      background: linear-gradient(90deg, var(--fg) 0%, var(--fg) var(--p, 50%), #262626 var(--p, 50%)); }
  input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 18px; height: 18px; border-radius: 50%; background: #fff; border: 3px solid #000; box-shadow: 0 0 0 1px #444; cursor: pointer; }
  input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; background: #fff; border: 3px solid #000; cursor: pointer; }
  .ticks { display: flex; justify-content: space-between; font: 10px var(--mono); color: var(--dim); margin-top: 6px; }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
  button { font: 600 13px var(--sans); height: 36px; border-radius: 8px; border: 1px solid var(--line2); cursor: pointer; transition: background .15s, opacity .15s; }
  button:disabled { opacity: .5; cursor: default; }
  .b-pri { background: #ededed; color: #0a0a0a; border-color: #ededed; }
  .b-pri:hover:not(:disabled) { background: #fff; }
  .b-sec { background: transparent; color: var(--fg); }
  .b-sec:hover:not(:disabled) { background: #1a1a1a; }
  .b-red { width: 100%; margin-top: 12px; background: rgba(238,68,68,.12); color: #ff6b6b; border-color: rgba(238,68,68,.45); }
  .b-red:hover:not(:disabled) { background: rgba(238,68,68,.22); }
  .slice { display: flex; align-items: center; gap: 2px; margin: 10px 0 2px; height: 18px; }
  .slice i { flex: 1; height: 100%; background: #1c1c1c; border-radius: 2px; }
  .slice i.on { background: var(--green); }
  .slice i.on.wait { background: var(--violet); }
  .empty { text-align: center; padding: 10px 4px 4px; color: var(--mute); font-size: 12px; line-height: 1.5; }
  .empty .ring { width: 34px; height: 34px; margin: 0 auto 10px; border-radius: 50%; border: 2px solid #262626; border-top-color: var(--mute); animation: spin 2.4s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .err { color: #ff8080; font: 12px/1.4 var(--mono); word-break: break-word; }
  .log { font: 11px/1.6 var(--mono); color: var(--dim); max-height: 66px; overflow: hidden; }
  .foot { display: flex; justify-content: space-between; padding: 9px 14px; font: 10px var(--mono); color: var(--dim); background: #070707; }
  .hide { display: none !important; }
  .toast { position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%); background: #1a1a1a; border: 1px solid var(--line2); color: var(--fg);
           font: 12px var(--sans); padding: 8px 12px; border-radius: 8px; opacity: 0; transition: opacity .2s; pointer-events: none; }
  .toast.on { opacity: 1; }
</style>
</head>
<body>
<div class="w">
  <div class="bar">
    <div class="dots"><i></i><i></i><i></i></div>
    <div class="ttl"><b>Split-LoRA</b><span id="nodeName">…</span></div>
    <span id="badge" class="badge idle">IDLE</span>
  </div>

  <div class="sec">
    <div class="lbl">Este nodo <em id="backend">—</em></div>
    <div class="grid">
      <div class="kv"><span>Memoria del equipo</span><b id="hw">—</b></div>
      <div class="kv"><span>Tope a donar</span><b id="maxm">—</b></div>
      <div class="kv"><span>Donando ahora</span><b id="don">0 GB</b></div>
    </div>
    <div class="mem">
      <div class="track"><div id="capBar" class="fill cap"></div><div id="donBar" class="fill don"></div></div>
      <div class="legend"><span><i style="background:var(--blue)"></i>donada <b id="donPct">0%</b></span><span><i style="background:#262626"></i>tope <b id="capPct">0%</b></span><span id="hwTot">— GB</span></div>
    </div>
  </div>

  <div class="sec" id="secIdle">
    <div class="empty"><div class="ring"></div>En espera, sin modelo cargado.<br>Cuando un coordinador pida memoria, aparece acá.</div>
  </div>

  <div class="sec hide" id="secReq">
    <div class="lbl">Pedido de memoria entrante <em id="reqAge"></em></div>
    <div class="card req">
      <div class="row"><span>Quién pide</span><b id="rqFrom">—</b></div>
      <div class="row"><span>Modelo</span><b id="rqModel">—</b></div>
      <div class="row"><span>Trabajo</span><b id="rqJob">—</b></div>
      <div class="row"><span>Capas propuestas</span><b id="rqLayers">—</b></div>
      <div class="row"><span>Memoria pedida</span><b id="rqMem">—</b></div>
      <div class="slider">
        <div class="top"><span>Memoria a donar</span><div class="big"><span id="slVal">0</span><small>GB</small></div></div>
        <input id="sl" type="range" min="2" max="8" step="0.5" value="4">
        <div class="ticks"><span id="slMin">2 GB</span><span id="slMax">8 GB</span></div>
      </div>
      <div class="btns"><button class="b-sec" id="btnRej">Rechazar</button><button class="b-pri" id="btnOk">Aceptar</button></div>
    </div>
  </div>

  <div class="sec hide" id="secAct">
    <div class="lbl">Tramo asignado <em id="actFrom"></em></div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:flex-end">
        <div><div style="font-size:11px;color:var(--mute);margin-bottom:6px">Capas</div><div class="big" id="actLayers">—</div></div>
        <div style="text-align:right"><div style="font-size:11px;color:var(--mute);margin-bottom:6px">Stage</div><div class="big" id="actStage">—</div></div>
      </div>
      <div class="slice" id="sliceViz"></div>
      <div class="row" style="margin-top:8px"><span>Descarga del tramo</span><b id="actProgTxt">0%</b></div>
      <div class="track"><div id="progBar" class="fill prog" style="width:0%"></div></div>
      <div class="row" style="margin-top:6px"><span>Memoria donada</span><b id="actMem">—</b></div>
      <div class="row"><span>Modelo</span><b id="actModel">—</b></div>
      <div class="row"><span>Pasos servidos</span><b id="actSteps">0</b></div>
      <div id="actErr" class="err hide"></div>
      <button class="b-red" id="btnRev">Soltar memoria (Revocar)</button>
    </div>
  </div>

  <div class="sec">
    <div class="lbl">Actividad</div>
    <div class="log" id="log">—</div>
  </div>
  <div class="foot"><span id="ver">split-lora</span><span>solo 127.0.0.1 · puerto __PORT__</span></div>
</div>
<div class="toast" id="toast"></div>

<script>
(function () {
  const $ = (id) => document.getElementById(id);
  const gb = (x) => (x === null || x === undefined) ? "—" : (Math.round(x * 10) / 10) + " GB";
  let leaseSeen = null, busy = false, S = null;

  function toast(msg) { const t = $("toast"); t.textContent = msg; t.classList.add("on"); setTimeout(() => t.classList.remove("on"), 2200); }
  async function post(path, body) {
    busy = true;
    try {
      const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) toast(j.detail || ("Error " + r.status)); return r.ok;
    } catch (e) { toast("Sin conexión con el agente"); return false; }
    finally { busy = false; tick(); }
  }
  function setSlider(v) { const s = $("sl"); s.value = v; const p = (v - s.min) / Math.max(0.0001, s.max - s.min) * 100; s.style.setProperty("--p", p + "%"); $("slVal").textContent = (+v).toFixed(1); }
  $("sl").addEventListener("input", (e) => setSlider(e.target.value));
  $("btnOk").onclick = () => S && S.lease.lease_id && post("/local/approve", { lease_id: S.lease.lease_id, granted_mem_gb: parseFloat($("sl").value) }).then(ok => ok && toast("Memoria donada: " + $("sl").value + " GB"));
  $("btnRej").onclick = () => S && S.lease.lease_id && post("/local/reject", { lease_id: S.lease.lease_id, reason: "rechazado desde el Gadget" }).then(ok => ok && toast("Pedido rechazado"));
  $("btnRev").onclick = () => S && S.lease.lease_id && post("/local/revoke", { lease_id: S.lease.lease_id }).then(ok => ok && toast("Memoria liberada"));

  function badge(info, lease) {
    const b = $("badge"), st = info.state;
    let cls = "idle", txt = "IDLE";
    if (st === "pending_approval") { cls = "pending"; txt = "INCOMING PULL REQUEST"; }
    else if (st === "approved") { cls = "ok"; txt = "APPROVED"; }
    else if (st === "fetching") { cls = "fetch"; txt = "FETCHING SLICE"; }
    else if (st === "ready") { cls = "serve"; txt = "SERVING STAGE " + (lease.stage ?? "?"); }
    else if (st === "training") { cls = "train"; txt = "TRAINING"; }
    else if (st === "error") { cls = "err"; txt = "ERROR"; }
    b.className = "badge " + cls; b.textContent = txt;
  }

  function render(s) {
    S = s; const info = s.info, ls = s.lease, L = info.lease || {};
    $("nodeName").textContent = info.name + " · " + info.backend.toUpperCase() + (info.auto_approve ? " · auto" : "");
    $("backend").textContent = info.backend + " · v" + info.version;
    $("ver").textContent = "split-lora " + info.version + " · up " + Math.round(info.uptime_s) + "s";
    $("hw").textContent = gb(info.hw_mem_gb); $("maxm").textContent = gb(info.max_mem_gb);
    const active = ["approved", "fetching", "ready"].includes(ls.status);
    const donated = active ? (ls.granted_mem_gb || 0) : 0;
    $("don").textContent = gb(donated);
    const hw = info.hw_mem_gb || info.max_mem_gb || 1;
    $("capBar").style.width = Math.min(100, info.max_mem_gb / hw * 100) + "%";
    $("donBar").style.width = Math.min(100, donated / hw * 100) + "%";
    $("donBar").classList.toggle("live", info.state === "training");
    $("donPct").textContent = Math.round(donated / hw * 100) + "%"; $("capPct").textContent = Math.round(info.max_mem_gb / hw * 100) + "%";
    $("hwTot").textContent = gb(info.hw_mem_gb);
    badge(info, ls);

    const pending = ls.status === "pending";
    $("secReq").classList.toggle("hide", !pending);
    $("secAct").classList.toggle("hide", !(active || ls.status === "error"));
    $("secIdle").classList.toggle("hide", pending || active || ls.status === "error");

    if (pending) {
      $("rqFrom").textContent = L.requester; $("rqModel").textContent = L.model + (L.toy ? " (toy)" : "");
      $("rqJob").textContent = L.job_type; $("rqMem").textContent = gb(L.requested_mem_gb);
      const pl = L.proposed_layers; $("rqLayers").textContent = Array.isArray(pl) ? pl.join(":") : (pl || "—");
      $("reqAge").textContent = Math.max(0, Math.round(Date.now() / 1000 - L.t_request)) + "s";
      const sl = $("sl"), lo = Math.min(2, info.max_mem_gb);
      sl.min = lo; sl.max = info.max_mem_gb; $("slMin").textContent = gb(lo); $("slMax").textContent = gb(info.max_mem_gb);
      if (leaseSeen !== ls.lease_id) { leaseSeen = ls.lease_id; setSlider(Math.max(lo, Math.min(L.requested_mem_gb || info.max_mem_gb, info.max_mem_gb))); }
      $("btnOk").disabled = $("btnRej").disabled = busy;
    }
    if (active || ls.status === "error") {
      const lay = ls.assigned_layers; $("actLayers").textContent = lay ? lay[0] + ":" + lay[1] : "—";
      $("actStage").textContent = ls.stage ?? "—";
      $("actFrom").textContent = L.requester ? "para " + L.requester : "";
      const p = Math.round((ls.fetch_progress || 0) * 100); $("progBar").style.width = p + "%"; $("actProgTxt").textContent = ls.status === "approved" ? "esperando corte" : p + "%";
      $("actMem").textContent = gb(ls.granted_mem_gb) + (L.est_peak_gb ? " · pico est. " + gb(L.est_peak_gb) : "");
      $("actModel").textContent = (L.model || "—") + (L.toy ? " (toy)" : "");
      $("actSteps").textContent = info.steps_served;
      const v = $("sliceViz"), n = (L.segment && L.segment.n_layers) || (lay ? Math.max(lay[1], 6) : 0);
      if (lay && n) { let h = ""; for (let i = 0; i < n; i++) h += '<i class="' + (i >= lay[0] && i < lay[1] ? ("on" + (ls.status === "ready" ? "" : " wait")) : "") + '"></i>'; v.innerHTML = h; } else v.innerHTML = "";
      const e = $("actErr"); e.classList.toggle("hide", !ls.error); e.textContent = ls.error || "";
      $("btnRev").textContent = ls.status === "error" ? "Liberar y volver a espera" : "Soltar memoria (Revocar)";
      $("btnRev").disabled = busy;
    }
    const ev = (s.events || []).slice().reverse().map(e => new Date(e.t * 1000).toLocaleTimeString() + "  " + e.msg + (e.granted_mem_gb ? " " + e.granted_mem_gb + " GB" : "") + (e.layers ? " " + e.layers : "") + (e.requester ? " · " + e.requester : ""));
    $("log").innerHTML = ev.length ? ev.map(x => x.replace(/&/g, "&amp;").replace(/</g, "&lt;")).join("<br>") : "—";
  }

  async function tick() {
    try { const r = await fetch("/local/state", { cache: "no-store" }); if (r.ok) render(await r.json()); }
    catch (e) { $("badge").className = "badge err"; $("badge").textContent = "OFFLINE"; }
  }
  tick(); setInterval(tick, 1000);
})();
</script>
</body>
</html>
"""


def render(port: int) -> str:
    return _HTML.replace("__PORT__", str(int(port)))
