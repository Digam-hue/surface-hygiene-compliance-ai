const state = {
  zones: [],
  videos: [],
  currentZoneId: null,
  ws: null,
  calibrating: false,
  roiPoints: [],
};

const el = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json();
}

async function init() {
  await Promise.all([loadVideos(), loadZones(), loadSessions()]);
  bindEvents();
}

async function loadVideos() {
  const data = await api("/api/videos");
  state.videos = data.videos || [];
  const sel = el("cfgSource");
  sel.innerHTML = "";
  for (const v of state.videos) {
    const opt = document.createElement("option");
    opt.value = v.value;
    opt.textContent = v.label;
    sel.appendChild(opt);
  }
}

async function loadZones() {
  const data = await api("/api/zones");
  state.zones = data.zones || [];
  const sel = el("zoneSelect");
  sel.innerHTML = "";
  for (const z of state.zones) {
    const opt = document.createElement("option");
    opt.value = z.id;
    opt.textContent = `${z.name} (${z.running ? "LIVE" : "Idle"})`;
    sel.appendChild(opt);
  }
  if (state.zones.length > 0) {
    const targetId = state.currentZoneId && state.zones.some((z) => z.id === state.currentZoneId)
      ? state.currentZoneId
      : state.zones[0].id;
    selectZone(targetId);
  }
}

function getCurrentZone() {
  return state.zones.find((z) => z.id === state.currentZoneId);
}

function selectZone(zoneId) {
  state.currentZoneId = Number(zoneId);
  el("zoneSelect").value = String(state.currentZoneId);
  const zone = getCurrentZone();
  if (!zone) return;

  el("cfgName").value = zone.name;
  el("cfgSource").value = zone.source;
  el("cfgFlowThresh").value = zone.flow_thresh;
  el("cfgReversals").value = zone.reversal_min;
  el("cfgStrokeLen").value = zone.x_range_min;
  el("cfgDirtyTimeout").value = zone.dirty_timeout;
  el("cfgTargetCov").value = zone.target_coverage;
  el("kpiTarget").textContent = `Target: ${zone.target_coverage}%`;

  updateStreamViews(zone);
  connectTelemetry(zone.id);
}

function updateStreamViews(zone) {
  const camImg = el("liveStreamImg");
  const heatImg = el("heatmapImg");
  const placeholder = el("heatmapPlaceholder");

  el("btnStart").disabled = zone.running;
  el("btnStop").disabled = !zone.running;

  if (zone.running) {
    camImg.src = `/api/stream/${zone.id}?t=${Date.now()}`;
    heatImg.src = `/api/heatmap/${zone.id}?t=${Date.now()}`;
    heatImg.classList.remove("hidden");
    placeholder.classList.add("hidden");
  } else {
    camImg.src = `/api/zones/${zone.id}/preview.jpg?t=${Date.now()}`;
    heatImg.src = "";
    heatImg.classList.add("hidden");
    placeholder.classList.remove("hidden");
  }
}

function connectTelemetry(zoneId) {
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry/${zoneId}`);
  ws.onmessage = (evt) => {
    const t = JSON.parse(evt.data);
    renderTelemetry(t);
  };
  state.ws = ws;
}

function renderTelemetry(t) {
  const cov = Number(t.coverage_pct || 0);
  el("kpiCoverage").textContent = `${cov.toFixed(1)}%`;
  el("coverageBar").style.width = `${Math.min(100, cov)}%`;
  el("kpiPeak").textContent = `Peak Coverage: ${Number(t.peak_coverage_pct || 0).toFixed(1)}%`;
  el("kpiWipes").textContent = String(t.wipe_events || 0);
  el("kpiReversals").textContent = `Reversals: ${t.direction_reversals || 0}`;
  el("kpiFlow").textContent = `Avg Flow: ${Number(t.avg_flow_mag || 0).toFixed(2)} px/f`;
  el("kpiFps").textContent = Number(t.fps || 0).toFixed(1);
  el("kpiExpired").textContent = `Expired cells: ${t.expired_cells || 0}`;

  const status = (t.compliance_status || "IDLE").toUpperCase();
  const badge = el("kpiStatusBadge");
  badge.textContent = status.replace("_", " ");
  badge.className = `badge badge-${status.toLowerCase()}`;
}

async function loadSessions() {
  const data = await api("/api/sessions?limit=25");
  const tbody = el("sessionsBody");
  tbody.innerHTML = "";
  for (const s of data.sessions || []) {
    const tr = document.createElement("tr");
    const statusCls = `badge-${(s.status || "idle").toLowerCase()}`;
    tr.innerHTML = `
      <td>#${s.id}</td>
      <td>${s.zone_name}</td>
      <td>${Number(s.duration_sec || 0).toFixed(1)}s</td>
      <td>${Number(s.peak_coverage_pct || 0).toFixed(1)}%</td>
      <td>${Number(s.target_coverage || 0).toFixed(0)}%</td>
      <td>${s.wipe_events || 0}</td>
      <td><span class="badge ${statusCls}">${s.status}</span></td>
      <td>
        <a class="link" href="/api/sessions/${s.id}/report.csv" target="_blank">CSV</a>
        ${s.map_path ? `<a class="link" href="/api/sessions/${s.id}/map.png" target="_blank">Map PNG</a>` : ""}
      </td>
    `;
    tbody.appendChild(tr);
  }
}

function drawRoiCanvas() {
  const canvas = el("roiCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (state.roiPoints.length === 0) return;
  ctx.strokeStyle = "#06b6d4";
  ctx.lineWidth = 2;
  ctx.beginPath();
  state.roiPoints.forEach(([x, y], idx) => {
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (state.roiPoints.length === 4) ctx.closePath();
  ctx.stroke();

  const labels = ["TL", "TR", "BR", "BL"];
  state.roiPoints.forEach(([x, y], idx) => {
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = "12px sans-serif";
    ctx.fillText(labels[idx] || String(idx + 1), x + 8, y - 6);
  });
}

function bindEvents() {
  el("zoneSelect").addEventListener("change", (e) => selectZone(e.target.value));

  el("btnStart").addEventListener("click", async () => {
    if (!state.currentZoneId) return;
    await api(`/api/zones/${state.currentZoneId}/start`, { method: "POST" });
    await loadZones();
    await loadSessions();
  });

  el("btnStop").addEventListener("click", async () => {
    if (!state.currentZoneId) return;
    await api(`/api/zones/${state.currentZoneId}/stop`, { method: "POST" });
    await loadZones();
    await loadSessions();
  });

  el("btnReset").addEventListener("click", async () => {
    if (!state.currentZoneId) return;
    await api(`/api/zones/${state.currentZoneId}/reset`, { method: "POST" });
  });

  el("btnRefreshSessions").addEventListener("click", loadSessions);

  el("zoneConfigForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentZoneId) return;
    await api(`/api/zones/${state.currentZoneId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: el("cfgName").value,
        source: el("cfgSource").value,
        flow_thresh: Number(el("cfgFlowThresh").value),
        reversal_min: Number(el("cfgReversals").value),
        x_range_min: Number(el("cfgStrokeLen").value),
        dirty_timeout: Number(el("cfgDirtyTimeout").value),
        target_coverage: Number(el("cfgTargetCov").value),
      }),
    });
    await loadZones();
  });

  el("btnNewZone").addEventListener("click", async () => {
    const name = prompt("Enter new surface zone name:", "Sanitizing Station C");
    if (!name) return;
    const res = await api("/api/zones", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, source: state.videos[0]?.value || "cleaning.mp4" }),
    });
    state.currentZoneId = res.zone.id;
    await loadZones();
  });

  el("videoUploadInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await api("/api/upload", { method: "POST", body: fd });
    await loadVideos();
    el("cfgSource").value = res.source;
    alert(`Uploaded ${res.filename}. Click "Save Settings" to assign it to this zone.`);
  });

  // 4-point ROI calibration
  el("btnCalibrate").addEventListener("click", () => {
    state.calibrating = true;
    state.roiPoints = [];
    el("roiCanvas").classList.remove("hidden");
    el("btnSaveRoi").classList.remove("hidden");
    el("btnCancelRoi").classList.remove("hidden");
    el("roiHint").textContent = "Click 4 corners: Top-Left → Top-Right → Bottom-Right → Bottom-Left";
    drawRoiCanvas();
  });

  el("roiCanvas").addEventListener("click", (e) => {
    if (!state.calibrating || state.roiPoints.length >= 4) return;
    const rect = e.target.getBoundingClientRect();
    const x = Math.round(((e.clientX - rect.left) / rect.width) * 640);
    const y = Math.round(((e.clientY - rect.top) / rect.height) * 480);
    state.roiPoints.push([x, y]);
    drawRoiCanvas();
  });

  el("btnCancelRoi").addEventListener("click", () => {
    state.calibrating = false;
    el("roiCanvas").classList.add("hidden");
    el("btnSaveRoi").classList.add("hidden");
    el("btnCancelRoi").classList.add("hidden");
    el("roiHint").textContent = 'Click "Calibrate 4-Point ROI" to set surface corners';
  });

  el("btnSaveRoi").addEventListener("click", async () => {
    if (state.roiPoints.length !== 4) {
      alert("Please click all 4 corners first.");
      return;
    }
    await api(`/api/zones/${state.currentZoneId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ roi_points: state.roiPoints }),
    });
    el("btnCancelRoi").click();
    await loadZones();
  });
}

window.addEventListener("DOMContentLoaded", init);
