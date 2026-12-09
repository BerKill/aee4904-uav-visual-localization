"""
Step 5: Build Self-Contained Interactive UAV Visual Localization Mission Replay App (HTML).

Exports a fast, offline, 60-FPS interactive HTML5 Canvas dashboard into:
    results/<region>/dashboard/
        index.html          (open directly in any browser — zero server needed!)
        mission_data.js     (all frame coordinates, errors, summaries, stress tests)
        assets/
            sat_map.jpg     (web-resolution real satellite map)
            drone/
                frame_0000.jpg ... (lightweight thumbnails of real onboard UAV frames)

Features:
  - Pan & zoom real satellite basemap with Ground Truth, Single-Frame, and
    History-Aware (Kalman Filter) flight trajectories
  - Live switching between DISK+LightGlue, SIFT, and ORB + Kalman Memory ON/OFF
  - Synchronized onboard UAV camera view + live zoomed satellite map patch
    centered on the estimated position
  - Play/Pause, 0.5x-4x speed, frame scrubber, Follow-UAV lock, error sparkline,
    and full Benchmark & Stress Test modal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.map_tiler import load_region, load_uav_rgb, split_sequence_samples


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>UAV Visual Localization — Mission Replay</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #22c55e;
    --red: #f43f5e;
    --amber: #f59e0b;
    --accent: #3b82f6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .badge {
    background: rgba(56, 189, 248, 0.15);
    color: var(--cyan);
    border: 1px solid rgba(56, 189, 248, 0.4);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
  }
  h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
  .subtitle { font-size: 11px; color: var(--muted); }

  .controls-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .seg-group {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
  }
  .seg-btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .seg-btn.active { background: var(--accent); color: #fff; }
  .seg-btn:hover:not(.active) { color: var(--text); }

  .toggle-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 5px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    color: var(--text);
    user-select: none;
  }
  .toggle-pill.on {
    border-color: rgba(34, 197, 94, 0.6);
    background: rgba(34, 197, 94, 0.14);
    color: #86efac;
  }
  .toggle-pill.off {
    border-color: rgba(244, 63, 94, 0.55);
    background: rgba(244, 63, 94, 0.12);
    color: #fda4af;
  }
  .btn-outline {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 5px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-outline:hover { border-color: var(--cyan); color: var(--cyan); }

  /* Main Layout */
  .main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 400px;
    min-height: 0;
  }
  @media (max-width: 1050px) {
    .main { grid-template-columns: 1fr 340px; }
  }

  /* Map Pane */
  .map-pane {
    position: relative;
    background: #060a14;
    overflow: hidden;
  }
  #mapCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #mapCanvas:active { cursor: grabbing; }

  .map-hud-tl {
    position: absolute;
    top: 12px;
    left: 12px;
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    pointer-events: auto;
  }
  .map-btn {
    background: rgba(15, 23, 42, 0.85);
    backdrop-filter: blur(6px);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .map-btn.active { border-color: var(--cyan); color: var(--cyan); }
  .map-legend {
    position: absolute;
    bottom: 12px;
    left: 12px;
    background: rgba(15, 23, 42, 0.86);
    backdrop-filter: blur(6px);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 11px;
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; color: var(--text); }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  /* Right Sidebar */
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 12px;
    gap: 10px;
    overflow-y: auto;
  }
  .section-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .cam-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .cam-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .cam-label {
    font-size: 10px;
    font-weight: 600;
    color: var(--muted);
    padding: 4px 8px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
  }
  .cam-box {
    width: 100%;
    aspect-ratio: 4 / 3;
    background: #020617;
    position: relative;
    overflow: hidden;
  }
  .cam-box img, .cam-box canvas {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
  }
  .kpi {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .kpi-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi-val { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 10px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }

  .coords-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 11px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
    display: grid;
    gap: 4px;
  }
  .coord-row { display: flex; justify-content: space-between; }

  .chart-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
  }
  #errorChart { width: 100%; height: 110px; display: block; }

  .summary-strip {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 11px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    text-align: center;
  }
  .summary-strip strong { display: block; font-size: 13px; color: var(--cyan); }

  /* Footer Playback Bar */
  footer {
    background: var(--panel);
    border-top: 1px solid var(--border);
    padding: 9px 18px;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .play-btn {
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    min-width: 78px;
  }
  .play-btn:hover { filter: brightness(1.1); }
  .step-btn {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    cursor: pointer;
  }
  #scrubber { flex: 1; accent-color: var(--cyan); cursor: pointer; }
  .frame-readout {
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    min-width: 115px;
    text-align: right;
  }
  select.speed-sel {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
  }

  /* Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.78);
    backdrop-filter: blur(4px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 50;
    padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    max-width: 820px;
    width: 100%;
    max-height: 85vh;
    overflow-y: auto;
    padding: 20px;
  }
  .modal-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-bottom: 16px;
  }
  th, td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  tr.highlight { background: rgba(34, 197, 94, 0.12); font-weight: 700; }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <div>
        <div style="display:flex;align-items:center;gap:8px;">
          <h1>GNSS-Denied UAV Visual Localization</h1>
          <span class="badge" id="regionBadge">REGION 03</span>
          <span class="badge" style="color:#86efac;border-color:rgba(34,197,94,0.4);background:rgba(34,197,94,0.12);">HEADING-FREE</span>
        </div>
        <div class="subtitle" id="regionSubtitle">Satellite–UAV Image Matching • Real Flight Mission Replay</div>
      </div>
    </div>

    <div class="controls-bar">
      <div class="seg-group" id="matcherGroup">
        <button class="seg-btn active" data-matcher="lightglue">DISK + LightGlue</button>
        <button class="seg-btn" data-matcher="sift">SIFT</button>
        <button class="seg-btn" data-matcher="orb">ORB</button>
      </div>

      <button class="toggle-pill on" id="kfToggle">
        <span class="dot" id="kfDot" style="background:var(--green)"></span>
        <span id="kfLabel">History Memory (Kalman): ON</span>
      </button>

      <button class="btn-outline" id="openModalBtn">Benchmarks &amp; Transfer Learning</button>
    </div>
  </header>

  <div class="main">
    <div class="map-pane">
      <canvas id="mapCanvas"></canvas>
      <div class="map-hud-tl">
        <button class="map-btn active" id="followBtn">Follow UAV: ON</button>
        <button class="map-btn active" id="ghostBtn">Show Single-Frame Ghost: ON</button>
        <button class="map-btn" id="resetViewBtn">Fit Flight Path</button>
        <button class="map-btn" id="zoomInBtn">+</button>
        <button class="map-btn" id="zoomOutBtn">−</button>
      </div>
      <div class="map-legend">
        <span class="leg-item"><span class="dot" style="background:var(--cyan)"></span>Ground Truth UAV</span>
        <span class="leg-item"><span class="dot" style="background:var(--green)"></span>Estimated (History KF)</span>
        <span class="leg-item"><span class="dot" style="background:var(--red)"></span>Single-Frame (No Memory)</span>
        <span class="leg-item"><span class="dot" style="background:var(--amber)"></span>Error Vector</span>
      </div>
    </div>

    <aside class="sidebar">
      <div>
        <div class="section-title">
          <span>Synchronized Visual Verification</span>
          <span id="frameName" style="color:var(--cyan)">—</span>
        </div>
        <div class="cam-grid">
          <div class="cam-card">
            <div class="cam-label"><span>Onboard UAV Camera</span><span>Unknown Yaw</span></div>
            <div class="cam-box"><img id="droneImg" alt="UAV Frame" /></div>
          </div>
          <div class="cam-card">
            <div class="cam-label"><span>Matched Satellite Patch</span><span id="patchScale">Est. Center</span></div>
            <div class="cam-box"><canvas id="satPatchCanvas" width="240" height="180"></canvas></div>
          </div>
        </div>
      </div>

      <div>
        <div class="section-title"><span>Live Frame Telemetry</span></div>
        <div class="kpi-grid">
          <div class="kpi">
            <div class="kpi-label">Position Error</div>
            <div class="kpi-val" id="kpiErr">— m</div>
            <div class="kpi-sub" id="kpiCompare">vs Single-Frame: —</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Feature Inliers</div>
            <div class="kpi-val" id="kpiInliers">—</div>
            <div class="kpi-sub" id="kpiStatus">Status: —</div>
          </div>
        </div>
      </div>

      <div class="coords-box">
        <div class="coord-row"><span style="color:var(--cyan)">TRUE GPS:</span><span id="trueCoords">—</span></div>
        <div class="coord-row"><span style="color:var(--green)">ESTIMATED:</span><span id="predCoords">—</span></div>
      </div>

      <div class="chart-card">
        <div class="section-title" style="margin-bottom:4px;">
          <span>Error Over Flight (meters)</span>
          <span style="font-size:10px;color:var(--muted)">Click chart to jump</span>
        </div>
        <canvas id="errorChart" width="360" height="110"></canvas>
      </div>

      <div>
        <div class="section-title"><span>Active Method Full-Flight Stats</span></div>
        <div class="summary-strip">
          <div><strong id="sumMed">—</strong>Median Err</div>
          <div><strong id="sumP90">—</strong>P90 Err</div>
          <div><strong id="sumAcc">—</strong>&lt; 25 m Acc</div>
        </div>
      </div>
    </aside>
  </div>

  <footer>
    <button class="play-btn" id="playBtn">▶ Play</button>
    <button class="step-btn" id="prevBtn">◀</button>
    <button class="step-btn" id="nextBtn">▶</button>
    <input type="range" id="scrubber" min="0" max="10" value="0" />
    <select class="speed-sel" id="speedSel">
      <option value="0.5">0.5×</option>
      <option value="1" selected>1×</option>
      <option value="2">2×</option>
      <option value="4">4×</option>
    </select>
    <div class="frame-readout" id="frameReadout">Frame 1 / 1</div>
  </footer>

  <!-- Benchmarks Modal -->
  <div class="modal-backdrop" id="modalBackdrop">
    <div class="modal">
      <div class="modal-head">
        <h2 style="font-size:16px;">Full Benchmark, Transfer Learning &amp; Stress Tests</h2>
        <button class="btn-outline" id="closeModalBtn">Close ✕</button>
      </div>
      <div class="section-title"><span>End-to-End Flight Localization Summary</span></div>
      <table id="benchTable">
        <thead>
          <tr><th>Matcher</th><th>Mode</th><th>Median Err</th><th>P90 Err</th><th>&lt;25 m</th><th>Match Rate</th></tr>
        </thead>
        <tbody></tbody>
      </table>

      <div class="section-title"><span>Stage 1 Transfer Learning (DINOv2-Small Coarse Retrieval)</span></div>
      <table id="tlTable">
        <thead>
          <tr><th>Stage</th><th>Val Recall@1</th><th>Val Recall@5</th><th>Coarse Median Err</th></tr>
        </thead>
        <tbody></tbody>
      </table>

      <div class="section-title"><span>Stress Tests (Success Rate under Degradations)</span></div>
      <table id="stressTable">
        <thead>
          <tr><th>Condition</th><th>SIFT</th><th>ORB</th><th>DISK + LightGlue</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

<script src="mission_data.js"></script>
<script>
(() => {
  const DATA = window.MISSION_DATA;
  const mapCanvas = document.getElementById('mapCanvas');
  const ctx = mapCanvas.getContext('2d');
  const patchCanvas = document.getElementById('satPatchCanvas');
  const pctx = patchCanvas.getContext('2d');
  const chartCanvas = document.getElementById('errorChart');
  const cctx = chartCanvas.getContext('2d');

  // State
  let matcher = DATA.available_matchers.includes('lightglue') ? 'lightglue' : DATA.available_matchers[0];
  let useKF = true;
  let followUAV = true;
  let showGhost = true;
  let frameIdx = 0;
  let playing = false;
  let speed = 1.0;
  let lastTick = 0;

  // Camera pan/zoom state (in satellite basemap pixel coords)
  let view = { cx: DATA.map_width / 2, cy: DATA.map_height / 2, zoom: 1.0 };
  let dragging = false, dragStart = null;

  // Load basemap image
  const satImg = new Image();
  satImg.src = DATA.sat_map_relpath;
  satImg.onload = () => { fitFlightPath(); render(); };

  // Header metadata
  document.getElementById('regionBadge').textContent = `REGION ${DATA.region_id}`;
  document.getElementById('regionSubtitle').textContent =
    `${DATA.region_name} • ${DATA.num_frames} Real Test Frames • ${DATA.num_tiles} Satellite Tiles`;

  const scrubber = document.getElementById('scrubber');
  scrubber.max = Math.max(0, DATA.num_frames - 1);

  function getTrack(m, kf) {
    const key = `${m}_${kf ? 'history_kf' : 'single_frame'}`;
    return DATA.tracks[key] || DATA.tracks[`${m}_single_frame`] || Object.values(DATA.tracks)[0];
  }

  function resizeCanvas() {
    const rect = mapCanvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    mapCanvas.width = Math.max(1, Math.floor(rect.width * dpr));
    mapCanvas.height = Math.max(1, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  }
  window.addEventListener('resize', resizeCanvas);

  function fitFlightPath() {
    const gt = DATA.gt_frames;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const f of gt) {
      minX = Math.min(minX, f.px); maxX = Math.max(maxX, f.px);
      minY = Math.min(minY, f.py); maxY = Math.max(maxY, f.py);
    }
    const rect = mapCanvas.parentElement.getBoundingClientRect();
    const pad = 160;
    const spanX = Math.max(200, (maxX - minX) + pad * 2);
    const spanY = Math.max(200, (maxY - minY) + pad * 2);
    view.cx = (minX + maxX) / 2;
    view.cy = (minY + maxY) / 2;
    view.zoom = Math.min(rect.width / spanX, rect.height / spanY) * 0.92;
  }

  function worldToScreen(wx, wy) {
    const rect = mapCanvas.parentElement.getBoundingClientRect();
    return [
      (wx - view.cx) * view.zoom + rect.width / 2,
      (wy - view.cy) * view.zoom + rect.height / 2
    ];
  }

  function drawMap() {
    const rect = mapCanvas.parentElement.getBoundingClientRect();
    const W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#060a14';
    ctx.fillRect(0, 0, W, H);

    const gt = DATA.gt_frames;
    const active = getTrack(matcher, useKF);
    const ghost = getTrack(matcher, false);
    const curGT = gt[frameIdx];
    const curPred = active.frames[frameIdx];

    if (followUAV && curGT) {
      view.cx += (curGT.px - view.cx) * 0.25;
      view.cy += (curGT.py - view.cy) * 0.25;
    }

    // Draw real satellite map
    if (satImg.complete && satImg.naturalWidth > 0) {
      const [sx0, sy0] = worldToScreen(0, 0);
      const sw = DATA.map_width * view.zoom;
      const sh = DATA.map_height * view.zoom;
      ctx.drawImage(satImg, sx0, sy0, sw, sh);
      // Slight dark vignette to make trajectories pop cleanly
      ctx.fillStyle = 'rgba(6, 10, 20, 0.20)';
      ctx.fillRect(0, 0, W, H);
    }

    // 1. Full Ground Truth Path (faint cyan)
    ctx.beginPath();
    gt.forEach((f, i) => {
      const [x, y] = worldToScreen(f.px, f.py);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 2;
    ctx.stroke();

    // 2. Ground Truth Path up to frameIdx (bright cyan)
    ctx.beginPath();
    for (let i = 0; i <= frameIdx; i++) {
      const [x, y] = worldToScreen(gt[i].px, gt[i].py);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 3;
    ctx.stroke();

    // 3. Optional Single-Frame Ghost Path (dashed red) when viewing History KF
    if (showGhost && useKF && ghost) {
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      for (let i = 0; i <= frameIdx; i++) {
        const [x, y] = worldToScreen(ghost.frames[i].px, ghost.frames[i].py);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = 'rgba(244, 63, 94, 0.60)';
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.restore();
    }

    // 4. Active Estimated Path up to frameIdx
    ctx.beginPath();
    for (let i = 0; i <= frameIdx; i++) {
      const [x, y] = worldToScreen(active.frames[i].px, active.frames[i].py);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = useKF ? '#22c55e' : '#f43f5e';
    ctx.lineWidth = 2.6;
    ctx.stroke();

    // 5. Live Markers at frameIdx
    const [gx, gy] = worldToScreen(curGT.px, curGT.py);
    const [px, py] = worldToScreen(curPred.px, curPred.py);

    // Kalman search radius ring (~150 m)
    if (useKF) {
      const radPx = (150.0 / DATA.basemap_gsd_m) * view.zoom;
      ctx.beginPath();
      ctx.arc(px, py, radPx, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(34, 197, 94, 0.08)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(34, 197, 94, 0.45)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Error vector line between True and Estimated
    ctx.beginPath();
    ctx.moveTo(gx, gy);
    ctx.lineTo(px, py);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Midpoint error pill
    const mx = (gx + px) / 2, my = (gy + py) / 2 - 12;
    const errText = `${curPred.err_m.toFixed(1)} m`;
    ctx.font = 'bold 11px Inter, sans-serif';
    const tw = ctx.measureText(errText).width + 12;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
    ctx.fillRect(mx - tw / 2, my - 10, tw, 18);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1;
    ctx.strokeRect(mx - tw / 2, my - 10, tw, 18);
    ctx.fillStyle = '#fde68a';
    ctx.textAlign = 'center';
    ctx.fillText(errText, mx, my + 3);

    // True UAV Dot (Cyan)
    ctx.beginPath();
    ctx.arc(gx, gy, 7, 0, Math.PI * 2);
    ctx.fillStyle = '#38bdf8';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Estimated Crosshair (Green or Red)
    const col = useKF ? '#22c55e' : '#f43f5e';
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.moveTo(px - 14, py); ctx.lineTo(px + 14, py);
    ctx.moveTo(px, py - 14); ctx.lineTo(px, py + 14);
    ctx.stroke();
  }

  function drawSatPatch() {
    const active = getTrack(matcher, useKF);
    const curPred = active.frames[frameIdx];
    const W = patchCanvas.width, H = patchCanvas.height;
    pctx.fillStyle = '#020617';
    pctx.fillRect(0, 0, W, H);
    if (!satImg.complete || satImg.naturalWidth === 0) return;

    // Crop ~480m x 360m window centered at predicted pixel
    const cropW = 480.0 / DATA.basemap_gsd_m;
    const cropH = cropW * (H / W);
    const sx = curPred.px - cropW / 2;
    const sy = curPred.py - cropH / 2;
    pctx.drawImage(satImg, sx, sy, cropW, cropH, 0, 0, W, H);

    // Center reticle
    pctx.strokeStyle = useKF ? '#22c55e' : '#f43f5e';
    pctx.lineWidth = 1.8;
    pctx.beginPath();
    pctx.arc(W / 2, H / 2, 10, 0, Math.PI * 2);
    pctx.moveTo(W / 2 - 16, H / 2); pctx.lineTo(W / 2 + 16, H / 2);
    pctx.moveTo(W / 2, H / 2 - 16); pctx.lineTo(W / 2, H / 2 + 16);
    pctx.stroke();
  }

  function drawErrorChart() {
    const active = getTrack(matcher, useKF);
    const ghost = getTrack(matcher, false);
    const W = chartCanvas.width, H = chartCanvas.height;
    cctx.clearRect(0, 0, W, H);

    const cap = 150.0; // cap y-axis at 150 m for crisp readability
    const padL = 28, padR = 6, padT = 8, padB = 14;
    const pw = W - padL - padR, ph = H - padT - padB;

    // Gridlines at 0, 50, 100, 150m
    cctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    cctx.fillStyle = '#64748b';
    cctx.font = '9px Inter, sans-serif';
    cctx.textAlign = 'right';
    for (const v of [0, 50, 100, 150]) {
      const y = padT + ph * (1 - v / cap);
      cctx.beginPath(); cctx.moveTo(padL, y); cctx.lineTo(W - padR, y); cctx.stroke();
      cctx.fillText(v === 150 ? '150+' : `${v}`, padL - 4, y + 3);
    }

    const plotLine = (frames, color, width) => {
      cctx.beginPath();
      frames.forEach((f, i) => {
        const x = padL + (i / Math.max(1, frames.length - 1)) * pw;
        const y = padT + ph * (1 - Math.min(f.err_m, cap) / cap);
        if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
      });
      cctx.strokeStyle = color;
      cctx.lineWidth = width;
      cctx.stroke();
    };

    if (useKF && ghost) plotLine(ghost.frames, 'rgba(244, 63, 94, 0.40)', 1.2);
    plotLine(active.frames, useKF ? '#22c55e' : '#f43f5e', 1.8);

    // Current frame vertical cursor
    const cx = padL + (frameIdx / Math.max(1, DATA.num_frames - 1)) * pw;
    cctx.strokeStyle = '#38bdf8';
    cctx.lineWidth = 1.5;
    cctx.beginPath(); cctx.moveTo(cx, padT); cctx.lineTo(cx, H - padB); cctx.stroke();
  }

  function updateSidebar() {
    const gt = DATA.gt_frames[frameIdx];
    const active = getTrack(matcher, useKF);
    const single = getTrack(matcher, false);
    const cur = active.frames[frameIdx];
    const curSF = single.frames[frameIdx];

    document.getElementById('frameName').textContent = gt.filename;
    document.getElementById('droneImg').src = gt.thumb_relpath;
    document.getElementById('kpiErr').textContent = `${cur.err_m.toFixed(1)} m`;
    document.getElementById('kpiErr').style.color = cur.err_m < 25 ? '#22c55e' : (cur.err_m < 60 ? '#f59e0b' : '#f43f5e');
    document.getElementById('kpiCompare').textContent = `Single-Frame: ${curSF.err_m.toFixed(1)} m`;
    document.getElementById('kpiInliers').textContent = `${cur.inliers}`;
    document.getElementById('kpiStatus').textContent = cur.kf_accepted
      ? (cur.fine_ok ? 'Match + KF Accepted' : 'KF Initialized')
      : (cur.fine_ok ? 'Outlier Rejected (KF Coast)' : 'No Match (KF Coast)');

    document.getElementById('trueCoords').textContent = `${gt.lat.toFixed(6)}, ${gt.lon.toFixed(6)}`;
    document.getElementById('predCoords').textContent = `${cur.lat.toFixed(6)}, ${cur.lon.toFixed(6)}`;

    document.getElementById('sumMed').textContent = `${active.summary.median_err_m.toFixed(1)} m`;
    document.getElementById('sumP90').textContent = `${active.summary.p90_err_m.toFixed(1)} m`;
    document.getElementById('sumAcc').textContent = `${(active.summary.acc_under_25m * 100).toFixed(1)}%`;

    scrubber.value = frameIdx;
    document.getElementById('frameReadout').textContent = `Frame ${frameIdx + 1} / ${DATA.num_frames}`;
  }

  function render() {
    drawMap();
    drawSatPatch();
    drawErrorChart();
    updateSidebar();
  }

  // Controls wiring
  document.querySelectorAll('#matcherGroup .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#matcherGroup .seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      matcher = btn.dataset.matcher;
      render();
    });
  });

  const kfToggle = document.getElementById('kfToggle');
  kfToggle.addEventListener('click', () => {
    useKF = !useKF;
    kfToggle.className = `toggle-pill ${useKF ? 'on' : 'off'}`;
    document.getElementById('kfDot').style.background = useKF ? 'var(--green)' : 'var(--red)';
    document.getElementById('kfLabel').textContent = `History Memory (Kalman): ${useKF ? 'ON' : 'OFF'}`;
    render();
  });

  const followBtn = document.getElementById('followBtn');
  followBtn.addEventListener('click', () => {
    followUAV = !followUAV;
    followBtn.classList.toggle('active', followUAV);
    followBtn.textContent = `Follow UAV: ${followUAV ? 'ON' : 'OFF'}`;
    render();
  });

  const ghostBtn = document.getElementById('ghostBtn');
  ghostBtn.addEventListener('click', () => {
    showGhost = !showGhost;
    ghostBtn.classList.toggle('active', showGhost);
    ghostBtn.textContent = `Show Single-Frame Ghost: ${showGhost ? 'ON' : 'OFF'}`;
    render();
  });

  document.getElementById('resetViewBtn').addEventListener('click', () => {
    followUAV = false;
    followBtn.classList.remove('active');
    followBtn.textContent = 'Follow UAV: OFF';
    fitFlightPath();
    render();
  });
  document.getElementById('zoomInBtn').addEventListener('click', () => { view.zoom *= 1.3; render(); });
  document.getElementById('zoomOutBtn').addEventListener('click', () => { view.zoom /= 1.3; render(); });

  // Pan & Zoom on Map Canvas
  mapCanvas.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    view.zoom = Math.max(0.2, Math.min(10, view.zoom * factor));
    render();
  }, { passive: false });

  mapCanvas.addEventListener('mousedown', e => {
    dragging = true;
    followUAV = false;
    followBtn.classList.remove('active');
    followBtn.textContent = 'Follow UAV: OFF';
    dragStart = { x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy };
  });
  window.addEventListener('mousemove', e => {
    if (!dragging || !dragStart) return;
    view.cx = dragStart.cx - (e.clientX - dragStart.x) / view.zoom;
    view.cy = dragStart.cy - (e.clientY - dragStart.y) / view.zoom;
    render();
  });
  window.addEventListener('mouseup', () => { dragging = false; });

  // Click error chart to jump to frame
  chartCanvas.addEventListener('click', e => {
    const r = chartCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - r.left - 28) / (r.width - 34)));
    frameIdx = Math.round(frac * (DATA.num_frames - 1));
    render();
  });

  // Playback
  const playBtn = document.getElementById('playBtn');
  playBtn.addEventListener('click', () => {
    playing = !playing;
    playBtn.textContent = playing ? '⏸ Pause' : '▶ Play';
  });
  document.getElementById('prevBtn').addEventListener('click', () => {
    frameIdx = Math.max(0, frameIdx - 1); render();
  });
  document.getElementById('nextBtn').addEventListener('click', () => {
    frameIdx = Math.min(DATA.num_frames - 1, frameIdx + 1); render();
  });
  scrubber.addEventListener('input', e => { frameIdx = Number(e.target.value); render(); });
  document.getElementById('speedSel').addEventListener('change', e => { speed = Number(e.target.value); });

  function loop(ts) {
    if (playing) {
      const interval = 450 / speed;
      if (ts - lastTick >= interval) {
        lastTick = ts;
        frameIdx = (frameIdx + 1) % DATA.num_frames;
        render();
      }
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  // Populate Benchmarks Modal
  const benchBody = document.querySelector('#benchTable tbody');
  for (const [k, track] of Object.entries(DATA.tracks)) {
    const tr = document.createElement('tr');
    if (k === 'lightglue_history_kf') tr.className = 'highlight';
    const s = track.summary;
    tr.innerHTML = `<td>${track.matcher.toUpperCase()}</td><td>${track.mode === 'history_kf' ? 'History Kalman Filter' : 'Single-Frame'}</td>` +
      `<td>${s.median_err_m.toFixed(1)} m</td><td>${s.p90_err_m.toFixed(1)} m</td>` +
      `<td>${(s.acc_under_25m * 100).toFixed(1)}%</td><td>${(s.fine_match_rate * 100).toFixed(1)}%</td>`;
    benchBody.appendChild(tr);
  }

  const tlBody = document.querySelector('#tlTable tbody');
  if (DATA.retrieval_history) {
    const zs = DATA.retrieval_history.zero_shot;
    const eps = DATA.retrieval_history.epochs || [];
    const best = eps.length ? eps.reduce((a, b) => (b['recall@5'] > a['recall@5'] ? b : a), eps[0]) : zs;
    [
      ['Zero-Shot Pretrained', zs],
      ['Transfer-Learned (Best)', best]
    ].forEach(([label, m], idx) => {
      const tr = document.createElement('tr');
      if (idx === 1) tr.className = 'highlight';
      tr.innerHTML = `<td>${label}</td><td>${(m['recall@1']*100).toFixed(1)}%</td>` +
        `<td>${(m['recall@5']*100).toFixed(1)}%</td><td>${m.coarse_median_err_m.toFixed(1)} m</td>`;
      tlBody.appendChild(tr);
    });
  }

  const stBody = document.querySelector('#stressTable tbody');
  if (DATA.stress_tests) {
    const keys = [
      ['Clean (0°)', 'rotation_deg', 0],
      ['Rotation 180°', 'rotation_deg', 180],
      ['Heavy Haze (0.5)', 'haze', 0.5],
      ['Dark Dusk (0.6×)', 'brightness', 0.6],
      ['Motion Blur (k=9)', 'blur_kernel', 9]
    ];
    for (const [label, axis, val] of keys) {
      const pick = m => {
        const arr = DATA.stress_tests[m]?.[axis] || [];
        const hit = arr.find(x => Math.abs(x.value - val) < 1e-4);
        return hit ? `${(hit.success_rate * 100).toFixed(0)}%` : '—';
      };
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${label}</td><td>${pick('sift')}</td><td>${pick('orb')}</td><td><strong>${pick('lightglue')}</strong></td>`;
      stBody.appendChild(tr);
    }
  }

  const modal = document.getElementById('modalBackdrop');
  document.getElementById('openModalBtn').addEventListener('click', () => modal.classList.add('open'));
  document.getElementById('closeModalBtn').addEventListener('click', () => modal.classList.remove('open'));
  modal.addEventListener('click', e => { if (e.target === modal) modal.classList.remove('open'); });

  resizeCanvas();
})();
</script>
</body>
</html>
"""


def build_dashboard(
    dataset_root: Path,
    region_id: str,
    results_dir: Path,
    retrieval_history_path: Path | None,
    cfg: dict,
    basemap_max_side: int = 2400,
    thumb_max_side: int = 360,
) -> Path:
    dash_dir = results_dir / "dashboard"
    drone_assets = dash_dir / "assets" / "drone"
    drone_assets.mkdir(parents=True, exist_ok=True)

    # 1. Load RegionMap & chronological test split
    rmap, samples = load_region(
        dataset_root,
        region_id,
        tile_size_px=cfg["data"]["tile_size_px"],
        tile_stride_px=cfg["data"]["tile_stride_px"],
        sat_max_side_px=cfg["data"].get("sat_max_side_px", 9000),
    )
    _, _, test_samples = split_sequence_samples(
        samples,
        val_fraction=cfg["data"]["val_fraction"],
        test_fraction=cfg["data"]["test_fraction"],
    )

    # 2. Export crisp web-resolution satellite basemap
    sh, sw = rmap.sat_image_rgb.shape[:2]
    scale = min(1.0, basemap_max_side / float(max(sh, sw)))
    bw, bh = int(round(sw * scale)), int(round(sh * scale))
    sat_web = cv2.resize(rmap.sat_image_rgb, (bw, bh), interpolation=cv2.INTER_AREA)
    cv2.imwrite(
        str(dash_dir / "assets" / "sat_map.jpg"),
        cv2.cvtColor(sat_web, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )
    basemap_gsd_m = rmap.geo_ref.gsd_m / scale

    def latlon_to_basemap_px(lat: float, lon: float):
        col, row = rmap.geo_ref.latlon_to_pixel(lat, lon)
        return round(col * scale, 2), round(row * scale, 2)

    # 3. Export lightweight thumbnails for all test drone frames
    gt_frames = []
    for i, s in enumerate(test_samples):
        thumb_name = f"frame_{i:04d}.jpg"
        thumb_path = drone_assets / thumb_name
        if not thumb_path.exists():
            uav_rgb = load_uav_rgb(s.image_path, max_side=thumb_max_side)
            cv2.imwrite(
                str(thumb_path),
                cv2.cvtColor(uav_rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )
        px, py = latlon_to_basemap_px(s.lat, s.lon)
        gt_frames.append(
            {
                "idx": i,
                "filename": s.image_path.name,
                "lat": s.lat,
                "lon": s.lon,
                "px": px,
                "py": py,
                "thumb_relpath": f"assets/drone/{thumb_name}",
            }
        )

    # 4. Load evaluation CSVs for all available (matcher, mode) pairs
    summary_path = results_dir / "evaluation_summary.json"
    all_summaries = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    tracks: Dict[str, dict] = {}
    available_matchers: List[str] = []
    for mname in ("lightglue", "sift", "orb"):
        found_any = False
        for mode in ("single_frame", "history_kf"):
            csv_path = results_dir / f"eval_{region_id}_{mname}_{mode}.csv"
            if not csv_path.exists():
                continue
            found_any = True
            df = pd.read_csv(csv_path)
            frames_out = []
            for _, r in df.iterrows():
                px, py = latlon_to_basemap_px(float(r["pred_lat"]), float(r["pred_lon"]))
                frames_out.append(
                    {
                        "lat": float(r["pred_lat"]),
                        "lon": float(r["pred_lon"]),
                        "px": px,
                        "py": py,
                        "err_m": round(float(r["error_m"]), 2),
                        "fine_ok": bool(r["fine_match_ok"]),
                        "inliers": int(r["num_inliers"]),
                        "kf_accepted": bool(r["kf_accepted"]),
                    }
                )
            key = f"{mname}_{mode}"
            sum_key = f"{region_id}_{mname}_{mode}"
            tracks[key] = {
                "matcher": mname,
                "mode": mode,
                "summary": all_summaries.get(sum_key, {}),
                "frames": frames_out,
            }
        if found_any:
            available_matchers.append(mname)

    retrieval_hist = (
        json.loads(retrieval_history_path.read_text())
        if retrieval_history_path and retrieval_history_path.exists()
        else None
    )
    stress_path = results_dir / "stress_test_results.json"
    stress_data = json.loads(stress_path.read_text()) if stress_path.exists() else None

    if tracks:
        min_len = min(len(t["frames"]) for t in tracks.values())
        gt_frames = gt_frames[:min_len]
        for t in tracks.values():
            t["frames"] = t["frames"][:min_len]

    payload = {
        "region_id": region_id,
        "region_name": "Taizhou-1 (UAV-VisLoc)" if region_id == "03" else f"UAV-VisLoc Region {region_id}",
        "num_frames": len(gt_frames),
        "num_tiles": len(rmap.tiles),
        "map_width": bw,
        "map_height": bh,
        "basemap_gsd_m": round(float(basemap_gsd_m), 4),
        "sat_map_relpath": "assets/sat_map.jpg",
        "available_matchers": available_matchers,
        "gt_frames": gt_frames,
        "tracks": tracks,
        "retrieval_history": retrieval_hist,
        "stress_tests": stress_data,
    }

    (dash_dir / "mission_data.js").write_text(
        "window.MISSION_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    index_path = dash_dir / "index.html"
    index_path.write_text(HTML_TEMPLATE, encoding="utf-8")
    print(f"[DONE] Interactive Mission Replay App built at: {index_path}")
    print(f"       Open directly in your browser (double-click index.html) — works 100% offline!")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Interactive UAV Localization Mission Replay HTML App.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default="data/UAV-VisLoc")
    parser.add_argument("--region", type=str, default="03")
    parser.add_argument("--results-dir", type=str, default="results/region03")
    parser.add_argument("--retrieval-history", type=str, default="runs/region03_dinov2/history.json")
    args = parser.parse_args()

    with open(ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)

    ds_root = Path(args.dataset_root)
    if not ds_root.is_absolute():
        ds_root = ROOT / ds_root
    res_dir = Path(args.results_dir)
    if not res_dir.is_absolute():
        res_dir = ROOT / res_dir
    hist_path = Path(args.retrieval_history)
    if not hist_path.is_absolute():
        hist_path = ROOT / hist_path

    build_dashboard(ds_root, args.region, res_dir, hist_path, cfg)


if __name__ == "__main__":
    main()
