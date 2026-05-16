"""
Manual Clicks Web App
=====================
Annotate per-object positive/negative point clicks from scratch, replacing GSAM
as the source of ``start_clicks.json``.

For each ``demo_*`` directory under ``--data_dir``, the app samples 5 frames
uniformly from ``demo_*/rgb`` and lets the user pick one to annotate. The user
adds positive (green) and negative (red) points per object on the chosen frame.
Each object requires exactly 2 positive points; optionally a 3rd negative
point can be added (SAM2 ``run_sam_video.py`` accepts 2 or 3 points).

Output JSON shape (consumed by SAM2 without ``--use_box_prompt``):

    {
      "demo_2": {
        "start_frame": 712,
        "0": [[x1, y1], [x2, y2]]               # 2 positive
      },
      "demo_3": {
        "start_frame": 0,
        "0": [[x1, y1], [x2, y2], [x3, y3]]     # 2 positive + 1 negative
      }
    }

Usage:
    python manual_clicks_app.py \\
        --data_dir /path/to/il_frames_padded \\
        --output_clicks_json /path/to/il_frames_padded/start_clicks.json \\
        --mapping_json /path/to/mapping.json \\
        --port 7860
"""

import argparse
import glob
import io
import json
import os
import re
import threading

import numpy as np
import torch
from PIL import Image

from flask import Flask, jsonify, request, send_file, render_template_string
from flask_cors import CORS

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ---------------------------------------------------------------------------
# Frame discovery
# ---------------------------------------------------------------------------

NUM_SAMPLED_FRAMES = 10


def _frame_num(path):
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def list_rgb_frames(demo_dir):
    rgb_dir = os.path.join(demo_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        return []
    files = []
    for ext in ("png", "jpg", "jpeg"):
        files.extend(glob.glob(os.path.join(rgb_dir, f"*.{ext}")))
    files.sort(key=_frame_num)
    return files


def sample_uniform(files, n):
    if not files:
        return []
    if len(files) <= n:
        return [_frame_num(f) for f in files]
    idxs = [round(i * (len(files) - 1) / (n - 1)) for i in range(n)]
    return [_frame_num(files[i]) for i in idxs]


def _load_skip_demos(data_dir):
    """Read per-dataset skip_demos.json from the processed dataset dir
    (parent of `il_frames_padded`). Returns a set of demo names to hide
    from the click app."""
    skip_path = os.path.join(os.path.dirname(os.path.abspath(data_dir)),
                             "skip_demos.json")
    if not os.path.exists(skip_path):
        return set()
    try:
        with open(skip_path) as f:
            return set(json.load(f).get("skip", []))
    except Exception as e:
        print(f"[skip_demos] failed to read {skip_path}: {e}")
        return set()


def discover_demos(data_dir):
    skip = _load_skip_demos(data_dir)
    if skip:
        print(f"[skip_demos] hiding from click app: {sorted(skip)}")
    out = []
    for entry in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, entry)
        if not os.path.isdir(full) or not entry.startswith("demo_"):
            continue
        if entry in skip:
            continue
        files = list_rgb_frames(full)
        if not files:
            continue
        out.append((entry, sample_uniform(files, NUM_SAMPLED_FRAMES)))
    out.sort(key=lambda x: (
        int(x[0].split("_")[-1]) if x[0].split("_")[-1].isdigit() else x[0]
    ))
    return out


def find_frame(demo_id, frame_num):
    demo_dir = os.path.join(DATA_DIR, demo_id)
    s = f"{frame_num:06d}"
    for ext in ("png", "jpg", "jpeg"):
        p = os.path.join(demo_dir, "rgb", f"{s}.{ext}")
        if os.path.exists(p):
            return p
    for f in list_rgb_frames(demo_dir):
        if _frame_num(f) == frame_num:
            return f
    return None


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Manual Clicks</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Segoe UI', sans-serif;
  background: #1a1a2e; color: #e0e0e0;
  display: flex; height: 100vh; overflow: hidden;
}

#demo-panel {
  width: 190px; min-width: 150px; background: #16213e;
  border-right: 1px solid #0f3460; display: flex; flex-direction: column;
}
#demo-panel h3 {
  padding: 11px 12px; font-size: 12px; text-transform: uppercase;
  letter-spacing: 1px; color: #a0aec0; border-bottom: 1px solid #0f3460;
  flex-shrink: 0;
}
#demo-list { overflow-y: auto; flex: 1; }
.demo-item {
  padding: 9px 14px; cursor: pointer; font-size: 13px;
  border-left: 3px solid transparent; transition: background 0.15s;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  display: flex; justify-content: space-between; align-items: center;
}
.demo-item:hover { background: #0f3460; }
.demo-item.active { background: #0f3460; border-left-color: #e94560; color: #fff; font-weight: 600; }
.demo-item .check { font-size: 11px; color: #68d391; opacity: 0.85; }

#canvas-area {
  flex: 1; background: #0d0d0d; overflow: hidden; position: relative;
  display: flex; flex-direction: column;
}
#canvas-toolbar {
  flex-shrink: 0; display: flex; align-items: center; gap: 8px;
  padding: 5px 10px; background: #111122; border-bottom: 1px solid #0f3460;
  font-size: 12px; color: #a0aec0; user-select: none;
}
#canvas-toolbar button {
  padding: 2px 9px; border: 1px solid #2d3748; border-radius: 4px;
  background: #1a1a2e; color: #a0aec0; cursor: pointer; font-size: 12px;
}
#canvas-toolbar button:hover { background: #0f3460; color: #fff; }
.click-mode-btn.active-pos { background: #276749 !important; color: #fff !important; border-color: #38a169 !important; }
.click-mode-btn.active-neg { background: #742a2a !important; color: #fff !important; border-color: #e94560 !important; }
#zoom-label { min-width: 44px; text-align: center; font-variant-numeric: tabular-nums; }
#frame-strip {
  flex-shrink: 0; display: flex; gap: 6px; align-items: center;
  padding: 6px 10px; background: #111122; border-bottom: 1px solid #0f3460;
  overflow-x: auto;
}
#frame-strip .strip-label {
  font-size: 11px; color: #a0aec0; text-transform: uppercase;
  letter-spacing: 1px; margin-right: 4px;
}
.frame-thumb {
  position: relative; cursor: pointer; border: 2px solid transparent;
  border-radius: 4px; overflow: hidden; flex-shrink: 0; background: #0d0d0d;
}
.frame-thumb img { display: block; height: 64px; width: auto; max-width: 96px; object-fit: cover; }
.frame-thumb .frame-no {
  position: absolute; bottom: 0; left: 0; right: 0;
  background: rgba(0,0,0,0.7); color: #e0e0e0;
  font-size: 10px; text-align: center; padding: 1px 0;
  font-variant-numeric: tabular-nums;
}
.frame-thumb.selected { border-color: #e94560; }
.frame-thumb:hover { border-color: #63b3ed; }
#canvas-viewport { flex: 1; overflow: hidden; position: relative; cursor: default; }
#canvas-wrap { position: absolute; display: inline-block; transform-origin: 0 0; }
#base-img { display: block; }
#mask-overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }
#gsam-overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }
#overlay-canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }
#predict-spinner {
  position: absolute; top: 8px; right: 8px; padding: 3px 9px;
  background: rgba(0,0,0,0.6); color: #fff; border-radius: 12px;
  font-size: 11px; display: none;
}
#hint-banner {
  position: absolute; top: 8px; left: 50%; transform: translateX(-50%);
  background: rgba(233,69,96,0.9); color: #fff; padding: 4px 14px;
  border-radius: 20px; font-size: 12px; pointer-events: none; white-space: nowrap;
}

#right-panel {
  width: 400px; min-width: 300px; background: #16213e;
  border-left: 1px solid #0f3460; display: flex; flex-direction: column;
}
#right-panel > h3 {
  padding: 11px 14px; font-size: 12px; text-transform: uppercase;
  letter-spacing: 1px; color: #a0aec0; border-bottom: 1px solid #0f3460; flex-shrink: 0;
}
#obj-list { flex: 1; overflow-y: auto; padding: 10px; }

.obj-card {
  background: #0f3460; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px;
  border: 2px solid transparent; cursor: pointer; transition: border-color 0.15s;
  border-left-width: 5px;
}
.obj-card.selected { border-color: #e94560; border-left-color: inherit; }
.card-top {
  display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px;
}
.obj-id { font-size: 12px; color: #a0aec0; font-weight: 600; }
.frame-tag { font-size: 11px; color: #6ee7b7; font-family: ui-monospace, monospace; background: #1a1a2e; padding: 1px 6px; border-radius: 3px; margin-left: 6px; }
.del-btn {
  background: none; border: none; color: #e94560; cursor: pointer;
  font-size: 17px; line-height: 1; padding: 0 3px;
}
.del-btn:hover { color: #ff6b6b; }

.label-select {
  width: 100%; background: #1a1a2e; border: 1px solid #2d3748; border-radius: 5px;
  color: #e0e0e0; font-size: 13px; padding: 5px 7px; outline: none; cursor: pointer;
  margin-bottom: 4px; appearance: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%23a0aec0' d='M6 8L1 3h10z'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: right 8px center; padding-right: 26px;
}
.label-select:focus { border-color: #e94560; }
.label-select option { background: #1a1a2e; }
.label-custom {
  width: 100%; background: #1a1a2e; border: 1px solid #e94560; border-radius: 5px;
  color: #e0e0e0; font-size: 13px; padding: 5px 7px; outline: none; margin-bottom: 4px;
  display: none;
}
.label-custom:focus { border-color: #63b3ed; }

.locked-label {
  font-size: 13px; font-weight: 600; padding: 5px 7px;
  background: #1a1a2e; border-radius: 5px; margin-bottom: 4px;
  letter-spacing: 0.2px;
}

.points-list { margin-top: 6px; }
.point-row {
  display: flex; align-items: center; gap: 8px;
  padding: 4px 6px; background: #1a1a2e; border-radius: 5px; margin-bottom: 4px;
  font-size: 11px; font-variant-numeric: tabular-nums;
}
.point-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.point-dot.pos { background: #38a169; box-shadow: 0 0 0 1px #fff; }
.point-dot.neg { background: #e94560; box-shadow: 0 0 0 1px #fff; }
.point-coord { flex: 1; color: #a0aec0; }
.point-row .del-btn { font-size: 14px; }

.summary { font-size: 11px; color: #a0aec0; margin-top: 4px; }
.summary .ok  { color: #68d391; }
.summary .err { color: #fc8181; }

#bottom-bar {
  padding: 10px 12px; border-top: 1px solid #0f3460; display: flex; gap: 7px; flex-direction: column;
  flex-shrink: 0;
}
button.action-btn {
  width: 100%; padding: 9px; border: none; border-radius: 6px; font-size: 13px; cursor: pointer;
  font-weight: 600; transition: opacity 0.15s;
}
button.action-btn:hover { opacity: 0.85; }
#add-obj-btn { background: #0f3460; color: #63b3ed; border: 1px solid #63b3ed; }
#save-btn { background: #38a169; color: #fff; }
#save-btn:disabled { background: #2d3748; color: #718096; cursor: not-allowed; opacity: 1; }
#quit-btn { background: #2d3748; color: #e2e8f0; border: 1px solid #4a5568; }
#quit-btn:hover { background: #4a5568; }

#status-msg {
  font-size: 11px; padding: 6px 10px; border-radius: 5px; display: none; text-align: center;
}
#status-msg.ok  { background: #276749; color: #9ae6b4; }
#status-msg.err { background: #742a2a; color: #feb2b2; }

.modal-overlay {
  display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.65);
  align-items: center; justify-content: center; z-index: 200;
}
.modal-overlay.show { display: flex; }
.modal-box {
  background: #16213e; border: 1px solid #2d3748; border-radius: 12px;
  padding: 26px; width: 380px; display: flex; flex-direction: column; gap: 14px;
}
.modal-box h4 { color: #e2e8f0; font-size: 16px; }
.modal-box p  { color: #a0aec0; font-size: 13px; line-height: 1.5; }
.modal-input, .modal-select {
  background: #0d0d0d; border: 1px solid #2d3748; border-radius: 6px;
  color: #e0e0e0; font-size: 14px; padding: 9px 11px; outline: none; width: 100%;
}
.modal-select { appearance: none; cursor: pointer;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%23a0aec0' d='M6 8L1 3h10z'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: right 10px center; padding-right: 28px;
}
.modal-select option { background: #1a1a2e; }
.modal-btns { display: flex; gap: 8px; }
.modal-btns button {
  flex: 1; padding: 9px; border: none; border-radius: 7px; font-size: 13px;
  font-weight: 600; cursor: pointer; transition: opacity 0.15s;
}
.modal-btns button:hover { opacity: 0.85; }
.btn-confirm { background: #e94560; color: #fff; }
.btn-cancel  { background: #2d3748; color: #a0aec0; }
</style>
</head>
<body>

<div id="demo-panel">
  <h3>Demos</h3>
  <div id="demo-list"></div>
</div>

<div id="canvas-area">
  <div id="canvas-toolbar">
    <button onclick="resetView()">Reset view</button>
    <span id="zoom-label">100%</span>
    <button onclick="adjustZoom(1.2)">+</button>
    <button onclick="adjustZoom(0.83)">−</button>
    <span style="margin-left:12px; color:#4a5568;">Click-mode:</span>
    <button id="mode-pos-btn" class="click-mode-btn active-pos" onclick="setClickMode(1)">+ Positive</button>
    <button id="mode-neg-btn" class="click-mode-btn" onclick="setClickMode(0)">− Negative</button>
    <span style="margin-left:8px; color:#4a5568;">Shift-click flips · Alt+drag pans · Scroll zooms</span>
  </div>
  <div id="frame-strip">
    <span class="strip-label">Frame</span>
  </div>
  <div id="canvas-viewport">
    <div id="canvas-wrap">
      <img id="base-img" src="" alt="" />
      <img id="gsam-overlay" alt="" />
      <img id="mask-overlay" alt="" />
      <canvas id="overlay-canvas"></canvas>
    </div>
    <div id="hint-banner">Click an object on the right, then click in the image to add points</div>
    <div id="predict-spinner">SAM running…</div>
  </div>
</div>

<div id="right-panel">
  <h3>Objects</h3>
  <div id="obj-list"></div>
  <div id="bottom-bar">
    <button class="action-btn" id="add-obj-btn" onclick="openLabelDialog()">+ Add Object</button>
    <button class="action-btn" id="save-btn" onclick="saveAll()">Save</button>
    <button class="action-btn" id="quit-btn" onclick="openQuitDialog()">Save &amp; Quit</button>
    <div id="status-msg"></div>
  </div>
</div>

<div id="label-dialog-overlay" class="modal-overlay">
  <div class="modal-box">
    <h4>Add object</h4>
    <select id="dlg-select" class="modal-select" onchange="onDlgSelectChange()">
      <option value="" disabled selected>— select label —</option>
    </select>
    <input id="dlg-custom" class="modal-input" type="text"
           placeholder="Type custom label…" style="display:none" />
    <div class="modal-btns">
      <button class="btn-cancel"  onclick="cancelLabelDialog()">Cancel</button>
      <button class="btn-confirm" onclick="confirmLabelDialog()">Add</button>
    </div>
  </div>
</div>

<div id="quit-dialog-overlay" class="modal-overlay">
  <div class="modal-box">
    <h4>Save &amp; Quit</h4>
    <p>Edits will be saved to <code id="quit-path"></code>.</p>
    <p id="quit-warn" style="color:#fc8181; display:none;"></p>
    <div class="modal-btns">
      <button class="btn-cancel"  onclick="closeQuitDialog()">Cancel</button>
      <button class="btn-confirm" id="quit-confirm-btn" onclick="confirmQuit()">Save &amp; Quit</button>
    </div>
    <div id="quit-status" style="font-size:12px; color:#a0aec0; display:none;"></div>
  </div>
</div>

<script>
const PALETTE = [
  '#e94560','#63b3ed','#68d391','#f6e05e','#ed8936',
  '#9f7aea','#f687b3','#4fd1c5','#fc8181','#76e4f7',
  '#fbd38d','#b794f4','#81e6d9','#feb2b2','#90cdf4',
];
const HIT_RADIUS = 8;          // canvas-px hit radius for picking points

// state[demoId] = { sampled_frames:[int], objects:[{id,label,label_idx,component_name,start_frame:int,points:[{x,y,label}]}] }
// (legacy: demo-level selected_frame replaced by per-object start_frame; UI picks frame for the active row)
let state         = {};
let reverseMapping = {};
let labelToId      = {};
let knownLabels   = [];
let outputPath    = "";
let lockedObjects = false;
let componentList = [];   // [{idx, label_idx, label_name, component_name, display_label}]

let currentDemo    = null;
let selectedObjIdx = null;
let imgNaturalW = 0, imgNaturalH = 0;

let zoom = 1, panX = 0, panY = 0;
let panning = false; let panStartMouse = null, panStartXY = null;

let clickMode = 1;             // 1 = positive, 0 = negative

// dragging an existing point
let dragPoint = null;          // { objIdx, ptIdx }

let gsamBboxes = {};           // {demo_id: {obj_id_str: [x1,y1,x2,y2]}}
let gsamMaskGen = 0;

fetch('/api/state').then(r => r.json()).then(data => {
  state          = data.state;
  reverseMapping = data.reverse_mapping || {};
  labelToId      = data.label_to_id || {};
  knownLabels    = Array.from(new Set(Object.values(reverseMapping)));
  knownLabels.sort();
  outputPath     = data.output_path || "";
  lockedObjects  = !!data.locked_objects;
  componentList  = data.component_list || [];
  gsamBboxes     = data.gsam_bboxes || {};
  if (lockedObjects) {
    document.getElementById('add-obj-btn').style.display = 'none';
    document.getElementById('hint-banner').textContent =
      'Pick a component on the right, then click in the image to add points';
  }
  document.getElementById('quit-path').textContent = outputPath;
  renderDemoList(data.demo_ids);
  if (data.demo_ids.length > 0) selectDemo(data.demo_ids[0]);
});

function renderDemoList(ids) {
  document.getElementById('demo-list').innerHTML = ids.map(id => {
    const has = demoIsValid(id);
    return `<div class="demo-item" id="di-${CSS.escape(id)}" onclick="selectDemo('${escHtml(id)}')">
              <span>${escHtml(id)}</span>
              <span class="check">${has ? '✓' : ''}</span>
            </div>`;
  }).join('');
}

function demoIsValid(id) {
  const d = state[id]; if (!d || !d.objects || d.objects.length === 0) return false;
  if (lockedObjects) {
    // Locked mode pre-populates every component, but the user is allowed to
    // leave specific components un-clicked for a demo (SAM2 just skips them).
    // A demo is "complete" once at least one component has positive points.
    return d.objects.some(o => objIsValid(o));
  }
  return d.objects.every(o => objIsValid(o));
}

function objIsValid(o) {
  if (!o.points) return false;
  const pos = o.points.filter(p => p.label === 1).length;
  return pos >= 1;
}

function refreshDemoCheck(id) {
  const el = document.getElementById(`di-${CSS.escape(id)}`);
  if (!el) return;
  const check = el.querySelector('.check');
  if (check) check.textContent = demoIsValid(id) ? '✓' : '';
}

// Helper: which frame should the canvas + frame strip be showing?
// Uses the active object's start_frame; falls back to the first sampled frame.
function activeFrame() {
  const demo = state[currentDemo];
  if (!demo) return 0;
  if (selectedObjIdx !== null && demo.objects[selectedObjIdx]) {
    const sf = demo.objects[selectedObjIdx].start_frame;
    if (Number.isInteger(sf)) return sf;
  }
  return (demo.sampled_frames && demo.sampled_frames[0]) || 0;
}

function selectDemo(demoId) {
  if (currentDemo) {
    const prev = document.getElementById(`di-${CSS.escape(currentDemo)}`);
    if (prev) prev.classList.remove('active');
  }
  currentDemo    = demoId;
  selectedObjIdx = null;
  const el = document.getElementById(`di-${CSS.escape(demoId)}`);
  if (el) el.classList.add('active');
  if (!state[demoId]) {
    state[demoId] = { sampled_frames: [0], objects: [] };
  }
  // Auto-select first object if any exist so frame strip shows that object's frame.
  if (state[demoId].objects && state[demoId].objects.length > 0) {
    selectedObjIdx = 0;
  }
  loadCurrentFrame();
  renderFrameStrip();
  renderObjList();
}

function loadCurrentFrame() {
  const fn = activeFrame();
  const img = document.getElementById('base-img');
  img.onload = () => {
    imgNaturalW = img.naturalWidth;
    imgNaturalH = img.naturalHeight;
    img.width  = imgNaturalW;
    img.height = imgNaturalH;
    canvas.width  = imgNaturalW;
    canvas.height = imgNaturalH;
    const m = document.getElementById('mask-overlay');
    m.style.display = 'none';
    m.width = imgNaturalW; m.height = imgNaturalH;
    const g = document.getElementById('gsam-overlay');
    g.style.display = 'none';
    g.width = imgNaturalW; g.height = imgNaturalH;
    resetView();
    schedulePredict();
    loadGsamMask();
  };
  img.src = `/api/image/${encodeURIComponent(currentDemo)}/${fn}?t=${Date.now()}`;
}

function loadGsamMask() {
  // Render the SAM2 mask derived from the GSAM bbox, if any, as a faded
  // yellow overlay underneath the user-edit mask. Only shows on frame 0
  // (GSAM's seed frame); hidden otherwise so it doesn't mislead.
  const g = document.getElementById('gsam-overlay');
  g.style.display = 'none';
  if (!currentDemo || activeFrame() !== 0) return;
  const objId = (selectedObjIdx !== null && state[currentDemo]
                 && state[currentDemo].objects[selectedObjIdx])
                ? state[currentDemo].objects[selectedObjIdx].id
                : '0';
  if (!gsamBboxes[currentDemo] || !gsamBboxes[currentDemo][objId]) return;
  const gen = ++gsamMaskGen;
  const url = `/api/gsam_mask/${encodeURIComponent(currentDemo)}/${encodeURIComponent(objId)}?t=${Date.now()}`;
  const tmp = new Image();
  tmp.onload = () => {
    if (gen !== gsamMaskGen) return;
    g.src = tmp.src;
    g.style.display = 'block';
  };
  tmp.onerror = () => { /* no GSAM mask for this demo/obj */ };
  tmp.src = url;
}

// ---- SAM2 interactive predict ----
let predictTimer = null;
let predictGen   = 0;     // request generation counter (drop stale responses)

function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(runPredict, 120);
}

function runPredict() {
  const m = document.getElementById('mask-overlay');
  const sp = document.getElementById('predict-spinner');
  if (!currentDemo || selectedObjIdx === null) { m.style.display = 'none'; return; }
  const demo = state[currentDemo];
  const obj  = demo.objects[selectedObjIdx];
  if (!obj || !obj.points || obj.points.length === 0) { m.style.display = 'none'; return; }
  const points = obj.points.map(p => [p.x, p.y]);
  const labels = obj.points.map(p => p.label);
  const color  = PALETTE[Math.abs(parseInt(obj.id) || 0) % PALETTE.length];
  const gen = ++predictGen;
  sp.style.display = 'block';
  fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      demo_id: currentDemo,
      frame:   activeFrame(),
      points, labels, color,
    }),
  }).then(r => {
    if (gen !== predictGen) throw new Error('stale');
    if (!r.ok) return r.json().then(j => { throw new Error(j.error || r.statusText); });
    return r.blob();
  }).then(blob => {
    if (gen !== predictGen) return;
    const url = URL.createObjectURL(blob);
    m.onload = () => URL.revokeObjectURL(url);
    m.src = url;
    m.style.display = 'block';
    sp.style.display = 'none';
  }).catch(err => {
    if (gen === predictGen) sp.style.display = 'none';
    if (err.message !== 'stale') console.warn('predict failed:', err.message);
  });
}

function renderFrameStrip() {
  const strip = document.getElementById('frame-strip');
  if (!currentDemo || !state[currentDemo]) {
    strip.innerHTML = '<span class="strip-label">Frame</span>'; return;
  }
  const demo = state[currentDemo];
  const cur  = activeFrame();
  let label = 'Frame';
  if (selectedObjIdx !== null && demo.objects[selectedObjIdx]) {
    const o = demo.objects[selectedObjIdx];
    label = `Frame (${o.label || o.id})`;
  } else {
    label = 'Frame (select an object)';
  }
  let html = `<span class="strip-label">${label}</span>`;
  for (const fn of demo.sampled_frames) {
    const sel = fn === cur ? ' selected' : '';
    html += `<div class="frame-thumb${sel}" onclick="selectFrame(${fn})">
               <img src="/api/image/${encodeURIComponent(currentDemo)}/${fn}" alt="" />
               <div class="frame-no">${String(fn).padStart(6,'0')}</div>
             </div>`;
  }
  strip.innerHTML = html;
}

// Picking a frame now sets the ACTIVE object's start_frame. Other objects'
// frames are unchanged. If no object is active, no-op (UI prompts the user).
function selectFrame(fn) {
  if (!currentDemo) return;
  const demo = state[currentDemo];
  if (selectedObjIdx === null || !demo.objects[selectedObjIdx]) {
    showStatus('Select an object row first, then pick its start frame', 'err');
    return;
  }
  const obj = demo.objects[selectedObjIdx];
  if (obj.start_frame === fn) return;
  if ((obj.points || []).length > 0) {
    if (!confirm(`Switch ${obj.label || obj.id} to frame ${fn}? Its existing clicks will be cleared.`)) return;
    obj.points = [];
  }
  obj.start_frame = fn;
  loadCurrentFrame();
  renderFrameStrip();
  renderObjList();
  refreshDemoCheck(currentDemo);
}

const viewport = document.getElementById('canvas-viewport');
const canvas   = document.getElementById('overlay-canvas');
const ctx      = canvas.getContext('2d');

function updateTransform() {
  const wrap = document.getElementById('canvas-wrap');
  wrap.style.transform = `translate(${panX}px,${panY}px) scale(${zoom})`;
  document.getElementById('zoom-label').textContent = `${Math.round(zoom * 100)}%`;
}

function resetView() {
  if (!imgNaturalW) return;
  const vr = viewport.getBoundingClientRect();
  const fitZoom = Math.min(vr.width / imgNaturalW, vr.height / imgNaturalH, 1);
  zoom = fitZoom;
  panX = (vr.width  - imgNaturalW * zoom) / 2;
  panY = (vr.height - imgNaturalH * zoom) / 2;
  updateTransform(); renderCanvas();
}

function adjustZoom(factor) {
  const vr = viewport.getBoundingClientRect();
  const cx = vr.width / 2, cy = vr.height / 2;
  const newZoom = Math.max(0.1, Math.min(10, zoom * factor));
  panX = cx - (cx - panX) * (newZoom / zoom);
  panY = cy - (cy - panY) * (newZoom / zoom);
  zoom = newZoom; updateTransform(); renderCanvas();
}

function getCanvasPos(e) {
  const rect = canvas.getBoundingClientRect();
  return [(e.clientX - rect.left) / zoom, (e.clientY - rect.top) / zoom];
}

function setClickMode(m) {
  clickMode = m;
  document.getElementById('mode-pos-btn').classList.toggle('active-pos', m === 1);
  document.getElementById('mode-neg-btn').classList.toggle('active-neg', m === 0);
}

function renderCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!currentDemo || !state[currentDemo]) return;
  // Draw the original GSAM bbox(es) for this demo as a dashed yellow rectangle.
  // The frame check matches the GSAM seed frame (0) so we don't mislead on
  // other frames.
  if (activeFrame() === 0 && gsamBboxes[currentDemo]) {
    ctx.save();
    ctx.strokeStyle = '#ffd700';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 4]);
    Object.values(gsamBboxes[currentDemo]).forEach(b => {
      ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    });
    ctx.restore();
  }
  const objs = state[currentDemo].objects;
  objs.forEach((obj, oi) => {
    const color = PALETTE[Math.abs(parseInt(obj.id) || 0) % PALETTE.length];
    const isSelObj = oi === selectedObjIdx;
    (obj.points || []).forEach((pt) => {
      const r = isSelObj ? 9 : 7;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? '#38a169' : '#e94560';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = isSelObj ? '#ffffff' : '#000000';
      ctx.stroke();
      // Object id badge above point
      ctx.font = 'bold 14px Segoe UI, sans-serif';
      const txt = String(obj.id);
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = color;
      ctx.fillRect(pt.x - tw/2 - 4, pt.y - r - 18, tw + 8, 14);
      ctx.fillStyle = '#000';
      ctx.fillText(txt, pt.x - tw/2, pt.y - r - 6);
    });
  });
}

function pickPoint(cx, cy) {
  if (!currentDemo) return null;
  const objs = state[currentDemo].objects;
  const r = Math.max(HIT_RADIUS, HIT_RADIUS / zoom);
  for (let oi = objs.length - 1; oi >= 0; oi--) {
    const pts = objs[oi].points || [];
    for (let pi = pts.length - 1; pi >= 0; pi--) {
      if (Math.hypot(pts[pi].x - cx, pts[pi].y - cy) <= r) return { objIdx: oi, ptIdx: pi };
    }
  }
  return null;
}

viewport.addEventListener('wheel', e => {
  e.preventDefault();
  const factor  = e.deltaY > 0 ? 0.87 : 1.15;
  const newZoom = Math.max(0.1, Math.min(10, zoom * factor));
  const rect    = canvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) / zoom;
  const cy = (e.clientY - rect.top)  / zoom;
  panX += cx * (zoom - newZoom);
  panY += cy * (zoom - newZoom);
  zoom = newZoom;
  updateTransform(); renderCanvas();
}, { passive: false });

canvas.addEventListener('contextmenu', e => e.preventDefault());

canvas.addEventListener('mousedown', e => {
  // Pan: middle button or Alt+left
  if (e.button === 1 || (e.button === 0 && e.altKey)) {
    panning = true;
    panStartMouse = { x: e.clientX, y: e.clientY };
    panStartXY = { x: panX, y: panY };
    canvas.style.cursor = 'grabbing';
    e.preventDefault(); return;
  }
  if (e.button !== 0 && e.button !== 2) return;

  const [cx, cy] = getCanvasPos(e);
  const hit = pickPoint(cx, cy);

  // Right-click on a point deletes it
  if (e.button === 2) {
    if (hit) {
      state[currentDemo].objects[hit.objIdx].points.splice(hit.ptIdx, 1);
      renderCanvas(); renderObjList(); refreshDemoCheck(currentDemo);
      if (hit.objIdx === selectedObjIdx) schedulePredict();
    }
    return;
  }

  // Left-click on existing point: start drag (and select that object)
  if (hit) {
    selectedObjIdx = hit.objIdx;
    dragPoint = { ...hit };
    renderObjList(); renderCanvas();
    return;
  }

  // Need a selected object to add a click
  if (selectedObjIdx === null || !state[currentDemo].objects[selectedObjIdx]) {
    showStatus('Select an object on the right (or click "+ Add Object") before clicking', 'err');
    return;
  }
  const lbl = e.shiftKey ? (1 - clickMode) : clickMode;
  const obj = state[currentDemo].objects[selectedObjIdx];
  obj.points = obj.points || [];
  obj.points.push({ x: cx, y: cy, label: lbl });
  renderCanvas(); renderObjList(); refreshDemoCheck(currentDemo);
  schedulePredict();
});

canvas.addEventListener('mousemove', e => {
  if (panning) {
    panX = panStartXY.x + (e.clientX - panStartMouse.x);
    panY = panStartXY.y + (e.clientY - panStartMouse.y);
    updateTransform(); return;
  }
  const [cx, cy] = getCanvasPos(e);
  if (dragPoint) {
    const obj = state[currentDemo].objects[dragPoint.objIdx];
    if (obj && obj.points[dragPoint.ptIdx]) {
      obj.points[dragPoint.ptIdx].x = cx;
      obj.points[dragPoint.ptIdx].y = cy;
      renderCanvas();
    }
    return;
  }
  // cursor
  if (pickPoint(cx, cy)) canvas.style.cursor = 'move';
  else canvas.style.cursor = (selectedObjIdx === null) ? 'default' : 'crosshair';
});

canvas.addEventListener('mouseup', e => {
  if (panning) { panning = false; canvas.style.cursor = 'default'; return; }
  if (dragPoint) {
    dragPoint = null;
    renderObjList();
    schedulePredict();
  }
});
canvas.addEventListener('mouseleave', () => {
  if (dragPoint) { dragPoint = null; renderObjList(); }
});

function colorForObj(obj) {
  // Locked mode: components of the same parent label share a color so
  // hybrid groupings are visually obvious. Free mode: color by obj.id as
  // before (one color per object).
  const key = lockedObjects && obj.label_idx !== undefined
    ? obj.label_idx
    : (parseInt(obj.id) || 0);
  return PALETTE[Math.abs(key) % PALETTE.length];
}

function renderObjList() {
  const el = document.getElementById('obj-list');
  if (!currentDemo || !state[currentDemo]) { el.innerHTML = ''; return; }
  const objs = state[currentDemo].objects;
  el.innerHTML = objs.map((obj, i) => {
    const color = colorForObj(obj);
    const isSel = i === selectedObjIdx;
    const pts = obj.points || [];
    const pos = pts.filter(p => p.label === 1).length;
    const neg = pts.filter(p => p.label === 0).length;
    const okPos = pos >= 1;
    const summary = `<span class="${okPos?'ok':'err'}">${pos} pos</span> · <span>${neg} neg</span>`;

    if (lockedObjects) {
      return `
        <div class="obj-card${isSel?' selected':''}" id="oc-${i}" onclick="selectObj(${i})"
             style="border-left-color:${color}">
          <div class="card-top">
            <span class="obj-id">ID ${obj.id}</span>
            <span class="frame-tag" title="start_frame">f=${Number.isInteger(obj.start_frame) ? obj.start_frame : '?'}</span>
          </div>
          <div class="locked-label" style="color:${color}">${escHtml(obj.label || '')}</div>
          <div class="points-list">
            ${pts.map((p, pi) => `
              <div class="point-row">
                <span class="point-dot ${p.label===1?'pos':'neg'}"></span>
                <span class="point-coord">${p.label===1?'+':'−'} (${p.x.toFixed(1)}, ${p.y.toFixed(1)})</span>
                <button class="del-btn" onclick="deletePoint(event,${i},${pi})" title="Delete point">&#x2715;</button>
              </div>`).join('')}
          </div>
          <div class="summary">${summary}</div>
        </div>`;
    }

    const isOther = obj.label && !knownLabels.includes(obj.label);
    return `
      <div class="obj-card${isSel?' selected':''}" id="oc-${i}" onclick="selectObj(${i})"
           style="border-left-color:${color}">
        <div class="card-top">
          <span class="obj-id">ID ${obj.id}</span>
          <span class="frame-tag" title="start_frame">f=${Number.isInteger(obj.start_frame) ? obj.start_frame : '?'}</span>
          <button class="del-btn" onclick="deleteObj(event,${i})" title="Delete object">&#x2715;</button>
        </div>
        <select class="label-select" id="ls-${i}"
                onchange="updateLabelSelect(${i},this.value)"
                onclick="event.stopPropagation()">
          <option value="" disabled ${!obj.label?'selected':''}>— select —</option>
          ${buildLabelOptions(obj.label, isOther)}
          <option value="__other__"${isOther?' selected':''}>Other…</option>
        </select>
        <input class="label-custom" id="lc-${i}" type="text"
               style="${isOther?'display:block':'display:none'}"
               value="${isOther ? escHtml(obj.label) : ''}"
               placeholder="Custom label…"
               oninput="updateLabelCustom(${i},this.value)"
               onblur="finishCustomLabel(${i})"
               onclick="event.stopPropagation()" />
        <div class="points-list">
          ${pts.map((p, pi) => `
            <div class="point-row">
              <span class="point-dot ${p.label===1?'pos':'neg'}"></span>
              <span class="point-coord">${p.label===1?'+':'−'} (${p.x.toFixed(1)}, ${p.y.toFixed(1)})</span>
              <button class="del-btn" onclick="deletePoint(event,${i},${pi})" title="Delete point">&#x2715;</button>
            </div>`).join('')}
        </div>
        <div class="summary">${summary}</div>
      </div>`;
  }).join('');
  refreshDemoCheck(currentDemo);
}

function buildLabelOptions(currentLabel, isOther) {
  return knownLabels.map(l =>
    `<option value="${escHtml(l)}"${(!isOther && l===currentLabel)?' selected':''}>${escHtml(l)}</option>`
  ).join('');
}

function selectObj(i) {
  selectedObjIdx = i;
  // Switching active object swaps the canvas + frame strip to its start_frame.
  loadCurrentFrame();
  renderFrameStrip();
  renderObjList();
  renderCanvas();
  const card = document.getElementById(`oc-${i}`);
  if (card) card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  schedulePredict();
}

function deleteObj(event, i) {
  event.stopPropagation();
  state[currentDemo].objects.splice(i, 1);
  if (selectedObjIdx === i) selectedObjIdx = null;
  else if (selectedObjIdx !== null && selectedObjIdx > i) selectedObjIdx--;
  renderObjList(); renderCanvas();
  schedulePredict();
}

function deletePoint(event, oi, pi) {
  event.stopPropagation();
  state[currentDemo].objects[oi].points.splice(pi, 1);
  renderObjList(); renderCanvas(); refreshDemoCheck(currentDemo);
  if (oi === selectedObjIdx) schedulePredict();
}

function applyIdForLabel(box, label) {
  if (labelToId[label] !== undefined) box.id = String(labelToId[label]);
}

function updateLabelSelect(i, val) {
  const customEl = document.getElementById(`lc-${i}`);
  if (val === '__other__') { if (customEl) { customEl.style.display = 'block'; customEl.focus(); } return; }
  if (customEl) customEl.style.display = 'none';
  const obj = state[currentDemo].objects[i];
  obj.label = val; applyIdForLabel(obj, val);
  renderObjList(); renderCanvas();
}
function updateLabelCustom(i, val) {
  const obj = state[currentDemo].objects[i];
  obj.label = val; applyIdForLabel(obj, val);
  renderCanvas();
}
function finishCustomLabel(i) {
  const v = state[currentDemo]?.objects[i]?.label;
  if (v && !knownLabels.includes(v)) { knownLabels.push(v); knownLabels.sort(); }
}

function openLabelDialog() {
  const sel = document.getElementById('dlg-select');
  const cust = document.getElementById('dlg-custom');
  sel.innerHTML =
    `<option value="" disabled selected>— select label —</option>` +
    knownLabels.map(l => `<option value="${escHtml(l)}">${escHtml(l)}</option>`).join('') +
    `<option value="__other__">Other…</option>`;
  cust.style.display = 'none'; cust.value = '';
  document.getElementById('label-dialog-overlay').classList.add('show');
  sel.focus();
}
function onDlgSelectChange() {
  const sel  = document.getElementById('dlg-select');
  const cust = document.getElementById('dlg-custom');
  if (sel.value === '__other__') { cust.style.display = 'block'; cust.focus(); }
  else cust.style.display = 'none';
}
document.getElementById('dlg-custom').addEventListener('keydown', e => {
  if (e.key === 'Enter') confirmLabelDialog();
  if (e.key === 'Escape') cancelLabelDialog();
});
function cancelLabelDialog() {
  document.getElementById('label-dialog-overlay').classList.remove('show');
}
function confirmLabelDialog() {
  const selEl  = document.getElementById('dlg-select');
  const custEl = document.getElementById('dlg-custom');
  let label = selEl.value === '__other__' ? custEl.value.trim() : selEl.value;
  if (!label) label = '';
  document.getElementById('label-dialog-overlay').classList.remove('show');

  if (label && !knownLabels.includes(label)) { knownLabels.push(label); knownLabels.sort(); }

  let newId;
  if (label && labelToId[label] !== undefined) newId = String(labelToId[label]);
  else {
    const used = (state[currentDemo]?.objects || []).map(o => parseInt(o.id)).filter(n => !isNaN(n));
    let n = 0; while (used.includes(n)) n++;
    newId = String(n);
  }
  if (!state[currentDemo]) state[currentDemo] = { sampled_frames: [0], objects: [] };
  const initSf = (state[currentDemo].sampled_frames && state[currentDemo].sampled_frames[0]) || 0;
  state[currentDemo].objects.push({ id: newId, label: label || newId, start_frame: initSf, points: [] });
  selectObj(state[currentDemo].objects.length - 1);
  renderObjList(); renderCanvas();
}

function buildSavePayload() {
  // Format per object: [[x, y, label], ...] where label is 1 (positive) or 0 (negative).
  // Each object must have at least one positive point.
  // Per-object start frames are emitted under "start_frames" (id -> frame).
  // Demo-level "start_frame" is kept for back-compat — set to the most-common
  // per-object frame (or first object's) so legacy readers still pick a sane default.
  const out = {};
  const labelMap = {};
  for (const [demoId, demo] of Object.entries(state)) {
    if (!demo.objects || demo.objects.length === 0) continue;
    const startFramesById = {};
    let any = false;
    const objsWithPts = [];
    for (const obj of demo.objects) {
      const pts = obj.points || [];
      if (!pts.some(p => p.label === 1)) continue;   // need >=1 positive
      objsWithPts.push(obj);
    }
    if (objsWithPts.length === 0) continue;
    // Pick a back-compat default: mode of per-object start frames.
    const counts = {};
    for (const obj of objsWithPts) {
      const sf = Number.isInteger(obj.start_frame) ? obj.start_frame : 0;
      counts[sf] = (counts[sf] || 0) + 1;
    }
    let defaultSf = 0, best = -1;
    for (const [sf, n] of Object.entries(counts)) {
      if (n > best) { best = n; defaultSf = parseInt(sf); }
    }
    const entry = { start_frame: defaultSf, start_frames: startFramesById };
    for (const obj of objsWithPts) {
      const pts = obj.points || [];
      const sf = Number.isInteger(obj.start_frame) ? obj.start_frame : defaultSf;
      startFramesById[obj.id] = sf;
      entry[obj.id] = pts.map(p => [p.x, p.y, p.label]);
      any = true;
      // Capture the user's text label so the server can persist a sidecar
      // {label: id} for the next launch (so the dropdown is pre-populated).
      const id = parseInt(obj.id);
      if (obj.label && !Number.isNaN(id) && labelMap[obj.label] === undefined) {
        labelMap[obj.label] = id;
      }
    }
    if (any) out[demoId] = entry;
  }
  // Locked mode: the canonical label_mapping.json is owned by the seg
  // pipeline (label_name → label_idx, not component_name → comp_idx),
  // so don't echo a frontend-derived mapping back from here.
  if (!lockedObjects && Object.keys(labelMap).length > 0) {
    out.__label_mapping__ = labelMap;
  }
  return out;
}

function summarizeIncomplete() {
  const issues = [];
  for (const [demoId, demo] of Object.entries(state)) {
    if (!demo.objects || demo.objects.length === 0) {
      issues.push(`${demoId}: no objects`); continue;
    }
    for (const obj of demo.objects) {
      if (!objIsValid(obj)) {
        issues.push(`${demoId} obj ${obj.id}: 0 positive points`);
      }
    }
  }
  return issues;
}

function saveAll() {
  const btn = document.getElementById('save-btn');
  btn.disabled = true;
  fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(buildSavePayload()),
  }).then(r => r.json()).then(d => {
    btn.disabled = false;
    showStatus(d.ok ? `Saved → ${d.path}` : `Error: ${d.error}`, d.ok ? 'ok' : 'err');
  }).catch(() => { btn.disabled = false; showStatus('Network error', 'err'); });
}

function openQuitDialog() {
  document.getElementById('quit-status').style.display = 'none';
  document.getElementById('quit-confirm-btn').disabled = false;
  const issues = summarizeIncomplete();
  const warn = document.getElementById('quit-warn');
  if (issues.length) {
    warn.style.display = 'block';
    warn.textContent = 'Incomplete (will be skipped on save): ' + issues.join('; ');
  } else {
    warn.style.display = 'none';
  }
  document.getElementById('quit-dialog-overlay').classList.add('show');
}
function closeQuitDialog() {
  document.getElementById('quit-dialog-overlay').classList.remove('show');
}
function confirmQuit() {
  const btn = document.getElementById('quit-confirm-btn');
  btn.disabled = true;
  const statusEl = document.getElementById('quit-status');
  statusEl.textContent = 'Saving…';
  statusEl.style.display = 'block';
  fetch('/api/quit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: buildSavePayload() }),
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      statusEl.textContent = `Done! JSON → ${d.output_json}`;
      statusEl.style.color = '#9ae6b4';
    } else {
      statusEl.textContent = `Error: ${d.error}`;
      statusEl.style.color = '#feb2b2';
      btn.disabled = false;
    }
  }).catch(() => {
    statusEl.textContent = 'Network error';
    statusEl.style.color = '#feb2b2';
    btn.disabled = false;
  });
}

function escHtml(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/"/g,'&quot;')
    .replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function showStatus(msg, cls) {
  const el = document.getElementById('status-msg');
  el.textContent = msg; el.className = cls; el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 4500);
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

DATA_DIR           = None
OUTPUT_CLICKS_JSON = None
GSAM_CLICKS_JSON   = None
GSAM_BBOXES        = {}    # {demo_id: {obj_id_str: [x1, y1, x2, y2]}}
MAPPING            = {}
REVERSE_MAPPING    = {}

# Optional pre-declared objects schema. When set, the UI locks the per-demo
# object list to this list (no typing, no add/remove) and pre-populates each
# component as a fixed row. See _load_objects_decl() for the shape of
# OBJECTS_DECL / COMPONENT_LIST.
OBJECTS_DECL    = []   # [{name, components}]  (raw schema)
COMPONENT_LIST  = []   # [{idx, label_idx, label_name, component_name, display_label}]

_state_cache = None

# SAM2 interactive predictor + image embedding cache
PREDICTOR = None
_predictor_lock = threading.Lock()
_last_image_key = None  # (demo_id, frame_num)


def _ensure_image_set(demo_id, frame_num):
    """Load + embed image into the predictor if not already done."""
    global _last_image_key
    key = (demo_id, frame_num)
    if _last_image_key == key:
        return
    path = find_frame(demo_id, frame_num)
    if path is None:
        raise FileNotFoundError(f"frame not found: {demo_id}/{frame_num}")
    img = np.array(Image.open(path).convert("RGB"))
    PREDICTOR.set_image(img)
    _last_image_key = key


def _parse_saved_clicks(val):
    """Convert a saved object's value into [{x,y,label}, ...].

    Supports: bbox [x1,y1,x2,y2] (legacy GSAM), 2-pt [[x,y],[x,y]] (both pos),
    3-pt [[x,y]*3] (2 pos + 1 neg), and N-pt [[x,y,label], ...] (new)."""
    pts = []
    if isinstance(val, list) and len(val) == 4 and all(
        isinstance(v, (int, float)) for v in val
    ):
        # bbox: drop a single positive at the centre as a hint
        cx = (val[0] + val[2]) / 2
        cy = (val[1] + val[3]) / 2
        pts.append({"x": cx, "y": cy, "label": 1})
        return pts
    if not isinstance(val, list):
        return pts
    legacy_3 = (len(val) == 3 and all(isinstance(c, list) and len(c) == 2 for c in val))
    for i, c in enumerate(val):
        if not isinstance(c, list) or len(c) < 2:
            continue
        if len(c) >= 3:
            label = int(c[2])
        else:
            label = 0 if (legacy_3 and i == 2) else 1
        pts.append({"x": c[0], "y": c[1], "label": label})
    return pts


def _load_objects_decl(path):
    """Read objects.json and return (raw_decl, flat_component_list).

    raw_decl: [{name, components: [str, ...]}, ...]
    flat:     [{idx, label_idx, label_name, component_name, display_label}, ...]
              `idx` = sequential SAM2 obj id; `display_label` is what the UI
              renders as the locked label (label_name when the parent has 1
              component, else "label_name: component_name").
    """
    with open(path) as f:
        decl = json.load(f)
    if isinstance(decl, dict) and 'objects' in decl:
        decl = decl['objects']
    if not isinstance(decl, list) or not decl:
        raise ValueError(f"{path}: expected non-empty list of objects")
    flat = []
    next_id = 0
    for j, obj in enumerate(decl):
        if 'name' not in obj or 'components' not in obj:
            raise ValueError(f"{path}: objects[{j}] needs 'name' and 'components'")
        comps = obj['components']
        for cn in comps:
            display = obj['name'] if len(comps) == 1 else f"{obj['name']}: {cn}"
            flat.append({
                'idx': next_id,
                'label_idx': j,
                'label_name': obj['name'],
                'component_name': cn,
                'display_label': display,
            })
            next_id += 1
    return decl, flat


def _component_template(default_frame=0):
    """Fresh per-demo objects list seeded from COMPONENT_LIST (no points)."""
    return [
        {
            'id': str(c['idx']),
            'label': c['display_label'],
            'label_idx': c['label_idx'],
            'component_name': c['component_name'],
            'start_frame': default_frame,
            'points': [],
        }
        for c in COMPONENT_LIST
    ]


def _apply_locked_schema(demo_objects, default_frame=0):
    """Reconcile a demo's saved objects list with COMPONENT_LIST.

    Preserves any saved points + per-object start_frame keyed by component idx,
    fills in missing components from the template, and drops any saved entries
    with ids outside the declared component range.
    """
    if not COMPONENT_LIST:
        return demo_objects
    saved_by_id = {str(o.get('id')): o for o in (demo_objects or [])}
    out = []
    for c in COMPONENT_LIST:
        cid = str(c['idx'])
        prev = saved_by_id.get(cid)
        out.append({
            'id': cid,
            'label': c['display_label'],
            'label_idx': c['label_idx'],
            'component_name': c['component_name'],
            'start_frame': int((prev or {}).get('start_frame', default_frame)),
            'points': (prev or {}).get('points', []),
        })
    return out


def build_initial_state():
    state = {}
    for demo_id, frames in discover_demos(DATA_DIR):
        if not frames:
            continue
        # Each object now carries its own start_frame. The demo no longer holds
        # a single selected_frame; the UI picks frames per active object.
        state[demo_id] = {
            "sampled_frames": frames,
            "objects": [],
        }
    # Overlay any existing saved clicks so restarts don't lose progress.
    if OUTPUT_CLICKS_JSON and os.path.exists(OUTPUT_CLICKS_JSON):
        try:
            saved = json.load(open(OUTPUT_CLICKS_JSON))
        except Exception as e:
            print(f"[load] failed to read {OUTPUT_CLICKS_JSON}: {e}")
            saved = {}
        for demo_id, demo_data in saved.items():
            if demo_id not in state or not isinstance(demo_data, dict):
                continue
            # Demo-level fallback frame (legacy schema).
            default_sf = int(demo_data.get("start_frame", state[demo_id]["sampled_frames"][0]))
            # NEW: per-object overrides via "start_frames" map (id -> frame).
            per_obj_frames = demo_data.get("start_frames", {}) or {}
            # Make sure any referenced frames are exposed in the strip.
            extra_frames = set([default_sf]) | {int(v) for v in per_obj_frames.values()}
            for f in extra_frames:
                if f not in state[demo_id]["sampled_frames"]:
                    state[demo_id]["sampled_frames"] = sorted(
                        state[demo_id]["sampled_frames"] + [int(f)]
                    )
            for key, val in demo_data.items():
                if key in ("start_frame", "start_frames"):
                    continue
                pts = _parse_saved_clicks(val)
                if not pts:
                    continue
                label = REVERSE_MAPPING.get(str(key), str(key))
                state[demo_id]["objects"].append({
                    "id": str(key),
                    "label": label,
                    "start_frame": int(per_obj_frames.get(str(key), default_sf)),
                    "points": pts,
                })
    # Lock to declared schema: pre-populate components for every demo and
    # reconcile any saved points by component idx.
    if COMPONENT_LIST:
        for demo_id in state:
            default_frame = state[demo_id]["sampled_frames"][0]
            state[demo_id]["objects"] = _apply_locked_schema(
                state[demo_id]["objects"], default_frame=default_frame,
            )
    return state


def get_state():
    global _state_cache
    if _state_cache is None:
        _state_cache = build_initial_state()
    return _state_cache


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/state")
def api_state():
    st = get_state()
    demo_ids = sorted(st.keys(), key=lambda d: (
        int(d.split("_")[-1]) if d.split("_")[-1].isdigit() else d
    ))
    return jsonify({
        "state": st,
        "demo_ids": demo_ids,
        "reverse_mapping": REVERSE_MAPPING,
        "label_to_id": MAPPING,
        "output_path": OUTPUT_CLICKS_JSON,
        "objects_decl": OBJECTS_DECL,
        "component_list": COMPONENT_LIST,
        "locked_objects": bool(COMPONENT_LIST),
        "gsam_bboxes": GSAM_BBOXES,
    })


@app.route("/api/image/<demo_id>/<int:frame_num>")
def api_image(demo_id, frame_num):
    path = find_frame(demo_id, frame_num)
    if path is None:
        return "Image not found", 404
    return send_file(path)


def _write_output(data):
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), exist_ok=True)
    with open(OUTPUT_CLICKS_JSON, "w") as f:
        json.dump(data, f, indent=4)


def _write_label_mapping(mapping):
    """Persist a {label: id} dict next to start_clicks.json so the next launch
    of this app pre-populates the dropdown without needing --mapping_json."""
    if not mapping:
        return
    path = os.path.join(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)),
                        "label_mapping.json")
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)


def _restore_unmodified_bboxes(data):
    """For each (demo, obj_id), if the current entry is exactly the centroid
    of the original GSAM bbox AND start_frame matches, replace the point list
    with the bbox 4-flat so SAM2's per-entry format dispatch uses bbox mode.
    Avoids the long-standing "centroid auto-conversion silently downgrades
    GSAM bbox" footgun."""
    if not GSAM_BBOXES or not isinstance(data, dict):
        return data
    for demo_id, entry in list(data.items()):
        if not isinstance(entry, dict):
            continue
        bbox_map = GSAM_BBOXES.get(demo_id, {})
        for obj_id, val in list(entry.items()):
            if obj_id in ("start_frame", "start_frames"):
                continue
            bbox = bbox_map.get(str(obj_id))
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue
            if not (isinstance(val, list) and len(val) == 1
                    and isinstance(val[0], list) and len(val[0]) >= 3
                    and int(val[0][2]) == 1):
                continue
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            if abs(float(val[0][0]) - cx) < 2 and abs(float(val[0][1]) - cy) < 2:
                # start_frame must also be 0 (the GSAM seed frame) to qualify
                sf = entry.get("start_frames", {}).get(str(obj_id),
                                                       entry.get("start_frame", 0))
                if int(sf) == 0:
                    entry[obj_id] = list(bbox)
    return data


@app.route("/api/save", methods=["POST"])
def api_save():
    global _state_cache
    data = request.get_json()
    if data is None:
        return jsonify({"ok": False, "error": "No JSON body"}), 400
    try:
        # The browser embeds a sidecar label-mapping under a sentinel key. Pop
        # it out before writing start_clicks.json so the on-disk schema stays
        # what downstream consumers expect.
        label_mapping = data.pop("__label_mapping__", None) if isinstance(data, dict) else None
        data = _restore_unmodified_bboxes(data)
        _write_output(data)
        if label_mapping:
            _write_label_mapping(label_mapping)
        _state_cache = None
        return jsonify({"ok": True, "path": OUTPUT_CLICKS_JSON})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Run SAM2 image prediction on the given (demo, frame, points) and return
    a transparent RGBA PNG with the mask tinted in the requested color."""
    req = request.get_json() or {}
    demo_id   = req.get("demo_id")
    frame_num = int(req.get("frame", 0))
    points    = req.get("points", [])           # [[x,y], ...]
    labels    = req.get("labels", [])           # [1|0, ...]
    color_hex = (req.get("color") or "#e94560").lstrip("#")
    if not points or not labels or len(points) != len(labels):
        return jsonify({"ok": False, "error": "need matching points/labels"}), 400
    try:
        with _predictor_lock:
            _ensure_image_set(demo_id, frame_num)
            masks, scores, _ = PREDICTOR.predict(
                point_coords=np.array(points, dtype=np.float32),
                point_labels=np.array(labels, dtype=np.int32),
                multimask_output=False,
            )
        mask = masks[0].astype(bool)
        h, w = mask.shape
        r = int(color_hex[0:2], 16)
        g = int(color_hex[2:4], 16)
        b = int(color_hex[4:6], 16)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask, 0] = r
        rgba[mask, 1] = g
        rgba[mask, 2] = b
        rgba[mask, 3] = 130
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/gsam_mask/<demo_id>/<obj_id>")
def api_gsam_mask(demo_id, obj_id):
    """Compute SAM2 image-predictor mask from the GSAM bbox for (demo, obj).
    Always uses frame 0 (GSAM's seed frame). Returns a translucent yellow RGBA PNG."""
    if demo_id not in GSAM_BBOXES or str(obj_id) not in GSAM_BBOXES[demo_id]:
        return jsonify({"ok": False, "error": "no GSAM bbox for this demo/obj"}), 404
    bbox = GSAM_BBOXES[demo_id][str(obj_id)]
    try:
        with _predictor_lock:
            _ensure_image_set(demo_id, 0)
            masks, scores, _ = PREDICTOR.predict(
                box=np.array(bbox, dtype=np.float32),
                multimask_output=False,
            )
        mask = masks[0].astype(bool)
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # Yellow tint, lower opacity than user edits so it sits "underneath"
        rgba[mask, 0] = 255
        rgba[mask, 1] = 215
        rgba[mask, 2] = 0
        rgba[mask, 3] = 90
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/quit", methods=["POST"])
def api_quit():
    req = request.get_json() or {}
    edited_state = req.get("state", {})
    try:
        edited_state = _restore_unmodified_bboxes(edited_state)
        _write_output(edited_state)
        threading.Timer(0.5, lambda: os._exit(0)).start()
        return jsonify({"ok": True, "output_json": OUTPUT_CLICKS_JSON})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ---------------------------------------------------------------------------
def main():
    global DATA_DIR, OUTPUT_CLICKS_JSON, MAPPING, REVERSE_MAPPING, PREDICTOR
    global OBJECTS_DECL, COMPONENT_LIST

    parser = argparse.ArgumentParser(description="Manual Clicks Web App")
    parser.add_argument("--data_dir", required=True,
                        help="Directory containing demo_N subdirectories with rgb/")
    parser.add_argument("--output_clicks_json", default=None,
                        help="Output start_clicks.json path "
                             "(default: {data_dir}/start_clicks.json)")
    parser.add_argument("--mapping_json", default=None,
                        help="Optional mapping JSON {class_name: id_str}")
    parser.add_argument("--objects_json", default=None,
                        help="Optional objects.json declaring final labels and "
                             "their components ([{name, components: [...]}, ...]). "
                             "When present, the UI locks the per-demo object "
                             "list to the declared components (no typing).")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--sam2_ckpt", default="/home/ec2-user/sam2-momasplat/checkpoints/sam2.1_hiera_large.pt")
    parser.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gsam_clicks_json", default=None,
                        help="Optional path to gsam_outputs/start_clicks.json "
                             "(default: sibling ../gsam_outputs/start_clicks.json). "
                             "Used to overlay GSAM-derived bbox + mask preview.")
    args = parser.parse_args()

    DATA_DIR           = args.data_dir
    OUTPUT_CLICKS_JSON = args.output_clicks_json or os.path.join(DATA_DIR, "start_clicks.json")

    global GSAM_CLICKS_JSON, GSAM_BBOXES
    default_gsam = os.path.join(os.path.dirname(os.path.abspath(DATA_DIR)),
                                "gsam_outputs", "start_clicks.json")
    GSAM_CLICKS_JSON = args.gsam_clicks_json or (default_gsam if os.path.exists(default_gsam) else None)
    if GSAM_CLICKS_JSON and os.path.exists(GSAM_CLICKS_JSON):
        try:
            raw = json.load(open(GSAM_CLICKS_JSON))
            for demo_id, demo_data in raw.items():
                if not isinstance(demo_data, dict):
                    continue
                bboxes = {}
                for k, v in demo_data.items():
                    if k in ("start_frame", "start_frames"):
                        continue
                    if (isinstance(v, list) and len(v) == 4
                            and all(isinstance(x, (int, float)) for x in v)):
                        bboxes[str(k)] = list(v)
                if bboxes:
                    GSAM_BBOXES[demo_id] = bboxes
            print(f"GSAM bboxes : {GSAM_CLICKS_JSON} ({len(GSAM_BBOXES)} demos)")
        except Exception as e:
            print(f"[gsam] failed to read {GSAM_CLICKS_JSON}: {e}")

    # Mapping resolution order: --mapping_json arg > sidecar label_mapping.json
    # next to start_clicks.json (auto-persisted on save) > empty.
    sidecar_mapping = os.path.join(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), "label_mapping.json")
    if args.mapping_json and os.path.exists(args.mapping_json):
        MAPPING         = json.load(open(args.mapping_json))
        REVERSE_MAPPING = {str(v): k for k, v in MAPPING.items()}
    elif os.path.exists(sidecar_mapping):
        try:
            MAPPING         = json.load(open(sidecar_mapping))
            REVERSE_MAPPING = {str(v): k for k, v in MAPPING.items()}
            print(f"Mapping     : {sidecar_mapping} (auto-loaded sidecar)")
        except Exception as e:
            print(f"[mapping] failed to read {sidecar_mapping}: {e}")

    # Objects schema: --objects_json arg > sidecar objects.json next to
    # start_clicks.json > empty (legacy free-typing UI).
    sidecar_objects = os.path.join(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), "objects.json")
    objects_path = args.objects_json or (sidecar_objects if os.path.exists(sidecar_objects) else None)
    if objects_path:
        try:
            OBJECTS_DECL, COMPONENT_LIST = _load_objects_decl(objects_path)
            print(f"Objects     : {objects_path} "
                  f"({len(OBJECTS_DECL)} labels, {len(COMPONENT_LIST)} components)")
            for c in COMPONENT_LIST:
                print(f"   id={c['idx']}  label={c['label_name']}  "
                      f"component={c['component_name']}")
        except Exception as e:
            print(f"[objects] failed to read {objects_path}: {e}")
            OBJECTS_DECL, COMPONENT_LIST = [], []

    print(f"Data dir    : {DATA_DIR}")
    print(f"Output JSON : {OUTPUT_CLICKS_JSON}")
    print(f"Mapping     : {args.mapping_json or '(none)'}")
    print(f"Loading SAM2 ({args.sam2_cfg}) on {args.device} …")
    sam2_model = build_sam2(args.sam2_cfg, args.sam2_ckpt, device=args.device)
    PREDICTOR = SAM2ImagePredictor(sam2_model)
    print(f"SAM2 ready.")
    print(f"Browser     : http://localhost:{args.port}")

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
