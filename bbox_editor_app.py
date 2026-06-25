"""
BBox / Points Editor Web App
============================
Annotate per-object positive/negative point clicks for SAM2, with a runtime
SAM2 mask preview while you click. Loads an existing ``start_clicks.json``
for context (demo list, start_frame, optional bbox visualization), but the
output is always the point format consumed by SAM2.

Loading rules:
  - Point format (``[[x,y,label], ...]`` or legacy 2/3-pt ``[[x,y], ...]``):
    loaded as points. No reference bbox.
  - Bbox format (``[x1, y1, x2, y2]``): the bbox is shown as a faded
    read-only outline for visual reference, and a single positive point is
    seeded at its center.

Output JSON shape (same as manual_clicks_app.py):

    {
      "demo_2": {
        "start_frame": 712,
        "0": [[x, y, 1], [x, y, 1], [x, y, 0]]
      }
    }

Objects with zero positive points are silently skipped on save.

Usage:
    python bbox_editor_app.py \\
        --data_dir /path/to/demos \\
        --clicks_json /path/to/start_clicks.json \\
        --output_clicks_json /path/to/start_clicks_edited.json \\
        --mapping_json /path/to/mapping.json \\
        --port 7860
"""

import argparse
import glob
import io
import json
import os
import threading

import numpy as np
from PIL import Image

from flask import Flask, jsonify, request, send_file, render_template_string
from flask_cors import CORS

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ---------------------------------------------------------------------------
# Colour palette (must match JS PALETTE below)
# ---------------------------------------------------------------------------
PALETTE_HEX = [
    '#e94560', '#63b3ed', '#68d391', '#f6e05e', '#ed8936',
    '#9f7aea', '#f687b3', '#4fd1c5', '#fc8181', '#76e4f7',
    '#fbd38d', '#b794f4', '#81e6d9', '#feb2b2', '#90cdf4',
]


def hex_to_rgb(h):
    return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))


def _load_pil_font(size=18):
    from PIL import ImageFont
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    for pattern in ("/usr/share/fonts/**/*.ttf", "/usr/local/share/fonts/**/*.ttf"):
        found = glob.glob(pattern, recursive=True)
        if found:
            try:
                return ImageFont.truetype(found[0], size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _is_bbox(val):
    return (
        isinstance(val, list)
        and len(val) == 4
        and all(isinstance(v, (int, float)) for v in val)
    )


def _parse_saved_value(val):
    """Convert a raw start_clicks.json object value into
    {"points": [{x,y,label}, ...], "ref_bbox": [x1,y1,x2,y2] | None}.

    Bbox: kept as ref_bbox + seed positive point at center.
    Point lists: parsed as points (legacy 2-pt = both pos, legacy 3-pt =
    pos,pos,neg, generic [x,y,label] passthrough).
    """
    if _is_bbox(val):
        x1, y1, x2, y2 = [float(v) for v in val]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        return {"points": [{"x": cx, "y": cy, "label": 1}],
                "ref_bbox": [x1, y1, x2, y2]}
    pts = []
    if not isinstance(val, list):
        return {"points": pts, "ref_bbox": None}
    legacy_3 = (len(val) == 3 and all(isinstance(c, list) and len(c) == 2 for c in val))
    for i, c in enumerate(val):
        if not isinstance(c, list) or len(c) < 2:
            continue
        if len(c) >= 3:
            label = int(c[2])
        else:
            label = 0 if (legacy_3 and i == 2) else 1
        pts.append({"x": float(c[0]), "y": float(c[1]), "label": label})
    return {"points": pts, "ref_bbox": None}


def draw_points_pil(img_path, demo_data, reverse_mapping, draw_ref_bbox=True):
    """Render objects (ref_bbox outline + colored points) onto a PIL image.

    `demo_data` is the in-memory state shape:
        { "start_frame": int,
          "objects": [{"id","label","points":[{x,y,label}],"ref_bbox":[...]|None}] }
    """
    from PIL import Image, ImageDraw
    font = _load_pil_font(20)
    img = Image.open(img_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    objects = demo_data.get("objects", [])
    for obj in objects:
        try:
            obj_id = int(obj.get("id", 0))
        except (ValueError, TypeError):
            obj_id = 0
        color = hex_to_rgb(PALETTE_HEX[obj_id % len(PALETTE_HEX)])
        # Reference bbox (faded)
        ref = obj.get("ref_bbox") if draw_ref_bbox else None
        if ref:
            x1, y1, x2, y2 = [int(v) for v in ref]
            draw.rectangle([x1, y1, x2, y2],
                           outline=(*color, 160), width=2)
        # Points
        for p in obj.get("points", []):
            cx, cy = int(p["x"]), int(p["y"])
            r = 7
            if int(p.get("label", 1)) == 1:
                fill = (56, 161, 105, 255)
            else:
                fill = (233, 69, 96, 255)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                         fill=fill, outline=(255, 255, 255, 255), width=2)
        # Label pill at first point or bbox top-left
        anchor = None
        if ref:
            anchor = (int(ref[0]), int(ref[1]))
        elif obj.get("points"):
            anchor = (int(obj["points"][0]["x"]), int(obj["points"][0]["y"]) - 20)
        if anchor is not None:
            label = obj.get("label") or str(obj.get("id", ""))
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            except Exception:
                tw, th = len(label) * 12, 20
            pad = 5
            ax, ay = anchor
            ay = max(0, ay - th - pad * 2)
            draw.rectangle([ax, ay, ax + tw + pad * 2, ay + th + pad * 2],
                           fill=(*color, 230))
            draw.text((ax + pad, ay + pad), label, fill=(0, 0, 0, 255), font=font)
    result = Image.alpha_composite(img, overlay)
    return result.convert("RGB")


def draw_legacy_bboxes_pil(img_path, raw_demo_data, reverse_mapping):
    """Render the original raw start_clicks.json as bboxes (for the 'before'
    collage when source contained bboxes). Points become colored dots.
    """
    from PIL import Image, ImageDraw
    font = _load_pil_font(20)
    img = Image.open(img_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for key, val in raw_demo_data.items():
        if key == "start_frame":
            continue
        try:
            obj_id = int(key)
        except (ValueError, TypeError):
            continue
        color = hex_to_rgb(PALETTE_HEX[obj_id % len(PALETTE_HEX)])
        label = reverse_mapping.get(str(key), str(key))
        if _is_bbox(val):
            x1, y1, x2, y2 = [int(v) for v in val]
            draw.rectangle([x1, y1, x2, y2],
                           fill=(*color, 45), outline=(*color, 255), width=3)
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            except Exception:
                tw, th = len(label) * 12, 20
            pad = 5
            ly = y1 - (th + pad * 2) if y1 >= (th + pad * 2) else y2
            draw.rectangle([x1, ly, x1 + tw + pad * 2, ly + th + pad * 2],
                           fill=(*color, 230))
            draw.text((x1 + pad, ly + pad), label, fill=(0, 0, 0, 255), font=font)
        else:
            parsed = _parse_saved_value(val)
            for p in parsed["points"]:
                cx, cy = int(p["x"]), int(p["y"])
                r = 7
                fill = (56, 161, 105, 255) if int(p.get("label", 1)) == 1 else (233, 69, 96, 255)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                             fill=fill, outline=(255, 255, 255, 255), width=2)
    result = Image.alpha_composite(img, overlay)
    return result.convert("RGB")


def make_collage(before, after, title):
    from PIL import Image, ImageDraw
    title_font = _load_pil_font(32)
    sub_font   = _load_pil_font(18)
    gap = 6
    w = before.width + after.width + gap
    h = max(before.height, after.height)
    col = Image.new("RGB", (w, h), (20, 20, 40))
    col.paste(before, (0, 0))
    col.paste(after, (before.width + gap, 0))

    d = ImageDraw.Draw(col)

    def draw_label_on_image(text, x_offset, color, font):
        try:
            bbox = d.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            tw, th = len(text) * 18, 32
        pad = 8
        d.rectangle([x_offset + 10, 10,
                     x_offset + 10 + tw + pad * 2, 10 + th + pad * 2],
                    fill=(10, 10, 20, 180))
        d.text((x_offset + 10 + pad, 10 + pad), text, fill=color, font=font)

    draw_label_on_image("Previous", 0,                    (180, 180, 210), title_font)
    draw_label_on_image("Current",  before.width + gap,   (100, 230, 140), title_font)
    d.text((w // 2 - 60, h - 24), title, fill=(160, 160, 180), font=sub_font)
    return col


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Points Editor</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Segoe UI', sans-serif;
  background: #1a1a2e; color: #e0e0e0;
  display: flex; height: 100vh; overflow: hidden;
}

/* ---- Left panel ---- */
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

/* ---- Canvas area ---- */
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
#canvas-viewport { flex: 1; overflow: hidden; position: relative; cursor: default; }
#canvas-wrap {
  position: absolute; display: inline-block;
  transform-origin: 0 0;
}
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

/* ---- Right panel ---- */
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
  background-repeat: no-repeat; background-position: right 8px center;
  padding-right: 26px;
}
.label-select:focus { border-color: #e94560; }
.label-select option { background: #1a1a2e; }
.label-custom {
  width: 100%; background: #1a1a2e; border: 1px solid #e94560; border-radius: 5px;
  color: #e0e0e0; font-size: 13px; padding: 5px 7px; outline: none; margin-bottom: 4px;
  display: none;
}
.label-custom:focus { border-color: #63b3ed; }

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

.ref-bbox-tag {
  font-size: 10px; color: #a0aec0; background: #1a1a2e; border: 1px dashed #4a5568;
  padding: 2px 6px; border-radius: 4px; margin-top: 4px; display: inline-block;
}

/* ---- Bottom bar ---- */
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

/* ---- Modal overlay (shared) ---- */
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
    <span style="margin-left:8px; color:#4a5568;">Shift-click flips · Right-click deletes · Alt+drag pans · Scroll zooms</span>
  </div>
  <div id="canvas-viewport">
    <div id="canvas-wrap">
      <img id="base-img" src="" alt="" />
      <img id="mask-overlay" alt="" />
      <img id="gsam-overlay" alt="" />
      <canvas id="overlay-canvas"></canvas>
    </div>
    <div id="hint-banner">Select an object on the right (or click "+ Add Object"), then click in the image</div>
    <div id="predict-spinner">SAM running…</div>
  </div>
</div>

<div id="right-panel">
  <h3>Objects</h3>
  <div id="obj-list"></div>
  <div id="bottom-bar">
    <button class="action-btn" id="add-obj-btn" onclick="openLabelDialog()">+ Add Object</button>
    <button class="action-btn" id="save-btn" onclick="saveAll()">Save</button>
    <button class="action-btn" id="quit-btn" onclick="openQuitDialog()">Quit &amp; Save Collage</button>
    <div id="status-msg"></div>
  </div>
</div>

<!-- ===== Label dialog (new object) ===== -->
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

<!-- ===== Quit dialog ===== -->
<div id="quit-dialog-overlay" class="modal-overlay">
  <div class="modal-box">
    <h4>Quit &amp; Save Collage</h4>
    <p>Edited JSON will be saved and before/after collage images will be generated.</p>
    <p id="quit-warn" style="color:#fc8181; display:none;"></p>
    <label style="font-size:12px; color:#a0aec0; margin-bottom:-6px; display:block">Collage output directory</label>
    <input id="quit-collage-dir" class="modal-input" type="text" placeholder="(auto)" />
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
const HIT_RADIUS = 8;

// state[demoId] = { start_frame:int, objects:[{id,label,points:[{x,y,label}],ref_bbox:[x1,y1,x2,y2]|null}] }
let state         = {};
let reverseMapping = {};
let labelToId      = {};
let knownLabels   = [];

let currentDemo    = null;
let selectedObjIdx = null;
let imgNaturalW = 0, imgNaturalH = 0;

let zoom = 1, panX = 0, panY = 0;
let panning = false; let panStartMouse = null, panStartXY = null;

let clickMode = 1;
let dragPoint = null;

fetch('/api/state').then(r => r.json()).then(data => {
  state          = data.state;
  reverseMapping = data.reverse_mapping || {};
  labelToId      = data.label_to_id || {};
  knownLabels    = Array.from(new Set(Object.values(reverseMapping)));
  knownLabels.sort();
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
  return d.objects.every(o => objIsValid(o));
}
function objIsValid(o) {
  if (!o.points) return false;
  return o.points.filter(p => p.label === 1).length >= 1;
}
function refreshDemoCheck(id) {
  const el = document.getElementById(`di-${CSS.escape(id)}`);
  if (!el) return;
  const check = el.querySelector('.check');
  if (check) check.textContent = demoIsValid(id) ? '✓' : '';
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
  if (!state[demoId]) state[demoId] = { start_frame: 0, objects: [] };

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
    loadGsamMask();
  };
  img.src = `/api/image/${encodeURIComponent(demoId)}?t=${Date.now()}`;
  renderObjList();
}

// SAM-from-GSAM yellow mask preview. Shown only when the selected object's
// original entry was a GSAM bbox; hidden otherwise.
let gsamMaskGen = 0;
function loadGsamMask() {
  const g = document.getElementById('gsam-overlay');
  g.style.display = 'none';
  if (!currentDemo || !state[currentDemo]) { console.log('[gsam] no demo'); return; }
  const objs = state[currentDemo].objects || [];
  const idx = (selectedObjIdx !== null) ? selectedObjIdx : 0;
  const obj = objs[idx];
  if (!obj || !obj.ref_bbox) { console.log('[gsam] no ref_bbox for', currentDemo, idx); return; }
  const gen = ++gsamMaskGen;
  const url = `/api/gsam_mask/${encodeURIComponent(currentDemo)}/${encodeURIComponent(obj.id)}?t=${Date.now()}`;
  console.log('[gsam] fetching', url);
  const tmp = new Image();
  tmp.onload = () => {
    if (gen !== gsamMaskGen) { console.log('[gsam] stale gen'); return; }
    g.src = tmp.src;
    g.style.display = 'block';
    console.log('[gsam] mask shown, size=', tmp.naturalWidth, 'x', tmp.naturalHeight);
  };
  tmp.onerror = (e) => { console.error('[gsam] image load failed for', url, e); };
  tmp.src = url;
}

// ---- SAM2 interactive predict ----
let predictTimer = null;
let predictGen   = 0;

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
  const objs = state[currentDemo].objects;

  // Reference bboxes (faded outlines, drawn under points). The SAM-from-GSAM
  // mask overlay (yellow translucent) is rendered via <img id="gsam-overlay">
  // beneath the canvas; this dashed outline is kept subtle as a guide.
  objs.forEach((obj, oi) => {
    if (!obj.ref_bbox) return;
    const color = PALETTE[Math.abs(parseInt(obj.id) || 0) % PALETTE.length];
    const [x1, y1, x2, y2] = obj.ref_bbox;
    ctx.strokeStyle = color;
    ctx.globalAlpha = (oi === selectedObjIdx) ? 0.85 : 0.45;
    ctx.lineWidth   = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1.0;
  });

  // Points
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

  if (e.button === 2) {
    if (hit) {
      state[currentDemo].objects[hit.objIdx].points.splice(hit.ptIdx, 1);
      renderCanvas(); renderObjList(); refreshDemoCheck(currentDemo);
      if (hit.objIdx === selectedObjIdx) schedulePredict();
    }
    return;
  }

  if (hit) {
    selectedObjIdx = hit.objIdx;
    dragPoint = { ...hit };
    renderObjList(); renderCanvas();
    return;
  }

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
  if (pickPoint(cx, cy)) canvas.style.cursor = 'move';
  else canvas.style.cursor = (selectedObjIdx === null) ? 'default' : 'crosshair';
});

canvas.addEventListener('mouseup', () => {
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

function renderObjList() {
  const el = document.getElementById('obj-list');
  if (!currentDemo || !state[currentDemo]) { el.innerHTML = ''; return; }
  const objs = state[currentDemo].objects;
  el.innerHTML = objs.map((obj, i) => {
    const color = PALETTE[Math.abs(parseInt(obj.id) || 0) % PALETTE.length];
    const isSel = i === selectedObjIdx;
    const isOther = obj.label && !knownLabels.includes(obj.label);
    const pts = obj.points || [];
    const pos = pts.filter(p => p.label === 1).length;
    const neg = pts.filter(p => p.label === 0).length;
    const okPos = pos >= 1;
    const summary = `<span class="${okPos?'ok':'err'}">${pos} pos</span> · <span>${neg} neg</span>`;
    const refTag = obj.ref_bbox
      ? `<div class="ref-bbox-tag">ref bbox: [${obj.ref_bbox.map(v => v.toFixed(0)).join(', ')}]</div>` : '';
    return `
      <div class="obj-card${isSel?' selected':''}" id="oc-${i}" onclick="selectObj(${i})"
           style="border-left-color:${color}">
        <div class="card-top">
          <span class="obj-id">ID ${obj.id}</span>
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
        ${refTag}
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
  renderObjList(); renderCanvas();
  const card = document.getElementById(`oc-${i}`);
  if (card) card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  schedulePredict();
  loadGsamMask();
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
  if (!state[currentDemo]) state[currentDemo] = { start_frame: 0, objects: [] };
  state[currentDemo].objects.push({ id: newId, label: label || newId, points: [], ref_bbox: null });
  selectObj(state[currentDemo].objects.length - 1);
  renderObjList(); renderCanvas();
}

function buildSavePayload() {
  // [[x, y, label], ...] per object id; objects with 0 positive points skipped.
  const out = {};
  for (const [demoId, demo] of Object.entries(state)) {
    if (!demo.objects || demo.objects.length === 0) continue;
    const entry = { start_frame: demo.start_frame };
    let any = false;
    for (const obj of demo.objects) {
      const pts = obj.points || [];
      if (!pts.some(p => p.label === 1)) continue;
      entry[obj.id] = pts.map(p => [p.x, p.y, p.label]);
      any = true;
    }
    if (any) out[demoId] = entry;
  }
  return out;
}

function summarizeIncomplete() {
  const issues = [];
  for (const [demoId, demo] of Object.entries(state)) {
    if (!demo.objects || demo.objects.length === 0) continue;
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
  const collageDir = document.getElementById('quit-collage-dir').value.trim();
  const btn = document.getElementById('quit-confirm-btn');
  btn.disabled = true;
  const statusEl = document.getElementById('quit-status');
  statusEl.textContent = 'Saving and generating collages…';
  statusEl.style.display = 'block';
  // Send full editable state (including ref_bbox) so backend can render the
  // 'after' collage properly. Save payload (point-only) is built server-side
  // from the same input.
  const fullState = {};
  for (const [demoId, demo] of Object.entries(state)) {
    fullState[demoId] = {
      start_frame: demo.start_frame,
      objects: (demo.objects || []).map(o => ({
        id: o.id, label: o.label, ref_bbox: o.ref_bbox || null,
        points: (o.points || []).map(p => ({ x: p.x, y: p.y, label: p.label })),
      })),
    };
  }
  fetch('/api/quit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ state: fullState, collage_dir: collageDir || null }),
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      statusEl.textContent =
        `Done! JSON → ${d.output_json}\nCollages → ${d.collage_dir}`;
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
CLICKS_JSON        = None
OUTPUT_CLICKS_JSON = None
MAPPING            = {}
REVERSE_MAPPING    = {}

_state_cache  = None
_original_raw = None

# SAM2 interactive predictor + image embedding cache
PREDICTOR = None
_predictor_lock = threading.Lock()
_last_image_key = None  # demo_id


def _backup_original():
    if not CLICKS_JSON or not os.path.exists(CLICKS_JSON):
        return
    backup = os.path.join(os.path.dirname(os.path.abspath(CLICKS_JSON)),
                          "start_clicks_gsam_original.json")
    if not os.path.exists(backup):
        import shutil
        shutil.copy2(CLICKS_JSON, backup)
        print(f"[backup] original saved to {backup}")


def find_image(demo_id, start_frame):
    frame_str = f"{start_frame:06d}"
    demo_path = os.path.join(DATA_DIR, demo_id)
    for ext in ("png", "jpg", "jpeg"):
        p = os.path.join(demo_path, "rgb", f"{frame_str}.{ext}")
        if os.path.exists(p):
            return p
    for pat in (
        os.path.join(demo_path, "rgb", "*.png"),
        os.path.join(demo_path, "rgb", "*.jpg"),
    ):
        found = sorted(glob.glob(pat))
        if found:
            return found[min(start_frame, len(found) - 1)]
    return None


def _ensure_image_set(demo_id):
    global _last_image_key
    if _last_image_key == demo_id:
        return
    st = get_state()
    start_frame = st.get(demo_id, {}).get("start_frame", 0)
    path = find_image(demo_id, start_frame)
    if path is None:
        raise FileNotFoundError(f"image not found for {demo_id}")
    img = np.array(Image.open(path).convert("RGB"))
    PREDICTOR.set_image(img)
    _last_image_key = demo_id


def load_clicks():
    global _original_raw
    if not CLICKS_JSON or not os.path.exists(CLICKS_JSON):
        _original_raw = {}
        return {}
    raw = json.load(open(CLICKS_JSON))
    _original_raw = raw
    result = {}
    for demo_id, demo_data in raw.items():
        if not isinstance(demo_data, dict):
            continue
        start_frame = demo_data.get("start_frame", 0)
        objects = []
        for key, val in demo_data.items():
            if key == "start_frame":
                continue
            label = REVERSE_MAPPING.get(str(key), str(key))
            parsed = _parse_saved_value(val)
            objects.append({
                "id": str(key),
                "label": label,
                "points": parsed["points"],
                "ref_bbox": parsed["ref_bbox"],
            })
        objects.sort(key=lambda o: int(o["id"]) if o["id"].isdigit() else 999)
        result[demo_id] = {"start_frame": start_frame, "objects": objects}
    return result


def get_state():
    global _state_cache
    if _state_cache is None:
        _state_cache = load_clicks()
    return _state_cache


def _save_payload_from_full_state(full_state):
    """Convert in-memory full-state to save payload.

    For each (demo, object): if the user added/modified clicks (i.e. the
    in-memory points differ from the centroid auto-derived from the original
    GSAM bbox), serialize as `[[x, y, label], ...]` points. Otherwise PRESERVE
    the original bbox 4-flat `[x1, y1, x2, y2]` from the source GSAM JSON so
    SAM2's per-entry format dispatch (in run_sam_video_parallel.py) uses
    bbox-mode for that demo. This avoids the long-standing "centroid auto-
    conversion silently downgrades GSAM bbox" footgun.
    """
    orig = _original_raw or {}
    out = {}
    for demo_id, demo in full_state.items():
        objs = demo.get("objects", []) if isinstance(demo, dict) else []
        if not objs:
            continue
        entry = {"start_frame": demo.get("start_frame", 0)}
        any_obj = False
        demo_modified = False   # only demos the user actually edited get written
        orig_demo = orig.get(demo_id) if isinstance(orig.get(demo_id), dict) else {}
        for obj in objs:
            pts = obj.get("points") or []
            if not any(int(p.get("label", 0)) == 1 for p in pts):
                continue
            obj_id = obj["id"]
            orig_val = orig_demo.get(obj_id)
            # Detect "unmodified" entry: exactly 1 positive point, no negatives,
            # and the point is the centroid of the original GSAM bbox.
            is_bbox_centroid = False
            if (
                isinstance(orig_val, list)
                and len(orig_val) == 4
                and all(isinstance(v, (int, float)) for v in orig_val)
                and len(pts) == 1
                and int(pts[0].get("label", 1)) == 1
            ):
                cx = (orig_val[0] + orig_val[2]) / 2.0
                cy = (orig_val[1] + orig_val[3]) / 2.0
                if abs(float(pts[0]["x"]) - cx) < 2 and abs(float(pts[0]["y"]) - cy) < 2:
                    is_bbox_centroid = True
            if is_bbox_centroid:
                # User didn't touch this entry — preserve the GSAM bbox so SAM2
                # uses box-mode (richer prompt than a single centroid point).
                entry[obj_id] = list(orig_val)
            else:
                entry[obj_id] = [
                    [float(p["x"]), float(p["y"]), int(p.get("label", 1))] for p in pts
                ]
                demo_modified = True
            any_obj = True
        # Only write demos the user actually edited — don't re-seed untouched demos
        # back into the output (keeps the edited JSON to just the corrected demos).
        if any_obj and demo_modified:
            out[demo_id] = entry
    return out


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/state")
def api_state():
    st = get_state()
    demo_ids = sorted(st.keys(), key=lambda d: (
        int(d.split("_")[-1]) if d.split("_")[-1].isdigit() else d
    ))
    return jsonify({"state": st, "demo_ids": demo_ids,
                    "reverse_mapping": REVERSE_MAPPING, "label_to_id": MAPPING,
                    "output_path": OUTPUT_CLICKS_JSON})


@app.route("/api/image/<demo_id>")
def api_image(demo_id):
    st = get_state()
    start_frame = st.get(demo_id, {}).get("start_frame", 0)
    path = find_image(demo_id, start_frame)
    if path is None:
        return "Image not found", 404
    return send_file(path)


@app.route("/api/save", methods=["POST"])
def api_save():
    global _state_cache
    data = request.get_json()
    if data is None:
        return jsonify({"ok": False, "error": "No JSON body"}), 400
    try:
        _backup_original()
        # Apply GSAM-bbox preservation: if client sent the full edit state,
        # convert unmodified centroid-points back to original 4-flat bboxes so
        # SAM2 can use box-mode. Falls back to direct write when the payload
        # isn't in the expected {state: {...}} shape (older clients).
        if isinstance(data, dict) and isinstance(data.get("state"), dict):
            save_payload = _save_payload_from_full_state(data["state"])
        else:
            save_payload = data
        os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), exist_ok=True)
        with open(OUTPUT_CLICKS_JSON, "w") as f:
            json.dump(save_payload, f, indent=4)
        return jsonify({"ok": True, "path": OUTPUT_CLICKS_JSON})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/gsam_mask/<demo_id>/<obj_id>")
def api_gsam_mask(demo_id, obj_id):
    """Compute SAM2 image-predictor mask from the GSAM bbox for (demo, obj).
    Returns a translucent yellow RGBA PNG. Looks up the bbox in the original
    raw GSAM JSON (`_original_raw`). 404 when no bbox exists for the pair."""
    raw = _original_raw or {}
    entry = raw.get(demo_id, {})
    bbox = entry.get(str(obj_id))
    is_bbox = (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
    )
    if not is_bbox:
        return jsonify({"ok": False, "error": "no GSAM bbox for this demo/obj"}), 404
    try:
        with _predictor_lock:
            _ensure_image_set(demo_id)
            masks, _, _ = PREDICTOR.predict(
                box=np.array(bbox, dtype=np.float32),
                multimask_output=False,
            )
        mask = masks[0].astype(bool)
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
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


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Run SAM2 image prediction and return a tinted RGBA mask PNG."""
    req = request.get_json() or {}
    demo_id   = req.get("demo_id")
    points    = req.get("points", [])
    labels    = req.get("labels", [])
    color_hex = (req.get("color") or "#e94560").lstrip("#")
    if not points or not labels or len(points) != len(labels):
        return jsonify({"ok": False, "error": "need matching points/labels"}), 400
    try:
        with _predictor_lock:
            _ensure_image_set(demo_id)
            masks, _, _ = PREDICTOR.predict(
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


def _draw_mask_outline(rgb_pil, mask_bool, color_rgb, width=3):
    """Overlay a mask outline on a PIL RGB image. Cheap edge: dilate XOR mask."""
    from PIL import Image as _Image
    import numpy as _np
    if mask_bool is None or not mask_bool.any():
        return rgb_pil
    m = mask_bool
    # 4-neighbor edge: pixels in mask whose any neighbor is outside mask.
    pad = _np.pad(m, 1, mode="constant", constant_values=False)
    edge = m & ~(
        pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    )
    if width > 1:
        # Dilate edge by `width` by stacking shifts.
        e = edge.copy()
        for _ in range(width - 1):
            ep = _np.pad(e, 1, mode="constant", constant_values=False)
            e = e | ep[:-2, 1:-1] | ep[2:, 1:-1] | ep[1:-1, :-2] | ep[1:-1, 2:]
        edge = e
    arr = _np.array(rgb_pil.convert("RGB"))
    arr[edge] = color_rgb
    return _Image.fromarray(arr, "RGB")


def _predict_mask_for_obj(demo_id, obj):
    pts = obj.get("points") or []
    if not pts:
        return None
    coords = [[float(p["x"]), float(p["y"])] for p in pts]
    labels = [int(p.get("label", 1)) for p in pts]
    if not any(l == 1 for l in labels):
        return None
    try:
        with _predictor_lock:
            _ensure_image_set(demo_id)
            masks, _, _ = PREDICTOR.predict(
                point_coords=np.array(coords, dtype=np.float32),
                point_labels=np.array(labels, dtype=np.int32),
                multimask_output=False,
            )
        return masks[0].astype(bool)
    except Exception as e:
        print(f"[collage] predict failed for {demo_id}/{obj.get('id')}: {e}")
        return None


@app.route("/api/quit", methods=["POST"])
def api_quit():
    global _state_cache, _last_image_key
    req = request.get_json() or {}
    full_state  = req.get("state", {})
    collage_dir = req.get("collage_dir") or os.path.join(
        os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), "collage"
    )
    try:
        save_payload = _save_payload_from_full_state(full_state)
        _backup_original()
        os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CLICKS_JSON)), exist_ok=True)
        with open(OUTPUT_CLICKS_JSON, "w") as f:
            json.dump(save_payload, f, indent=4)

        os.makedirs(collage_dir, exist_ok=True)
        original_raw = _original_raw or {}

        for demo_id, edited_demo in full_state.items():
            if not isinstance(edited_demo, dict):
                continue
            start_frame = edited_demo.get("start_frame", 0)
            img_path = find_image(demo_id, start_frame)
            if img_path is None:
                continue
            try:
                # Before: render the original raw JSON (bboxes or points)
                orig_demo = original_raw.get(demo_id, {})
                before = draw_legacy_bboxes_pil(img_path, orig_demo, REVERSE_MAPPING)
                # After: render edited points + ref_bboxes, then overlay SAM mask outlines
                after = draw_points_pil(img_path, edited_demo, REVERSE_MAPPING,
                                        draw_ref_bbox=True)
                _last_image_key = None  # force re-embed on first object
                for obj in edited_demo.get("objects", []):
                    mask = _predict_mask_for_obj(demo_id, obj)
                    if mask is None:
                        continue
                    try:
                        oid = int(obj.get("id", 0))
                    except (ValueError, TypeError):
                        oid = 0
                    color = hex_to_rgb(PALETTE_HEX[oid % len(PALETTE_HEX)])
                    after = _draw_mask_outline(after, mask, color, width=3)
                collage = make_collage(before, after, demo_id)
                out_path = os.path.join(collage_dir, f"{demo_id}_collage.jpg")
                collage.save(out_path, quality=92)
            except Exception as ex:
                print(f"[collage] {demo_id}: {ex}")

        _state_cache = None
        threading.Timer(0.5, lambda: os._exit(0)).start()
        return jsonify({"ok": True, "output_json": OUTPUT_CLICKS_JSON,
                        "collage_dir": collage_dir})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ---------------------------------------------------------------------------
def main():
    global DATA_DIR, CLICKS_JSON, OUTPUT_CLICKS_JSON, MAPPING, REVERSE_MAPPING, PREDICTOR

    parser = argparse.ArgumentParser(description="Points Editor Web App (SAM-previewed)")
    parser.add_argument("--data_dir", required=True,
                        help="Directory containing demo_N subdirectories")
    parser.add_argument("--clicks_json", default=None,
                        help="Source start_clicks.json (default: {data_dir}/start_clicks.json). "
                             "Bbox or point format both supported.")
    parser.add_argument("--output_clicks_json", default=None,
                        help="Output path (default: same as --clicks_json, "
                             "overwrites it on save; original is one-time backed up "
                             "to start_clicks_gsam_original.json)")
    parser.add_argument("--mapping_json", default=None,
                        help="Optional mapping JSON {class_name: id_str}")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--sam2_ckpt", default="/home/ec2-user/sam2-momasplat/checkpoints/sam2.1_hiera_large.pt")
    parser.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    DATA_DIR           = args.data_dir
    CLICKS_JSON        = args.clicks_json        or os.path.join(DATA_DIR, "start_clicks.json")
    OUTPUT_CLICKS_JSON = args.output_clicks_json or CLICKS_JSON

    if args.mapping_json and os.path.exists(args.mapping_json):
        MAPPING         = json.load(open(args.mapping_json))
        REVERSE_MAPPING = {str(v): k for k, v in MAPPING.items()}

    print(f"Data dir    : {DATA_DIR}")
    print(f"Source JSON : {CLICKS_JSON}")
    print(f"Output JSON : {OUTPUT_CLICKS_JSON}  (original untouched until quit)")
    print(f"Mapping     : {args.mapping_json or '(none)'}")
    print(f"Loading SAM2 ({args.sam2_cfg}) on {args.device} …")
    sam2_model = build_sam2(args.sam2_cfg, args.sam2_ckpt, device=args.device)
    PREDICTOR = SAM2ImagePredictor(sam2_model)
    print(f"SAM2 ready.")
    print(f"Browser     : http://localhost:{args.port}")

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=False)


if __name__ == "__main__":
    main()
