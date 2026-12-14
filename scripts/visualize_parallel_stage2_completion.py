"""Build a browser viewer for the exact saved ground, radar, and fused points."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from models.radar_lidar_stage2.ground_range_geometry import in_roi, voxel_keys


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage II reconstruction samples</title>
<style>
:root{color-scheme:dark;--background:#0d141e;--panel:#172231;--line:#34465b;--text:#eff4fa;--muted:#aebfd2}
*{box-sizing:border-box}
body{margin:0;background:var(--background);color:var(--text);font:15px/1.45 system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:20px clamp(12px,3vw,36px)}
h1{font-size:clamp(23px,3vw,34px);letter-spacing:-.03em;margin:0 0 12px}
button,select{background:var(--panel);color:inherit;border:1px solid var(--line);border-radius:8px;padding:7px 10px;font:inherit}
button{cursor:pointer} button:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #6ccfb5}
.toolbar,.layers,.footer{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:10px 0}
.layers{padding:10px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
.layers label{display:flex;gap:5px;align-items:center;white-space:nowrap;cursor:pointer}
.layers i{height:9px;width:9px;border-radius:3px;background:var(--color)}
canvas{display:block;width:100%;height:65vh;min-height:320px;background:#080f18;touch-action:none;cursor:grab;border:1px solid var(--line);border-radius:9px}
canvas:active{cursor:grabbing}
a{color:#90c7ff} .footer{color:var(--muted);justify-content:space-between}
#status{color:var(--muted);margin:7px 0;min-height:1.55em;font-variant-numeric:tabular-nums}
</style>
<main>
  <h1>Stage II reconstruction samples</h1>
  <div class="toolbar">
    <label for="frame">Test frame</label><select id="frame"></select>
    <button id="prev" type="button">Previous</button><button id="next" type="button">Next</button>
    <button id="reset" type="button">Reset camera</button>
  </div>
  <div id="layers" class="layers" aria-label="Visible point clouds"></div>
  <p id="status" role="status"></p>
  <canvas id="view" aria-label="Interactive 3D LiDAR and reconstruction points"></canvas>
  <div class="footer"><span>Drag to rotate. Shift-drag to pan. Scroll to zoom.</span><a id="download" hidden>Download sample NPZ</a></div>
</main>
<script id="catalog" type="application/json">__CATALOG__</script>
<script>
const $ = id => document.getElementById(id);
const samples = JSON.parse($('catalog').textContent);
const layers = [
  ['faulty', 'Faulty LiDAR', '#82baff', true],
  ['ground', 'Ground diffusion', '#58e5b3', true],
  ['radar', 'Radar diffusion', '#ffa955', true],
  ['clean', 'Clean LiDAR', '#cfdae5', false],
];
const checks = {};
for (const [id, label, color, shown] of layers) {
  const control = document.createElement('label');
  const input = document.createElement('input');
  const swatch = document.createElement('i');
  swatch.style.setProperty('--color', color);
  input.type = 'checkbox'; input.id = id; input.checked = shown;
  checks[id] = input;
  control.append(input, swatch, document.createTextNode(label));
  $('layers').append(control);
  input.addEventListener('change', redraw);
}
const select = $('frame'), canvas = $('view'), ctx = canvas.getContext('2d');
const initial = {yaw: -.65, pitch: .47, zoom: 1, x: 0, y: 0};
const camera = {...initial};
let active = null, loadId = 0, queued = false, pointer = null;

function xyz(encoded) {
  const bytes = atob(encoded), packed = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) packed[i] = bytes.charCodeAt(i);
  return new Float32Array(packed.buffer);
}

async function loadFrame() {
  const index = Number(select.value), sample = samples[index], id = ++loadId;
  $('prev').disabled = index === 0;
  $('next').disabled = index === samples.length - 1;
  $('status').textContent = 'Loading frame ' + sample.frame + '…';
  $('download').hidden = true;
  active = null;
  redraw();
  try {
    const response = await fetch(sample.file);
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    if (id !== loadId) return;
    active = {points: Object.fromEntries(layers.map(([key]) => [key, xyz(data[key])])),
              radarUnique: data.radar_unique};
    $('status').textContent = [
      (active.points.ground.length / 3).toLocaleString() + ' ground additions',
      (active.points.radar.length / 3).toLocaleString() + ' radar additions',
      (active.points.ground.length / 3 + active.radarUnique).toLocaleString() + ' fused additions',
    ].join(' · ');
    $('download').href = sample.npz;
    $('download').hidden = false;
    redraw();
  } catch (error) {
    if (id === loadId) $('status').textContent = 'Could not load frame ' + sample.frame + '. ' + error.message;
  }
}

function draw() {
  queued = false;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(w * ratio), pixelHeight = Math.round(h * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth; canvas.height = pixelHeight;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!active) return;
  const scale = Math.min(w, h) * .91 * camera.zoom / 46;
  const cosYaw = Math.cos(camera.yaw), sinYaw = Math.sin(camera.yaw);
  const cosPitch = Math.cos(camera.pitch), sinPitch = Math.sin(camera.pitch);
  const drawingOrder = ['clean', 'ground_truth', 'non_ground_truth', 'combined',
    'faulty', 'radar_input', 'ground', 'radar', 'radar_leakage', 'shared_xyz'];
  for (const key of drawingOrder) {
    const layer = layers.find(([id]) => id === key);
    if (!layer) continue;
    const [id, , color] = layer;
    if (!checks[id].checked) continue;
    const points = active.points[id];
    const end = id === 'radar' && checks.ground.checked ? 3 * active.radarUnique : points.length;
    const size = id === 'shared_xyz' ? 3.5 :
      (['ground', 'radar', 'radar_input', 'radar_leakage'].includes(id) ? 2.5 : 1.4);
    ctx.fillStyle = color;
    for (let i = 0; i < end; i += 3) {
      const x = points[i] - 16, y = points[i + 1], z = points[i + 2];
      const px = w / 2 + camera.x + scale * (cosYaw * x - sinYaw * y);
      const py = h / 2 + camera.y - scale * (cosPitch * z - sinPitch * (sinYaw * x + cosYaw * y));
      if (px >= 0 && px <= w && py >= 0 && py <= h) ctx.fillRect(px - size/2, py - size/2, size, size);
    }
  }
}

function redraw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(draw);
}

canvas.addEventListener('pointerdown', event => {
  canvas.setPointerCapture(event.pointerId);
  pointer = [event.clientX, event.clientY];
});
canvas.addEventListener('pointermove', event => {
  if (!pointer) return;
  const dx = event.clientX - pointer[0], dy = event.clientY - pointer[1];
  pointer = [event.clientX, event.clientY];
  if (event.shiftKey) {camera.x += dx; camera.y += dy;}
  else {camera.yaw += dx * .008; camera.pitch = Math.max(-1.55, Math.min(1.55, camera.pitch + dy * .008));}
  redraw();
});
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(type, () => {pointer = null;});
}
canvas.addEventListener('wheel', event => {
  event.preventDefault();
  camera.zoom = Math.max(.25, Math.min(30, camera.zoom * Math.exp(-event.deltaY * .001)));
  redraw();
}, {passive: false});
$('reset').onclick = () => {Object.assign(camera, initial); redraw();};
$('prev').onclick = () => {select.selectedIndex--; loadFrame();};
$('next').onclick = () => {select.selectedIndex++; loadFrame();};
window.addEventListener('resize', redraw);
select.replaceChildren(...samples.map((sample, i) => new Option(sample.frame + ' · ' + sample.fault, i)));
select.addEventListener('change', loadFrame);
loadFrame();
</script></html>'''


def _encoded(xyz: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(xyz, dtype="<f4")).decode("ascii")


def write_viewer(sample_report: Path, fault_manifest: Path) -> int:
    root = sample_report.parent
    pools = root / "frames"
    pools.mkdir(exist_ok=True)
    result = json.loads(sample_report.read_text(encoding="utf-8"))
    sources = result["splits"]["test"]["samples"]
    if not sources or len(sources) != len(result["frame_ids"]):
        raise ValueError("Every selected test frame must have an exported sample")
    faults = json.loads(fault_manifest.read_text(encoding="utf-8"))["frame_faults"]
    catalog = []
    for frame, relative in zip(result["frame_ids"], sources):
        if Path(relative).stem != frame:
            raise ValueError(f"Sample order and selected frames differ at {frame}")
        filename = f"frames/{frame}.json"
        with np.load(root / relative, allow_pickle=False) as data:
            faulty = data["faulty_xyz"]
            clean = data["clean_xyz"]
            ground = data["ground_added_xyz"]
            radar = data["radar_added_xyz"]
            keys = np.concatenate((voxel_keys(ground), voxel_keys(radar)))
            # Use exactly the evaluator's ground-first voxel union. With the
            # ground layer hidden, the radar layer shows its full solo output.
            _, first = np.unique(keys, axis=0, return_index=True)
            shared = np.ones(len(radar), dtype=bool)
            shared[first[first >= len(ground)] - len(ground)] = False
            radar_only = radar[~shared]
            if not np.array_equal(np.concatenate((ground, radar_only)), data["combined_added_xyz"]):
                raise ValueError(f"Viewer merge differs from the scored fusion on {frame}")
            payload = {"faulty": _encoded(faulty[in_roi(faulty)]),
                       "clean": _encoded(clean[in_roi(clean)]), "ground": _encoded(ground),
                       "radar": _encoded(np.concatenate((radar_only, radar[shared]))),
                       "radar_unique": len(radar_only)}
        (root / filename).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        catalog.append({"frame": frame, "fault": faults[frame].rsplit("_", 1)[-1] + "% partial loss",
                        "file": filename, "npz": relative})
    page = PAGE.replace("__CATALOG__", json.dumps(catalog).replace("<", "\\u003c"))
    (root / "index.html").write_text(page, encoding="utf-8")
    return len(catalog)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-report", type=Path, required=True)
    parser.add_argument("--fault-manifest", type=Path, required=True)
    args = parser.parse_args()
    count = write_viewer(args.sample_report, args.fault_manifest)
    print(f"Viewer contains {count} test samples: {args.sample_report.parent / 'index.html'}")


if __name__ == "__main__":
    main()
