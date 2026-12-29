"""Generate a portable, dependency-free HTML viewer for a two-dimensional embedding."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def write_html(
    path: Path,
    coordinates,
    labels: Sequence[str],
    sample_ids: Sequence[str],
    *,
    title: str,
    method: str,
    colors: Mapping[str, str],
    metadata: Mapping[str, Any],
) -> None:
    """Write a standalone report. All IDs and supplied metadata are embedded in the file."""
    if not len(coordinates) or len(coordinates) != len(labels) or len(labels) != len(sample_ids):
        raise ValueError("Provide one label and sample ID per point and at least one point.")
    counts = Counter(map(str, labels))
    ordered = [key for key in colors if key in counts]
    indices = {label: i for i, label in enumerate(ordered)}
    data = {
        "title": str(title),
        "method": str(method),
        "metadata": dict(metadata),
        "classes": [[key, colors[key], counts[key]] for key in ordered],
        "points": [
            [float(x), float(y), indices[str(label)], str(sid)]
            for (x, y), label, sid in zip(coordinates, labels, sample_ids, strict=True)
        ],
    }
    # The HTML parser recognizes closing tags even inside non-executable script elements.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    Path(path).write_text(
        _HTML.replace("__DATA__", payload.replace("<", r"\u003c")), encoding="utf-8"
    )


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>ReprScope</title>
<style>
:root {color-scheme:light; --line:#dce2e9; --ink:#162433; --muted:#586a7e; --accent:#2753bb}
* {box-sizing:border-box}
body {margin:0; background:#f4f6f8; color:var(--ink);
      font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; font-variant-numeric:tabular-nums}
main {width:min(96%,1580px); margin:0 auto; padding:24px 12px}
header,.row,.tools,label {display:flex; align-items:center; gap:12px}
header,.row {justify-content:space-between}
header {margin-bottom:20px; flex-wrap:wrap}
.brand {display:flex; align-items:center; gap:8px; font-size:14px; font-weight:700}
.brand span {color:var(--muted); font-weight:450; margin-left:4px}
h1 {font-size:clamp(21px,2.2vw,32px); line-height:1.2; letter-spacing:-.035em;
    margin:10px 0 0; overflow-wrap:anywhere}
h2 {margin:0; font-size:16px; letter-spacing:-.02em}
button,input {font:inherit; color:inherit; border:1px solid #ced7e1; border-radius:7px; background:white}
button {padding:8px 13px; font-weight:550; cursor:pointer}
button:hover,label:hover {background:#eef3fa}
button:disabled {opacity:.5; cursor:default}
button:focus-visible,input:focus-visible,canvas:focus-visible {outline:3px solid #74a1ff; outline-offset:-2px}
.primary {background:var(--accent); border-color:var(--accent); color:white}
.primary:hover {background:#1f469f}
input[type=search] {padding:8px 11px; min-width:0; width:100%; font-size:14px}
.shell {background:white; border-radius:14px; border:1px solid var(--line); overflow:hidden;
        box-shadow:0 4px 18px #23395406; display:grid; grid-template-columns:minmax(0,1fr) 280px;
        height:clamp(490px,calc(100vh - 152px),1150px)}
section,aside {display:flex; flex-direction:column; min-height:0; min-width:0}
section>.row {padding:14px 18px; border-bottom:1px solid var(--line)}
#search {max-width:280px}
small,.sub {font-size:13px; color:var(--muted)}
#stage {position:relative; flex:1; min-height:0; overflow:hidden}
canvas {display:block; width:100%; height:100%; cursor:crosshair; touch-action:none}
canvas:active {cursor:grabbing}
#empty {position:absolute; top:44%; left:10%; width:80%; pointer-events:none; text-align:center}
#tip {position:absolute; pointer-events:none; max-width:min(310px,90%); padding:10px 14px;
      background:#142335f5; color:white; border-radius:8px; box-shadow:0 4px 16px #1524361c;
      overflow-wrap:anywhere; font-weight:550; white-space:pre-line; max-height:90%; overflow:hidden}
#tip small {color:#d1deef; display:block; margin-top:4px}
#ring {position:absolute; width:18px; height:18px; border:2px solid #162433; border-radius:50%;
       box-shadow:0 0 0 2px white; transform:translate(-50%,-50%); pointer-events:none}
footer {display:flex; justify-content:space-between; align-items:center; padding:10px 16px;
        gap:12px; border-top:1px solid var(--line)}
.tools {gap:7px}
.tools button {padding:5px 10px}
#plus,#minus {font-size:18px; line-height:1.1; min-width:33px}
#scale {min-width:48px; text-align:center}
aside {border-left:1px solid var(--line); padding:17px 14px 8px; gap:12px}
aside .row {margin:0 4px}
aside button {color:var(--accent); padding:4px 7px; border:none}
#legend {overflow:auto; overscroll-behavior:contain; flex:1}
label {padding:8px; gap:9px; cursor:pointer; border-radius:6px; content-visibility:auto;
       contain-intrinsic-size:auto 38px}
label span {flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
label i {width:11px; height:11px; border-radius:50%; flex-shrink:0}
label input {margin:0; accent-color:var(--accent); width:15px; height:15px; flex-shrink:0}
label input:not(:checked)~* {opacity:.55}
dialog {width:min(600px,95%); max-height:80vh; padding:22px; color:inherit; border:0; border-radius:12px}
dialog::backdrop {background:#12203270}
dt {font-weight:600; margin-top:12px}
dd {margin:3px 0; color:var(--muted); white-space:pre-wrap}
dl {overflow-wrap:anywhere}
@media(max-width:800px) {
  main {padding:16px 4px}
  .shell {display:block; height:auto}
  section {height:max(460px,68vh)}
  aside {border:0; border-top:1px solid var(--line)}
  #legend {max-height:300px; flex:auto}
  section>.row {padding:12px; flex-wrap:wrap}
  #search {max-width:100%; width:100%; flex:1 1 140px}
  footer {flex-wrap:wrap; padding:9px 12px; gap:6px}
  header {margin-bottom:14px}
}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <div class="brand">
        <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true" fill="#2753bb">
          <circle cx="5" cy="8" r="3"/><circle cx="12" cy="4" r="2"/><circle cx="12" cy="13" r="4"/>
          <circle cx="20" cy="9" r="2.5"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="20" r="3"/>
        </svg>
        ReprScope <span id="summary"></span>
      </div>
      <h1 id="title"></h1>
    </div>
    <div class="tools">
      <button id="details">Run details</button>
      <button id="download" class="primary" title="Export only the points in view">Export visible CSV</button>
    </div>
  </header>
  <div class="shell">
    <section aria-label="Embedding">
      <div class="row">
        <div id="count" role="status"></div>
        <input type="search" id="search" placeholder="Find a sample ID" aria-label="Filter by sample ID">
      </div>
      <div id="stage">
        <canvas tabindex="0" aria-label="Scatter plot. Arrow keys pan, plus and minus zoom, brackets step through samples, Escape clears the selection."></canvas>
        <div id="empty" hidden></div>
        <div id="ring" hidden></div><div id="tip" role="status" hidden></div>
      </div>
      <footer>
        <small>Drag to pan · Scroll to zoom · Select a point to pin</small>
        <div class="tools">
          <button id="minus" aria-label="Zoom out">−</button>
          <small id="scale"></small>
          <button id="plus" aria-label="Zoom in">+</button>
          <button id="fit" title="Fit the entire embedding">Fit</button>
          <button id="reset" title="Reset all filters and the view">Reset</button>
        </div>
      </footer>
    </section>
    <aside aria-label="Class filters">
      <div class="row">
        <h2>Classes <small id="total"></small></h2>
        <div><button id="all">All</button><button id="none">None</button></div>
      </div>
      <input type="search" id="filter" aria-label="Find a class" placeholder="Find a class">
      <div id="legend"></div>
    </aside>
  </div>
  <dialog aria-labelledby="run-title">
    <div class="row"><h2 id="run-title">Run details</h2><button id="close">Close</button></div>
    <dl></dl>
  </dialog>
  <noscript>Enable JavaScript to explore this embedding.</noscript>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const byId = id => document.getElementById(id);
const {title,method,metadata,classes,points} = JSON.parse(byId('data').textContent);
const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d');
const tip = byId('tip'), ring = byId('ring'), dialog = document.querySelector('dialog');
const fmt = n => n.toLocaleString('en-US');
document.title = title + ' · ReprScope';
byId('title').textContent = title;
byId('summary').textContent = method + '  /  ' + fmt(points.length) + (points.length===1?' sample':' samples');
byId('total').textContent = fmt(classes.length);
byId('details').onclick = () => dialog.showModal();
byId('close').onclick = () => dialog.close();
for (const [key,value] of [['Method',method], ...Object.entries(metadata)]) {
  const term = document.createElement('dt'), description = document.createElement('dd');
  term.textContent = key;
  description.textContent = typeof value==='string' ? value : JSON.stringify(value,null,2);
  dialog.querySelector('dl').append(term,description);
}

// Keep scale identical on both axes, including for constant or one-dimensional data.
let xmin=Infinity, xmax=-Infinity, ymin=Infinity, ymax=-Infinity;
for (const [x,y] of points) {
  xmin=Math.min(xmin,x); xmax=Math.max(xmax,x); ymin=Math.min(ymin,y); ymax=Math.max(ymax,y);
}
let width, height, scale, zoom=1, cx=(xmin+xmax)/2, cy=(ymin+ymax)/2;
let visible=[], pinned=null, dragging=null, query='', frame;
const enabled=classes.map(()=>true);
const px=x=>width/2+(x-cx)*scale, py=y=>height/2-(y-cy)*scale;
function show(point) {
  tip.hidden=ring.hidden=!point;
  if (!point) return;
  const [x,y,k,id]=point, sx=px(x), sy=py(y);
  ring.style.left=sx+'px'; ring.style.top=sy+'px';
  tip.textContent=id;
  const detail=document.createElement('small');
  detail.textContent=classes[k][0]+'   ·   '+x.toFixed(3)+', '+y.toFixed(3);
  tip.append(detail);
  tip.style.left=Math.max(4, sx+tip.offsetWidth+20>width ? sx-tip.offsetWidth-14 : sx+14)+'px';
  tip.style.top=Math.max(4,Math.min(height-tip.offsetHeight-4,sy-22))+'px';
}
function draw() {
  const dpr=window.devicePixelRatio||1;
  width=canvas.clientWidth; height=canvas.clientHeight;
  if (width<2 || height<2) return;
  const w=Math.round(width*dpr), h=Math.round(height*dpr);
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,width,height);
  const fit=Math.min((width*.9)/(xmax-xmin),(height*.9)/(ymax-ymin));
  scale=(Number.isFinite(fit)?fit:1)*zoom;
  visible=[];
  let matched=0;
  for (const point of points) {
    const [x,y,k,id]=point;
    if (!enabled[k] || (query && !id.toLowerCase().includes(query))) continue;
    matched++;
    if (px(x)>=0 && px(x)<=width && py(y)>=0 && py(y)<=height) visible.push(point);
  }
  const radius=Math.min(5.5,Math.max(2,.17*Math.sqrt(width*height/visible.length)));
  ctx.lineWidth=.65; ctx.strokeStyle='#ffffffb5'; ctx.globalAlpha=.84;
  for (const [x,y,k] of visible) {
    ctx.fillStyle=classes[k][1]; ctx.beginPath(); ctx.arc(px(x),py(y),radius,0,2*Math.PI);
    ctx.fill(); if (radius>2.5) ctx.stroke();
  }
  byId('count').textContent=fmt(visible.length)+' of '+fmt(points.length)+' visible';
  byId('scale').textContent=Math.round(zoom*100)+'%';
  byId('empty').hidden=visible.length>0;
  byId('empty').textContent=matched?'No points in view. Use Fit to recenter.':'No matches. Try another ID or select a class.';
  byId('download').disabled=!visible.length;
  if (!visible.includes(pinned)) pinned=null;
  show(pinned);
}
function update() { cancelAnimationFrame(frame); frame=requestAnimationFrame(draw); }
function fit() { cx=(xmin+xmax)/2; cy=(ymin+ymax)/2; zoom=1; pinned=null; update(); }
function magnify(factor,x=width/2,y=height/2) {
  const next=Math.max(.25,Math.min(128,zoom*factor));
  cx+=(x-width/2)*(1-zoom/next)/scale;
  cy-=(y-height/2)*(1-zoom/next)/scale;
  scale*=next/zoom; zoom=next; update();
}
function nearest(x,y) {
  let best=14**2, result=null;
  for (const point of visible) {
    const d=(x-px(point[0]))**2+(y-py(point[1]))**2;
    if (d<=best) { best=d; result=point; }
  }
  return result;
}
canvas.onwheel=e=>{
  e.preventDefault();
  magnify(Math.exp(-e.deltaY*(e.deltaMode ? .04 : .002)),e.offsetX,e.offsetY);
};
canvas.onpointerdown=e=>{
  if (!e.isPrimary || e.button!==0) return;
  canvas.setPointerCapture(e.pointerId);
  dragging={x:e.clientX,y:e.clientY,cx,cy,moved:false};
};
canvas.onpointermove=e=>{
  if (!e.isPrimary) return;
  if (!dragging) {
    if (!pinned) show(nearest(e.offsetX,e.offsetY));
    return;
  }
  const dx=e.clientX-dragging.x, dy=e.clientY-dragging.y;
  if (Math.hypot(dx,dy)>3) dragging.moved=true;
  if (dragging.moved) { cx=dragging.cx-dx/scale; cy=dragging.cy+dy/scale; update(); }
};
canvas.onpointerup=e=>{
  if (!e.isPrimary || !dragging) return;
  if (!dragging.moved) {
    const point=nearest(e.offsetX,e.offsetY);
    pinned=point===pinned?null:point; show(pinned);
  }
  dragging=null;
};
canvas.onpointercancel=()=>{ dragging=null; };
canvas.onpointerleave=()=>show(pinned);
canvas.onkeydown=e=>{
  switch(e.key) {
    case 'ArrowLeft': cx-=40/scale; break;
    case 'ArrowRight': cx+=40/scale; break;
    case 'ArrowUp': cy+=40/scale; break;
    case 'ArrowDown': cy-=40/scale; break;
    case '=': case '+': magnify(1.25); break;
    case '-': magnify(.8); break;
    case 'Escape': pinned=null; break;
    case '[': case ']':
      if (visible.length) {
        const i=pinned?visible.indexOf(pinned):(e.key==='['?0:-1);
        pinned=visible[(i+(e.key==='['?-1:1)+visible.length)%visible.length];
      }
      break;
    default: return;
  }
  e.preventDefault(); update();
};
byId('fit').onclick=fit;
byId('plus').onclick=()=>magnify(1.5);
byId('minus').onclick=()=>magnify(1/1.5);
byId('search').oninput=e=>{ query=e.target.value.trim().toLowerCase(); update(); };

// Build class rows with text nodes. Class names and sample IDs may contain arbitrary text.
function legend() {
  const fragment=document.createDocumentFragment(), filter=byId('filter').value.toLowerCase();
  classes.forEach(([name,color,count],k)=>{
    if (!name.toLowerCase().includes(filter)) return;
    const row=document.createElement('label'), box=document.createElement('input');
    const swatch=document.createElement('i'), text=document.createElement('span'), n=document.createElement('small');
    box.type='checkbox'; box.checked=enabled[k];
    box.onchange=()=>{ enabled[k]=box.checked; update(); };
    text.textContent=name; row.title=name; n.textContent=fmt(count);
    swatch.style.backgroundColor=color;
    row.append(box,swatch,text,n); fragment.append(row);
  });
  byId('legend').replaceChildren(fragment);
}
byId('filter').hidden=classes.length<12;
byId('filter').oninput=legend;
byId('all').onclick=()=>{ enabled.fill(true); legend(); update(); };
byId('none').onclick=()=>{ enabled.fill(false); legend(); update(); };
byId('reset').onclick=()=>{
  enabled.fill(true); query=byId('search').value=byId('filter').value=''; legend(); fit();
};

// Neutralize spreadsheet formulas in text columns while retaining numeric coordinates.
function csvText(value) {
  if (/^\s*[=+@-]|^[\t\r\n]/.test(value)) value="'"+value;
  return '"'+value.replace(/"/g,'""')+'"';
}
byId('download').onclick=()=>{
  const rows=visible.map(([x,y,k,id])=>[csvText(id),csvText(classes[k][0]),x,y].join(','));
  const blob=new Blob(['\uFEFFsample_id,label,x,y\r\n',rows.join('\r\n')],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob); a.download='reprscope-visible.csv'; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
legend(); draw();
new ResizeObserver(update).observe(byId('stage'));
</script>
</body>
</html>
"""
