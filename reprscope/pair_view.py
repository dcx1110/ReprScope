"""Linked offline inspection of two aligned representations."""

import json
from pathlib import Path

import numpy as np


def write_pair(path: Path, left, right, neighbors, overlap, *, data, colors, names, title, method):
    """All neighbor indices refer to the shared sample order, before projection."""
    payload = json.dumps(
        {
            "title": title,
            "names": names,
            "method": method,
            "ids": data.ids.tolist(),
            "labels": data.labels.tolist(),
            "colors": [colors[label] for label in data.labels],
            "coords": [left.tolist(), right.tolist()],
            "neighbors": [v.tolist() for v in neighbors],
            "overlap": overlap.tolist(),
            "ranking": np.argsort(overlap, kind="stable").tolist(),
        },
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    path.write_text(_PAGE.replace("__DATA__", payload), encoding="utf-8")


_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline'">
<title>ReprScope comparison</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6f8;color:#162433;font:14px/1.45 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(96%,1580px);margin:auto;padding:24px 12px}
header,.tools,.legend,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}
header{margin-bottom:20px}
header b{color:#2753bb}
header span,small,.legend{color:#52657c}
small{font-size:13px}
h1,h2,p{margin:0;overflow-wrap:anywhere}
h1{font-size:clamp(21px,2.2vw,32px);letter-spacing:-.035em;margin-top:6px}
h2{font-size:17px;letter-spacing:-.02em}
input,button{font:inherit;color:inherit;background:white;border:1px solid #ced7e1;border-radius:7px;padding:8px 12px}
input{min-width:0;flex:1;width:210px}
button{font-weight:550;cursor:pointer}
button:hover{background:#edf2fc}
#next{color:white;background:#2753bb;border-color:#2753bb}
#next:hover{background:#1f469f}
.grid{display:grid;gap:16px;grid-template-columns:1fr 1fr}
section,footer{background:white;border:1px solid #dce2e9;border-radius:14px;overflow:hidden;min-width:0}
.row{padding:15px 18px;border-bottom:1px solid #e4e9ef}
canvas{display:block;width:100%;height:clamp(300px,calc(100vh - 365px),720px);cursor:crosshair}
footer{margin-top:16px;padding:16px 20px}
.legend{font-size:13px;gap:18px;margin-top:12px}
.legend i{display:inline-block;width:12px;height:12px;vertical-align:-1px;border:2.5px solid currentColor;border-radius:50%;margin-right:6px}
#focus{font-size:16px;font-weight:650;overflow-wrap:anywhere}
#note{display:block;margin-top:12px}
#lists:not(:empty){display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:12px}
#lists b{display:block;overflow-wrap:anywhere;font-size:13px}
#lists button{margin:5px 4px 0 0;color:#304660;font-size:13px;padding:2px 7px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#lists button:hover{color:#2753bb;border-color:#2753bb}
@media(max-width:760px){
  main{padding:14px 3px}
  .grid,#lists:not(:empty){grid-template-columns:1fr;gap:9px}
  canvas{height:32vh;min-height:200px}
  .tools{width:100%;gap:5px}
  button,input{padding:7px 8px;font-size:13px}
  .row{padding:9px 13px}
  .legend{gap:8px}
  footer{margin-top:9px;padding:12px}
}
</style></head>
<body><main>
<header><div><b>ReprScope</b> &nbsp; <span id="summary"></span><h1></h1></div>
<div class="tools">
<input type="search" id="query" placeholder="Find a sample ID" aria-label="Find a sample ID" list="choices"><datalist id="choices"></datalist>
<button id="next" title="Cycle through samples starting with the least neighbor overlap">Lowest overlap ↓</button>
<button id="clear">Reset</button></div></header>
<div class="grid">
<section><div class="row"><h2></h2><small></small></div><canvas aria-label="First embedding"></canvas></section>
<section><div class="row"><h2></h2><small></small></div><canvas aria-label="Second embedding"></canvas></section>
</div>
<footer>
<div id="focus" role="status"></div>
<div class="legend"><span><i style="color:#13253c"></i>Selected sample</span>
<span><i style="color:#05856e"></i>Neighbor in both models</span>
<span><i style="color:#d36716"></i>Neighbor in this model only</span></div>
<div id="lists"></div><small id="note"></small>
</footer>
</main>
<script type="application/json" id="points">__DATA__</script>
<script>
'use strict';
const {title,names,method,ids,labels,colors,coords,neighbors,overlap,ranking}=JSON.parse(document.querySelector('#points').textContent);
const q=document.querySelector('#query'), focusText=document.querySelector('#focus'), views=[...document.querySelectorAll('canvas')];
const k=neighbors[0][0].length, n=ids.length, loc=[[],[]], avg=overlap.reduce((x,y)=>x+y)/n;
document.title=title+' · ReprScope';
document.querySelector('h1').textContent=title;
document.querySelector('#summary').textContent=n.toLocaleString('en-US')+' paired samples  /  '+(avg*100).toFixed(1)+'% mean overlap';
document.querySelector('#note').textContent='Each '+method+' map is fitted separately. Rings show the '+k+' nearest samples in the original feature space. Distances between the two panels have no meaning.';
document.querySelectorAll('section h2').forEach((h,r)=>h.textContent=names[r]);
document.querySelectorAll('section small').forEach(t=>t.textContent=method+'  /  '+new Set(labels).size+' classes');
const bounds=coords.map(ps=>{
  let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
  for (const [x,y] of ps){ x0=Math.min(x,x0); y0=Math.min(y,y0); x1=Math.max(x,x1); y1=Math.max(y,y1); }
  return [(x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0];
});
let pinned=-1, hover=-1, rank=0, frame;
function draw(){
  const id=pinned>=0?pinned:hover;
  const selected=id>=0?neighbors.map(ns=>new Set(ns[id])):null;
  views.forEach((canvas,r)=>{
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
    const ctx=canvas.getContext('2d');
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr); ctx.scale(dpr,dpr);
    const [cx,cy,dx,dy]=bounds[r],s=.87*Math.min(w/(dx||1),h/(dy||1));
    const rad=Math.min(5,Math.max(1.8,.15*Math.sqrt(w*h/n)));
    const ps=loc[r]=coords[r].map(([x,y])=>[w/2+(x-cx)*s,h/2-(y-cy)*s]);
    function dot(i,a,fill,stroke,lw){
      ctx.beginPath();ctx.arc(ps[i][0],ps[i][1],a,0,Math.PI*2);
      ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=lw;ctx.stroke();
    }
    ctx.globalAlpha=id<0 ? .85 : .20;
    for(let i=0;i<n;i++) dot(i,rad,colors[i],'#ffffff',.55);
    ctx.globalAlpha=1;
    if(selected){
      for (const i of selected[r]){
        const line=selected[1-r].has(i)?'#05856e':'#d36716';
        dot(i,rad+1.4,'white',line,2.2);dot(i,rad*.6,colors[i],'white',.4);
      }
      dot(id,rad+5,'white','#13253c',2.7);dot(id,rad+1,colors[id],'white',1.5);
    }
  });
  const lists=document.querySelector('#lists');lists.replaceChildren();
  if(pinned>=0){
    const groups=[
      [...selected[0]].filter(i=>selected[1].has(i)),
      ...selected.map((ns,r)=>[...ns].filter(i=>!selected[1-r].has(i)))
    ];
    groups.forEach((group,r)=>{
      const box=document.createElement('div'),name=document.createElement('b');
      name.textContent=(r?names[r-1]+' only':'Shared neighbors')+' · '+group.length;
      box.append(name);
      for(const i of group){
        const button=document.createElement('button');button.textContent=ids[i];
        button.title=ids[i]+' · Class '+labels[i];button.onclick=()=>pin(i);box.append(button);
      }
      lists.append(box);
    });
  }
  focusText.textContent=id<0?(q.value?'No matching sample':'Hover over a point to locate it in both models. Click to pin it.'):
    ids[id]+'   ·   Class '+labels[id]+'   ·   '+Math.round(k*overlap[id])+' of '+k+' neighbors in common';
}
function update(){cancelAnimationFrame(frame);frame=requestAnimationFrame(draw)}
function nearest(e,r){
  let best=196, index=-1;
  loc[r].forEach(([x,y],i)=>{const d=(e.offsetX-x)**2+(e.offsetY-y)**2;if(d<best){best=d;index=i}});
  return index;
}
function pin(i){pinned=i;hover=-1;q.value=i<0?'':ids[i];update()}
views.forEach((canvas,r)=>{
  canvas.onpointermove=e=>{if(pinned<0){const i=nearest(e,r);if(i!==hover){hover=i;update()}}};
  canvas.onpointerleave=()=>{hover=-1;update()};
  canvas.onclick=e=>{const i=nearest(e,r);pin(pinned===i?-1:i)};
});
q.oninput=()=>{
  const needle=q.value.toLowerCase(),list=document.querySelector('#choices');
  let found=-1;hover=-1;list.replaceChildren();
  if(needle) ids.forEach((id,i)=>{
    if(!id.toLowerCase().includes(needle))return;
    if(found<0||id===q.value) found=i;
    if(list.children.length<20){const opt=document.createElement('option');opt.value=id;list.append(opt)}
  });
  pinned=found;update();
};
document.querySelector('#next').onclick=()=>{pin(ranking[rank++%n]);document.querySelector('#next').textContent='Next lowest ↓'};
function reset(){pin(-1);rank=0;document.querySelector('#next').textContent='Lowest overlap ↓'}
document.querySelector('#clear').onclick=reset;
document.onkeydown=e=>{if(e.key==='Escape')reset()};
draw();new ResizeObserver(update).observe(views[0]);
</script></body></html>
"""
