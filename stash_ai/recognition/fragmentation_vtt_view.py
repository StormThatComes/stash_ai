"""Offline viewer for the explicitly projected Solver Builder cue data."""
import json

from .inspection_overlays import SKELETON
from .pose_anchor_rules import POINTS


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c').encode()


HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Solver Builder · VTT diagrams</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--line:#314152;--muted:#aec1d0;--accent:#65e8d0}
body{max-width:1480px;margin:auto;padding:clamp(12px,2.4vw,36px);background:#101820;color:#eef6fc;
 font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.03em}h2{font-size:18px}
header,nav,.row,#layers{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:16px}
a,strong{color:var(--accent)}a:hover{color:white}small,p{color:var(--muted)}
small{font-size:13px}b{font-weight:620}.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase}
button,select,input{font:inherit;color:inherit;background:#1a2936;padding:7px 10px;border:1px solid #405669;
 border-radius:7px;max-width:100%;accent-color:var(--accent)}
button,label,select,input[type=range]{cursor:pointer}
button:hover,button[aria-pressed=true]{border-color:var(--accent);color:var(--accent)}
button:disabled{opacity:.4;cursor:default}
section,article,.scroll{background:#17232e;border:1px solid var(--line);border-radius:11px}
section,article{padding:14px}article+article{margin-top:10px}
.scroll{overflow:auto;margin-top:12px}table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{padding:10px 16px;text-align:right}td:first-child,th:first-child{text-align:left}
tr+tr,tbody tr{border-top:1px solid var(--line)}th{color:var(--muted);font-size:13px}
tbody tr:hover{background:#1d3040}nav{margin:14px 0}
#query{flex:1;min-width:140px}#slider{min-width:120px;flex:1;padding:0}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(330px,32%);gap:16px;align-items:start}
#layers{font-size:14px;column-gap:15px;margin-top:12px}label{white-space:nowrap}input[type=checkbox]{vertical-align:middle}
#viewport{overflow:auto;background:#070e16;border-radius:6px;margin:12px 0}
canvas{display:block;width:100%;margin:auto}
#viewport{max-height:70vh}#diagram.fit{max-height:70vh;object-fit:contain}
#cards{min-width:0}article{border-left:4px solid var(--tint);overflow-wrap:anywhere}
article .row{justify-content:space-between;margin-bottom:5px}article b{color:var(--tint)}
article button{font-size:13px;padding:4px 8px}article p{font-size:14px}code{font-size:13px}
summary{cursor:pointer;color:var(--accent);margin-top:6px}details td,details th{padding:5px 7px;font-size:12px}
.warn{color:#ffb88a}#strip{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:7px;margin:14px 0}
#strip button{padding:3px;font-size:13px;overflow:hidden}#strip canvas{border-radius:4px;max-height:110px;object-fit:contain;background:#070e16}
@media(max-width:900px){main{grid-template-columns:1fr}td,th{padding:8px}section{padding:10px}}
@media(max-width:540px){#query{flex-basis:100%;order:3}nav{justify-content:space-between}}
</style>
"""


def index(scenes):
    # Scene selectors were validated as ASCII decimal IDs in fragmentation_history.select.
    rows = []
    for scene in scenes:
        item = scene.get('vtt')
        if not item:
            continue
        cells = ''.join(f'<td>{item.get(k, 0)}</td>' for k in ('cues', 'bodies', 'faces', 'masks', 'empty'))
        rows.append(f'<tr><td><a href="{item["file"]}">Scene {scene["scene"]}</a></td>{cells}</tr>')
    return HEAD + f"""
<header><div><strong class="eyebrow">Solver Builder / Offline report</strong>
<h1>VTT diagrams</h1><p>Open a scene to inspect silhouettes, poses and faces on a blank background.</p></div>
<input type="search" id="find" aria-label="Filter scenes" placeholder="Find scene ID"></header>
<section>{len(rows)} scenes · {len(scenes)-len(rows)} superseded scans omitted
<p>Diagrams contain retained measurements only. Silhouettes, identifiers and timestamps can still be sensitive.</p></section>
<div class="scroll"><table><thead><tr><th>Scene</th><th>Cues</th><th>Poses</th><th>Faces</th><th>Masks</th>
<th>Empty cues</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<script>
const find=document.getElementById('find');
find.oninput=()=>document.querySelectorAll('tbody tr').forEach(row=>row.hidden=!row.cells[0].textContent.includes(find.value.trim()));
</script></html>"""


def header(scene):
    return (HEAD + f"""
<header><div><a href="../vtt.html">← All scenes</a><h1>Scene {scene}</h1></div>
<div><strong class="eyebrow">VTT diagrams</strong><p>Retained measurements only · No source frames</p></div></header>
<nav>
<select id="filter" aria-label="Filter cues">
<option value="all">All cues</option><option value="many">Multiple poses</option>
<option value="unlinked">Unlinked faces or poses</option><option value="held">Withheld or rejected</option>
<option value="missing">Missing masks</option><option value="goal">Builder labels</option>
<option value="empty">Empty cues</option></select>
<input type="search" id="query" placeholder="Cue number, observation, identity or reason" aria-label="Search cues">
<span id="count"></span></nav>
<main><section>
<div class="row"><button id="prev" aria-label="Previous cue">←</button>
<input type="range" min="0" value="0" id="slider" aria-label="Cue position">
<button id="next" aria-label="Next cue">→</button>
<select id="zoom" aria-label="Zoom"><option value="1">Fit</option><option value="2">2×</option><option value="4">4×</option></select></div>
<div id="viewport"><canvas id="diagram" class="fit" aria-label="Cue detection layers"></canvas></div>
<h2 id="title" aria-live="polite"></h2><p id="meta"></p>
<div id="layers"></div><div id="strip"></div>
<small>Colours follow assigned identities where possible. Linked faces share the pose colour.
Squares mark face landmarks. Circles mark pose joints. Dashed boxes show detector input.
Red crosses mark withheld joints. Grey dots show the first pass. Green and red squares mark positive and negative prompts.
Use ← and → to move between cues.</small>
</section><aside id="cards"></aside></main>
<noscript>Enable JavaScript locally to draw the diagrams.</noscript>
<script id="frames" type="application/json">[
""").encode()


FOOTER = ("""
]</script>
<script>
'use strict';
const joints=""" + encode(POINTS).decode() + ", edges=" + encode(SKELETON).decode() + """;
const landmarks=['right eye','left eye','nose','mouth corner 1','mouth corner 2'];
const $=id=>document.getElementById(id);
const frames=JSON.parse($('frames').textContent);
const palette=['#54e7d0','#faab65','#b7a0ff','#78c4ff','#f789bc','#e4df73'];
let list=frames, pos=0, focus=null;
function node(parent,tag,text){
  const n=document.createElement(tag); if(text!==undefined)n.textContent=text; parent.append(n); return n;
}
const layers={};
for(const [key,name,off] of [['mask','Masks'],['pose','Pose boxes'],['detector','Detector boxes'],
  ['dots','Joints'],['bones','Skeleton'],['face','Face boxes'],['marks','Landmarks'],
  ['tags','Labels'],['held','Withheld joints'],['first','First pass',true],['prompts','Mask prompts',true]]){
  const label=node($('layers'),'label'), input=node(label,'input');
  input.type='checkbox';input.checked=!off;label.append(' '+name);layers[key]=input;
  input.onchange=draw;
}
const colors=new Map();
for(const f of frames)for(const s of [...f.bodies,...f.faces]){
  if(s.member&&!colors.has(s.member))colors.set(s.member,palette[colors.size%palette.length]);
}
function shapes(frame){
  const used=new Set();
  const bodies=frame.bodies.map((b,i)=>{
    const owner=b.member||frame.faces.find(f=>f.id===b.face)?.member;
    let color=colors.get(owner);
    if(!color||used.has(color))color=palette.find(c=>!used.has(c))||palette[i%palette.length];
    used.add(color);
    return {...b,name:'P'+(i+1),color};
  });
  const faces=frame.faces.map((f,i)=>{
    const linked=bodies.filter(b=>b.face===f.id), primary=linked.find(b=>!b.historical)||linked[0];
    return {...f,name:'F'+(i+1),color:primary?.color||'#ffe577',isFace:true};
  });
  return [...bodies,...faces];
}
function silhouette(ctx,b){
  const [x,y,right]=b.box, width=right-x;
  ctx.fillStyle=b.color;ctx.globalAlpha=.34;
  let offset=0;
  ctx.beginPath();
  b.mask.runs.forEach((n,i)=>{
    const end=offset+n;
    if(i%2)while(offset<end){
      const col=offset%width, span=Math.min(width-col,end-offset);
      ctx.rect(x+col,y+Math.floor(offset/width),span,1);offset+=span;
    }
    offset=end;
  });
  ctx.fill();ctx.globalAlpha=1;
}
function render(canvas,frame,mini=false){
  const [w,h]=frame.size||[16,9], scale=Math.min((mini?270:1920)/w,(mini?180:1250)/h);
  canvas.width=Math.max(1,Math.round(w*scale)); canvas.height=Math.max(1,Math.round(h*scale));
  const ctx=canvas.getContext('2d'), u=Math.max(w,h)/650;
  ctx.fillStyle='#070e16'; ctx.fillRect(0,0,canvas.width,canvas.height);ctx.scale(scale,scale);
  const items=shapes(frame).filter(s=>mini||!focus||focus.has(s.name));
  const on=key=>layers[key].checked;
  if(on('mask'))for(const s of items)if(s.mask?.runs)silhouette(ctx,s);
  function box(rect,color,dashed=false){
    if(!rect)return;
    const [x,y,r,b]=rect;
    ctx.strokeStyle=color;ctx.lineWidth=u*(dashed?1.2:1.75);ctx.setLineDash(dashed?[5*u,4*u]:[]);
    ctx.strokeRect(x,y,r-x,b-y);ctx.setLineDash([]);
  }
  function dot(p,color,r,square=false){
    const [x,y]=p;ctx.fillStyle=color;ctx.strokeStyle='#071420';ctx.lineWidth=u;
    ctx.beginPath();
    if(square)ctx.rect(x-r*u,y-r*u,r*2*u,r*2*u);else ctx.arc(x,y,r*u,0,Math.PI*2);
    ctx.fill();ctx.stroke();
  }
  for(const s of items){
    if(!s.isFace&&on('detector')&&(!on('pose')||String(s.box)!==String(s.detector_box)))
      box(s.detector_box,s.color,true);
    if(on(s.isFace?'face':'pose'))box(s.box,s.color);
    const points=s.keypoints||[];
    if(on('bones'))for(const [a,b] of edges)if(points[a]&&points[b]){
      ctx.beginPath();ctx.moveTo(...points[a]);ctx.lineTo(...points[b]);
      ctx.strokeStyle=s.color;ctx.lineWidth=2.2*u;ctx.stroke();
    }
    if(on('first'))for(const p of s.first_pass||[])if(p)dot(p,'#9babc1',2.4);
    if(on('dots'))points.forEach((p,i)=>{if(p)dot(p,s.states?.[i]==='conflicted'?'#ff4463':s.color,3.8)});
    if(on('held'))for(const [,[x,y]] of s.withheld||[]){
      ctx.strokeStyle='#ff4870';ctx.lineWidth=2*u;ctx.beginPath();
      for(const sign of [-1,1]){ctx.moveTo(x-5*u,y+sign*5*u);ctx.lineTo(x+5*u,y-sign*5*u)}
      ctx.stroke();
    }
    if(on('marks'))for(const p of s.landmarks||[])if(p)dot(p,'#ffec80',2.1,true);
    if(on('prompts')){
      for(const p of s.prompt_points||[])dot(p,'#99ff6b',3,true);
      for(const p of s.negative_points||[])dot(p,'#ff4870',3,true);
    }
    if(!mini&&on('tags')&&s.box){
      const x=Math.max(0,Math.min(w-25*u,s.box[0])), y=Math.min(h-15*u,Math.max(0,s.box[1]-15*u));
      ctx.fillStyle=s.color;ctx.fillRect(x,y,25*u,15*u);ctx.fillStyle='#071420';
      ctx.font='bold '+(11*u)+'px system-ui';ctx.fillText(s.name,x+3*u,y+11*u);
    }
  }
}
function fmt(v){return v==null?'—':Number(v.toFixed(3)).toString()}
function xy(p){return p?p.map(fmt).join(', '):'—'}
function card(item,items){
  const block=node($('cards'),'article');
  block.style.setProperty('--tint',item.color);
  const related=items.filter(s=>item.isFace?s.face===item.id:s.isFace&&item.face===s.id);
  const title=node(block,'div');title.className='row';
  node(title,'b',item.name+(item.isFace?' · Face':' · Pose')+(related.length?' ↔ '+related.map(r=>r.name).join(', '):' · Unlinked'));
  const button=node(title,'button','Isolate');
  if(focus?.has(item.name))button.textContent='Show all';
  button.setAttribute('aria-pressed',focus?.has(item.name)||false);
  button.onclick=()=>{
    focus=focus?.has(item.name)?null:new Set([item.name,...related.map(r=>r.name)]); draw();
  };
  if(item.id)node(block,'code',item.id);
  if(item.historical)node(block,'p','Historical pose contract').className='warn';
  if(item.associated)node(block,'p','Face-associated pose only');
  if(item.member)node(block,'p','Identity '+item.member);
  if(item.member&&related.some(s=>s.member&&s.member!==item.member))
    node(block,'p','Linked observations have different identities').className='warn';
  const status=[item.rejection?'Rejected':item.status,item.diagnosis||item.rejection||item.reason,
      item.group!=null?'Group '+item.group:null,item.excluded?'Excluded by '+item.excluded.join(', '):null].filter(Boolean);
  if(status.length)node(block,'p',status.join(' · ')).className=item.rejection||item.status==='withheld'?'warn':'';
  if(item.diagnosis&&item.diagnosis!==item.rejection)
    node(block,'p','Recorded rejection · '+item.rejection);
  if(item.evidence_gaps?.length)node(block,'p','Evidence · '+item.evidence_gaps.join(', '));
  if(item.kim_missing_mask)node(block,'p','KIM skipped · no usable mask for this measurement');
  const points=item.isFace?item.landmarks:item.keypoints;
  node(block,'p','Score '+fmt(item.score)+' · '+(points?.filter(Boolean).length||0)+' / '+(item.isFace?5:17)+' points');
  if(item.mask){
    const mask=item.mask;
    node(block,'p','Mask '+mask.status.replaceAll('_',' ')+(mask.pixels?' · '+mask.pixels+' px':'')+
      (item.mask_score!=null?' · Score '+fmt(item.mask_score):'')).className=mask.runs?'':'warn';
    if(item.refinement_reason)node(block,'p','Refinement · '+item.refinement_reason);
    if(item.withheld)node(block,'p','Withheld · '+item.withheld.map(([i])=>joints[i]).join(', ')).className='warn';
    if(mask.pixels&&item.mask_pixels!=null&&mask.pixels!==item.mask_pixels)
      node(block,'p','Recorded full mask area differs · '+item.mask_pixels+' px').className='warn';
  }
  const details=node(block,'details');node(details,'summary','Coordinates and confidence');
  node(details,'p','Box [x₁, y₁, x₂, y₂] · '+xy(item.box));
  if(item.detector_box)node(details,'p','Detector · '+xy(item.detector_box));
  if(item.score_kind)node(details,'p','Joint scores · '+item.score_kind);
  const table=node(node(details,'div'),'table');table.parentNode.className='scroll';
  const head=node(table,'tr');
  const columns=item.isFace?['Landmark','Position']:['Joint','Position','Score','Visible','Present','State','First pass'];
  for(const name of columns)node(head,'th',name);
  (item.isFace?landmarks:joints).forEach((name,i)=>{
    const row=node(table,'tr');node(row,'td',i+' · '+name);node(row,'td',xy(points?.[i]));
    if(!item.isFace){
      for(const field of ['scores','visibility','presence'])node(row,'td',fmt(item[field]?.[i]));
      node(row,'td',item.states?.[i]||'—');node(row,'td',xy(item.first_pass?.[i]));
    }
  });
}
function draw(){
  const frame=list[pos];
  $('prev').disabled=pos<=0;$('next').disabled=pos>=list.length-1;
  $('slider').max=Math.max(0,list.length-1);$('slider').value=pos;$('slider').disabled=list.length<2;
  $('count').textContent=list.length+' / '+frames.length+' cues';
  $('cards').replaceChildren();$('strip').replaceChildren();
  $('viewport').hidden=!frame;$('meta').textContent='';
  if(!frame){$('title').textContent=frames.length?'No matching cues':'No retained cues';return}
  $('title').textContent='Cue '+frame.cue+(frame.source_cue!=null?' · Source '+frame.source_cue:'')+
    ' · '+fmt(frame.seconds)+' s'+(frame.end!=null?' – '+fmt(frame.end)+' s':'');
  const messages=[frame.size?frame.size.join(' × ')+(frame.estimated?' (estimated extent)':' px'):'Unknown dimensions',
    frame.bodies.length+' poses',frame.faces.length+' faces',frame.bodies.filter(b=>b.mask.runs).length+' masks'];
  const items=shapes(frame);
  if(!items.length)messages.push('No retained observations');
  else if(!frame.size)messages.push('No drawable measurements');
  $('meta').textContent=messages.join(' · ');
  render($('diagram'),frame);
  for(const item of items)card(item,items);
  const start=Math.max(0,Math.min(list.length-5,pos-2));
  list.slice(start,start+5).forEach((other,i)=>{
    const tile=node($('strip'),'button');
    tile.setAttribute('aria-pressed',start+i===pos);
    render(node(tile,'canvas'),other,true);
    tile.append('#'+other.cue);tile.onclick=()=>go(start+i);
  });
}
function go(n){
  pos=Math.max(0,Math.min(n,list.length-1));focus=null;draw();
}
function filter(){
  const q=$('query').value.trim().toLowerCase();
  list=frames.filter(f=>{
    const all=[...f.faces,...f.bodies];
    if(/^[0-9]+$/.test(q)){
      if(Number(q)!==f.cue)return false;
    }else if(q&&!all.some(s=>[s.id,s.member,s.status,s.reason,s.rejection,s.diagnosis,s.refinement_reason,...(s.evidence_gaps||[])].some(v=>v?.includes(q))))return false;
    switch($('filter').value){
      case 'many':return f.bodies.length>1;
      case 'unlinked':return f.faces.some(s=>!f.bodies.some(b=>b.face===s.id))||f.bodies.some(b=>!f.faces.some(s=>s.id===b.face));
      case 'held':return all.some(s=>s.rejection||s.status==='withheld');
      case 'missing':return f.bodies.some(s=>!s.mask.runs);
      case 'goal':return all.some(s=>s.group!=null||s.excluded);
      case 'empty':return !all.length;
      default:return true;
    }
  });
  go(0);
}
$('filter').onchange=filter;$('query').oninput=filter;
$('prev').onclick=()=>go(pos-1);$('next').onclick=()=>go(pos+1);
$('slider').oninput=e=>go(Number(e.target.value));
$('zoom').onchange=e=>{
  $('diagram').classList.toggle('fit',e.target.value==='1');
  $('diagram').style.width=100*Number(e.target.value)+'%';
};
document.onkeydown=e=>{
  if(e.target.matches('input[type=search],input[type=range],select')||e.altKey||e.ctrlKey||e.metaKey)return;
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();go(pos+(e.key==='ArrowLeft'?-1:1))}
};
go(0);
</script></html>
""").encode()
