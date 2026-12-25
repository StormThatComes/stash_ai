"""Self-contained, explicitly requested review for sensitive local contact tracks."""

import base64
from io import BytesIO
import json


def warnings(result):
    frames = result["frames"]
    usable = [r for r in frames if r["status"] == "candidate"]
    flags = []
    if len(usable) < 4:
        flags.append("short_context")
    if len(usable) < len(frames):
        flags.append("incomplete")
    if any(r["margin"] < 0.05 for r in usable):
        flags.append("small_margin")
    if any(r.get("contact_retry") for r in usable):
        flags.append("contact_retry")
    if any(r.get("color_retry") for r in usable):
        flags.append("color_retry")
    if any(r.get("endpoint_retry") for r in usable):
        flags.append("endpoint_retry")
    if any(r.get("imbalance_retry") for r in frames):
        flags.append("size_imbalance")
    if any(r.get("disconnected") for r in usable):
        flags.append("separate_foreground")
    if len(result["models"]) == 1:
        flags.append("single_size")
    if result.get("retained", {}).get("conflict"):
        flags.append("owner_conflict")
    return flags


def capture(image):
    with BytesIO() as raw:
        image.save(raw, format="JPEG", quality=90)
        return base64.b64encode(raw.getvalue()).decode("ascii")


def render(result, images):
    if len(result["frames"]) != len(images):
        raise ValueError("contact review frame count mismatch")
    from .contact_decisions import fingerprint

    data = json.dumps(
        dict(result=result, images=images, source=fingerprint(result)), allow_nan=False, ensure_ascii=True
    )
    return PAGE.replace("__CLIP__", data.replace("<", "\\u003c"))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Contact track review</title>
<style>
*{box-sizing:border-box}body{max-width:1220px;margin:auto;padding:20px;background:#11171f;color:#e8f0f7;font:16px/1.45 system-ui}
h1,h2,p{margin:0 0 .6rem}h2{font-size:1.04rem}header,article{padding:16px;border:1px solid #394955;border-radius:12px;background:#19232e}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:16px;margin-top:16px}
aside{position:relative;background:#070a10}img,canvas{display:block;width:100%;height:auto}canvas{position:absolute;inset:0}
button,select{font:inherit;padding:.45rem;color:inherit;background:#253643;border:1px solid #7493a6;border-radius:6px;cursor:pointer;margin:.35rem 0}
#zero{color:#48ead0}#one{color:#ffc450}#flags{color:#ffc98a}.hide canvas{display:none}
button,select{max-width:100%;margin-right:4px}article{min-width:0}article p{font-size:.92rem;margin:.5rem 0;overflow-wrap:anywhere}button:disabled{opacity:.5}footer{margin-top:16px}
</style>
<header><h1>Contact track review</h1>
<p>Check whether <strong id="zero">track 0</strong> and <strong id="one">track 1</strong> stay on the same subjects across the clip.
Choose an action for each cue. Review all cues. A manual outline is saved as pixel coordinates. Decisions contain no images.</p>
<p id="flags"></p><label><input id="show" type="checkbox" checked> Masks</label></header>
<main></main><footer><button id="save" disabled>Save reviewed decisions</button> <span id="count"></span></footer>
<script id="data" type="application/json">__CLIP__</script>
<script>
const {result,images,source}=JSON.parse(document.getElementById('data').textContent);
const flags=document.getElementById('flags'), save=document.getElementById('save');
const notes={short_context:'Fewer than four usable cues. Add more views when possible.',
incomplete:'At least one cue lacks a usable pair.',small_margin:'Small orientation margin. Check for swaps.',
contact_retry:'Foreground and contact evidence changed the clip solution. Check for bystanders.',
color_retry:'Opposing colors changed the proposed tracks. Check the original frames.',
endpoint_retry:'A boundary frame was reconsidered using the adjacent silhouettes. Check the sequence order.',
size_imbalance:'Repeated extreme size difference. Check for merged foreground and spectators.',
separate_foreground:'Some subjects are far apart. Check for a referee or another bystander.',
single_size:'Only one segmentation model was used.',owner_conflict:'Accepted owners conflict. Inspect before using these results.'};
flags.textContent=result.review.map(k=>notes[k]).join(' ');
const decisions=[],palette=[[72,234,208],[255,196,80]];
document.getElementById('show').onchange=e=>document.body.classList.toggle('hide',!e.target.checked);
function update(){
  const n=decisions.filter(x=>x.action).length;
  save.disabled=n!==result.frames.length;
  document.getElementById('count').textContent=n+' / '+result.frames.length+' reviewed';
}
function element(parent,type,txt){
  const node=document.createElement(type);
  if(txt!==undefined) node.textContent=txt;
  parent.append(node);return node;
}
async function unpack(region){
  const data=Uint8Array.from(atob(region.mask),c=>c.charCodeAt(0));
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function show(frame,k){
  const card=element(document.querySelector('main'),'article');
  element(card,'h2','Cue '+frame.cue+' · '+frame.status);
  const stack=element(card,'aside'),img=element(stack,'img'),canvas=element(stack,'canvas');
  img.alt='Original cue '+frame.cue;img.src='data:image/jpeg;base64,'+images[k];
  const [w,h]=frame.size;canvas.width=w;canvas.height=h;
  const details=frame.regions.map(r=>r.retained?.observation||r.retained?.result||'').filter(Boolean);
  if(frame.margin!==undefined) element(card,'p','Margin '+frame.margin.toFixed(3)+' · pair rank '+frame.rank+(frame.reconsidered?' · reconsidered':''));
  if(details.length) element(card,'p',details.join(' / '));
  const pick=element(card,'select');
  pick.setAttribute('aria-label','Review cue '+frame.cue);
  const entry={cue:frame.cue,pixels:frame.pixels,action:''};decisions.push(entry);
  const options=frame.status==='candidate'?['','keep','swap']:[''];
  const pairs=frame.options?.pairs||[];
  if(pairs.length)options.push('select');
  if(frame.status!=='duplicate')options.push('outline');
  options.push('exclude');
  const labels={select:'Choose another pair',outline:'Draw both silhouettes'};
  for(const s of options)pick.add(new Option(labels[s]||s||'Choose action',s));
  const alternatives=element(card,'div'),editor=element(card,'div');
  alternatives.hidden=editor.hidden=true;
  const prev=element(alternatives,'button','Previous'),rank=element(alternatives,'select');
  rank.setAttribute('aria-label','Alternate pair for cue '+frame.cue);
  pairs.forEach((_,i)=>rank.add(new Option('Pair '+(i+1),String(i+1))));
  const next=element(alternatives,'button','Next');
  const reverse=element(alternatives,'button','Swap tracks');
  const help=element(editor,'p','Select a track and place vertices around its visible silhouette. Use at least three vertices per track. Avoid overlapping outlines.');
  const zero=element(editor,'button','Track 0'),one=element(editor,'button','Track 1');
  const undo=element(editor,'button','Undo vertex'),clear=element(editor,'button','Clear track');
  const info=element(editor,'p');
  let active=0,polygons=[[],[]],swapped=false,revision=0;
  const ctx=canvas.getContext('2d');
  function drawContours(){
    ctx.clearRect(0,0,w,h);
    for(const [j,poly] of polygons.entries()){
      const color='rgb('+palette[j].join(',')+')';
      ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=Math.max(2,w/300);
      ctx.beginPath();poly.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
      ctx.closePath();ctx.globalAlpha=.35;ctx.fill();ctx.globalAlpha=1;ctx.stroke();
      for(const [x,y] of poly){ctx.beginPath();ctx.arc(x,y,Math.max(3,w/170),0,2*Math.PI);ctx.fill()}
    }
    zero.disabled=active===0;one.disabled=active===1;
    undo.disabled=clear.disabled=!polygons[active].length;
    info.textContent='Editing track '+active+' · Vertices '+polygons.map(p=>p.length).join(' / ');
    entry.polygons=polygons;
    entry.action=polygons.every(p=>p.length>=3)?'outline':'';
    update();
  }
  canvas.onclick=e=>{
    if(pick.value!=='outline'||polygons[active].length>=512)return;
    const rect=canvas.getBoundingClientRect();
    const x=Math.floor(w*(e.clientX-rect.left)/rect.width),y=Math.floor(h*(e.clientY-rect.top)/rect.height);
    if(x>=0&&x<w&&y>=0&&y<h)polygons[active].push([x,y]);
    drawContours();
  };
  zero.onclick=()=>{active=0;drawContours()};
  one.onclick=()=>{active=1;drawContours()};
  clear.onclick=()=>{polygons[active]=[];drawContours()};
  undo.onclick=()=>{polygons[active].pop();drawContours()};
  async function draw(){
    const token=++revision,action=pick.value;
    delete entry.polygons;delete entry.pair;delete entry.reverse;
    entry.action='';update();
    alternatives.hidden=action!=='select';editor.hidden=action!=='outline';
    canvas.style.cursor=editor.hidden?'default':'crosshair';
    if(action==='outline'){
      document.getElementById('show').checked=true;document.body.classList.remove('hide');
      drawContours();return;
    }
    let regions=action==='exclude'?[]:frame.regions;
    let flip=action==='swap';
    if(action==='select'){
      const i=rank.selectedIndex;
      prev.disabled=i===0;next.disabled=i===pairs.length-1;
      regions=pairs[i].map(index=>frame.options.proposals[index]);
      entry.pair=i+1;entry.reverse=swapped;flip=swapped;
    }
    const masks=await Promise.all(regions.map(unpack));
    if(token!==revision)return;
    const pixels=ctx.createImageData(w,h);
    masks.forEach((bits,j)=>{
      const color=palette[flip?1-j:j];
      for(let i=0;i<w*h;i++)if(bits[i>>3]&(128>>(i&7))){
        const a=i*4;
        if(pixels.data[a+3]){pixels.data.set([255,255,255,146],a);continue}
        pixels.data[a]=color[0];pixels.data[a+1]=color[1];pixels.data[a+2]=color[2];pixels.data[a+3]=104;
      }
    });
    ctx.putImageData(pixels,0,0);entry.action=action;update();
  }
  function refresh(){draw().catch(()=>{flags.textContent='Unable to preview this choice. Try another pair.'})}
  prev.onclick=()=>{rank.selectedIndex--;refresh()};
  next.onclick=()=>{rank.selectedIndex++;refresh()};
  reverse.onclick=()=>{swapped=!swapped;refresh()};
  rank.onchange=pick.onchange=refresh;
  pick.disabled=true;await draw();pick.disabled=false;

}
result.frames.forEach((f,i)=>show(f,i).catch(()=>flags.textContent='Cannot read masks. Open in a browser with DecompressionStream support.'));
update();
save.onclick=()=>{
  const a=document.createElement('a');
  a.download='contact-decisions.json';
  a.href=URL.createObjectURL(new Blob([JSON.stringify({format:'contact-decisions-v2',source,scene:result.scene,decisions},null,2)],{type:'application/json'}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
</script></html>"""
