"use strict";
const $=id=>document.getElementById(id);
const fmt=n=>n.toLocaleString("en-US"), pct=n=>n==null?"—":(n*100).toFixed(2)+"%";
const scene=$("scene"), overlay=$("overlay"), ctx=overlay.getContext("2d");
const gl=scene.getContext("webgl",{antialias:true,alpha:true,preserveDrawingBuffer:true});
const demo=window.localVoD, legend={
  clean:["Clean LiDAR","#c6e7ff",1.3], measured:["Measured LiDAR","#9eb9d1",1.35],
  raw:["Aligned radar","#ff9358",3.3],radar:["Filtered radar","#ffd44e",4.2],
  boxes:["Labelled boxes","#a3b4fe",1], extra:["Input only vs clean","#f4a8f4",2.5],
  tiles:["XGBoost probability","#f8b864",1],
  support:["Radar support","#41a4ff",1.75], rejected:["Rejected by XGBoost","#677ff8",1.7],
  locked:["Protected measurements","#d5e6f4",1.9],eligible:["Eligible for R2","#2adeeb",1.8],
  hit:["Restored occupancy","#52f5a3",2.75],fp:["Extra additions","#ff617b",2.75],
  missRadar:["Outside radar support","#a588ff",2.35],missXgb:["Excluded by XGBoost","#ffb142",2.6],
  missR2:["Missed inside gate","#47cbff",2.4],ng:["Missing non-ground","#f3df86",2.4],
  grid:["Grid","#385462",1]
};
const groups=demo?{"Inputs":["clean","raw","radar","boxes"],"Spatial gate":["support"]}:
  {"Inputs":["measured","clean","raw","radar","boxes","extra"],"Gate stages":["tiles","rejected","locked","eligible"],
   "R2 additions":["hit","fp"],"Missing clean voxels":["missRadar","missXgb","missR2","ng"]};
const presets=demo?{"Radar gate":"clean support radar","Radar":"clean raw radar","Objects":"clean radar boxes"}:{
  "Repair":"measured hit fp","Radar gate":"measured rejected eligible locked radar","XGBoost":"tiles radar measured",
  "Eligible":"eligible radar hit fp","Misses":"measured missRadar missXgb missR2","Objects":"boxes measured hit fp"
};
let index, i=0, version=0, left=null, right=null, on=new Set(), preset="", panes=[], frameRequest;
let yaw=.29, pitch=.88, center=[25.6,0,-1.2], zoom=1, mark=null;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const offset=(v,b,s)=>v.map((q,j)=>q+b[j]*s);
function decode(s,Type=Float32Array){
  const b=atob(s),a=new Uint8Array(b.length);
  for(let j=0;j<b.length;j++)a[j]=b.charCodeAt(j);
  return new Type(a.buffer);
}
function centers(s){
  const keys=decode(s,Uint32Array), pos=new Float32Array(keys.length*3);
  keys.forEach((v,j)=>{const a=Math.floor(v/20);pos[3*j]=(Math.floor(a/256)+.5)*.2;
    pos[3*j+1]=(a%256+.5)*.2-25.6;pos[3*j+2]=(v%20+.5)*.25-3});
  return pos;
}
function rgb(hex){return [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)/255)}
function prepare(f){
  const arrays={};
  for(const [name,v] of Object.entries(f.points))arrays[name]=decode(v);
  for(const [name,v] of Object.entries(f.cells))arrays[name]=centers(v);
  if(!arrays.ng)arrays.ng=new Float32Array(0);
  const lines=[];
  for(const [,c] of f.boxes)for(let k=0;k<8;k++){
    lines.push(...c[k],...c[(k&4)+((k+1)%4)]);
    if(k<4)lines.push(...c[k],...c[k+4]);
  }
  arrays.boxes=new Float32Array(lines);
  const grid=[];
  for(let x=0;x<=50;x+=5)grid.push(x,-25.6,-2.98,x,25.6,-2.98);
  for(let y=-25;y<=25;y+=5)grid.push(0,y,-2.98,51.2,y,-2.98);
  arrays.grid=new Float32Array(grid);
  return {...f,arrays,ages:decode(f.ages,Uint8Array),buffers:{}};
}
let program;
if(gl){
  program=gl.createProgram();
  function shader(type,source){
    const sh=gl.createShader(type);gl.shaderSource(sh,source);gl.compileShader(sh);
    if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
    gl.attachShader(program,sh);
  }
  shader(gl.VERTEX_SHADER,'attribute vec3 p; uniform vec3 u,v,w,o; uniform float size,low; void main(){vec3 a=p-o; gl_Position=vec4(dot(a,u),dot(a,v),dot(a,w)/160.,1.); if(p.z<low) gl_Position.x=3.; gl_PointSize=size;}');
  shader(gl.FRAGMENT_SHADER,'precision mediump float; uniform vec4 color; uniform bool point;void main(){if(point && distance(gl_PointCoord,vec2(.5))>.5) discard;gl_FragColor=color;}');
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  program.vars={};
  for(const s of ["u","v","w","o","low","size","point","color"])program.vars[s]=gl.getUniformLocation(program,s);
  program.pos=gl.getAttribLocation(program,"p");
  gl.enableVertexAttribArray(program.pos);
  gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
}
function free(f){if(gl&&f)Object.values(f.buffers).forEach(b=>gl.deleteBuffer(b))}
function view(x,width,height){
  const a=Math.sin(yaw),b=Math.cos(yaw),s=Math.sin(pitch),c=Math.cos(pitch);
  const u=[a,-b,0],v=[s*b,s*a,c],w=[c*b,c*a,-s], span=(Math.abs(a)+Math.abs(b))*51.2;
  const scale=zoom*.92*Math.min(width/span,(height-90)/(span*s+5*c));
  return {x,width,height,u,v,w,scale,xy:p=>[x+width/2+(dot(p,u)-dot(center,u))*scale,
     height/2-(dot(p,v)-dot(center,v))*scale]};
}
const translucent=["support","eligible","rejected","locked"];
function drawLayer(f,t,k){
  const p=f.arrays[k], lines=k==="grid"||k==="boxes";
  if(!p||!p.length)return;
  const [,color,sz]=legend[k], alpha=translucent.includes(k)?+$("opacity").value/100:
    k==="grid"?.48:k==="boxes"?.92:k==="clean"||k==="measured"?.74:1;
  const size=sz*+$("size").value/10*Math.min(2.4,Math.sqrt(zoom));
  const low=lines?-10:+$("z").value;
  if(gl){
    const l=program.vars;
    if(!f.buffers[k]){
      f.buffers[k]=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,f.buffers[k]);gl.bufferData(gl.ARRAY_BUFFER,p,gl.STATIC_DRAW);
    }else gl.bindBuffer(gl.ARRAY_BUFFER,f.buffers[k]);
    gl.vertexAttribPointer(program.pos,3,gl.FLOAT,false,0,0);
    gl.uniform4f(l.color,...rgb(color),alpha);gl.uniform1i(l.point,!lines);
    gl.uniform1f(l.size,Math.max(1.2,size*dpr));gl.uniform1f(l.low,low);
    gl.drawArrays(lines?gl.LINES:gl.POINTS,0,p.length/3);
  }else{
    ctx.globalAlpha=alpha;ctx.strokeStyle=ctx.fillStyle=color;
    const c1=t.x+t.width/2-dot(center,t.u)*t.scale,c2=t.height/2+dot(center,t.v)*t.scale;
    if(lines)ctx.beginPath();
    for(let j=0;j<p.length;j+=3){
      if(p[j+2]<low)continue;
      const x=c1+t.scale*(p[j]*t.u[0]+p[j+1]*t.u[1]);
      const y=c2-t.scale*(p[j]*t.v[0]+p[j+1]*t.v[1]+p[j+2]*t.v[2]);
      if(lines)j%6?ctx.lineTo(x,y):ctx.moveTo(x,y);
      else ctx.fillRect(x-size/2,y-size/2,size,size);
    }
    if(lines)ctx.stroke();ctx.globalAlpha=1;
  }
}
function drawTiles(f,t){
  if(!f.scores)return;
  const threshold=index.arms[f.sweeps].cutoff;
  f.scores.forEach((p,j)=>{
    const x=Math.floor(j/26)*2,y=(j%26)*2-25.6,X=Math.min(x+1.97,51.2),Y=Math.min(y+1.97,25.6);
    const yes=Math.floor(p*10000)>=Math.round(threshold*10000);
    ctx.fillStyle=yes?"rgba(255,169,63,"+(.14+.55*p)+")":"rgba(62,117,185,.24)";
    ctx.beginPath();
    for(const a of [[x,y],[X,y],[X,Y],[x,Y]])ctx.lineTo(...t.xy([...a,-2.93]));
    ctx.closePath();ctx.fill();
  });
}
let dpr=1;
function render(){
  if(!right)return;
  const width=scene.clientWidth,h=scene.clientHeight;
  dpr=Math.min(devicePixelRatio||1,2);
  for(const c of [scene,overlay]){
    if(c.width!==Math.round(width*dpr)||c.height!==Math.round(h*dpr)){
      c.width=Math.round(width*dpr);c.height=Math.round(h*dpr);
    }
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,h);
  if(gl)gl.clear(gl.COLOR_BUFFER_BIT);
  const mode=$("compare").value,triple=mode==="triple";
  const paneWidth=Math.floor(width/(triple?3:mode?2:1));
  panes=[];
  function paint(f,x,layers){
    const t=view(x,paneWidth,h);
    panes.push({t,f,layers});
    ctx.save();ctx.beginPath();ctx.rect(x,0,paneWidth,h);ctx.clip();
    if(gl){
      gl.viewport(Math.round(x*dpr),0,Math.round(paneWidth*dpr),scene.height);
      const l=program.vars;
      gl.uniform3fv(l.u,t.u.map(a=>2*a*t.scale/paneWidth));gl.uniform3fv(l.v,t.v.map(a=>2*a*t.scale/h));
      gl.uniform3fv(l.w,t.w);gl.uniform3fv(l.o,center);
    }
    if(layers.has("tiles"))drawTiles(f,t);
    if($("grid").checked)drawLayer(f,t,"grid");
    for(const k of [...translucent,"clean","measured","raw","radar","extra","missRadar","missXgb","missR2","ng","hit","fp","boxes"])
      if(layers.has(k))drawLayer(f,t,k);
    if($("grid").checked){
      const o=t.xy([0,0,-2.9]);
      ctx.font="11px system-ui";ctx.lineWidth=1.5;
      for(const [p,label,col] of [[[5,0,-2.9],"+X","#ff9986"],[[0,5,-2.9],"+Y","#83f3c0"],[[0,0,1.7],"+Z","#71aeff"]]){
        const end=t.xy(p);
        if(Math.hypot(end[0]-o[0],end[1]-o[1])<10)continue;
        ctx.strokeStyle=ctx.fillStyle=col;ctx.beginPath();ctx.moveTo(...o);ctx.lineTo(...end);ctx.stroke();ctx.fillText(label,end[0]+3,end[1]-2);
      }
    }
    if(mark){ctx.beginPath();ctx.arc(...t.xy(mark),8,0,2*Math.PI);ctx.strokeStyle="white";ctx.lineWidth=1.6;ctx.stroke()}
    ctx.restore();
  }
  if(triple){
    paint(right,0,new Set(["clean"]));
    paint(right,paneWidth,new Set(["measured"]));
  }else if(mode)paint(mode==="other"&&left?left:right,0,mode==="other"?on:new Set([mode]));
  paint(right,panes.length*paneWidth,on);
  ctx.fillStyle="#405362";
  for(const p of panes.slice(1))ctx.fillRect(p.t.x,0,1,h);
  const tag=f=>f.sweeps+" sweeps · "+(preset||"Custom")+(mode==="other"?" · "+fmt(f.stats.eligible??f.stats.support)+(demo?" supported":" eligible"):"");
  $("tagA").textContent=mode==="other"&&left?tag(left):mode==="clean"||triple?"Clean reference":mode==="measured"?"Measured input":tag(right);
  $("tagB").hidden=!mode;$("tagB").textContent=triple?"L4 fog input":tag(right);
  $("tagB").style.left=(paneWidth+15)+"px";
  $("tagC").hidden=!triple;$("tagC").textContent=tag(right);
  $("tagC").style.left=(2*paneWidth+15)+"px";
  $("zval").value=(+$("z").value).toFixed(2)+" m";
}
function redraw(){cancelAnimationFrame(frameRequest);frameRequest=requestAnimationFrame(render)}
function inspect(x,y,focus){
  const pane=panes.find(({t})=>x>=t.x&&x<t.x+t.width);
  if(!pane)return;
  const {t,f,layers}=pane;
  let best=100,point=null,label="";
  for(const k of layers){
    const a=f.arrays[k];if(!a||k==="boxes")continue;
    const c1=t.x+t.width/2-dot(center,t.u)*t.scale-x,c2=t.height/2+dot(center,t.v)*t.scale-y;
    for(let j=0;j<a.length;j+=3){
      if(a[j+2]<+$("z").value)continue;
      const dx=c1+(a[j]*t.u[0]+a[j+1]*t.u[1])*t.scale;
      if(Math.abs(dx)>10)continue;
      const dy=c2-(a[j]*t.v[0]+a[j+1]*t.v[1]+a[j+2]*t.v[2])*t.scale;
      const ds=dx*dx+dy*dy+(translucent.includes(k)?14:0);
      if(ds<best){point=Array.from(a.slice(j,j+3));best=ds;label=legend[k][0]+(k==="radar"?" · sweep −"+f.ages[j/3]:"")}
    }
  }
  if(!point&&layers.has("tiles")&&t.v[2]<.999){
    const at=offset(center,t.u,(x-t.x-t.width/2)/t.scale), k=((t.height/2-y)/t.scale-(-2.93-at[2])*t.v[2])/(1-t.v[2]**2);
    point=[at[0]+t.v[0]*k,at[1]+t.v[1]*k,-2.93];label="Tile floor";
  }
  mark=point;$("probe").hidden=!point;
  if(point){
    const [a,b]=point,j=Math.floor(a/2)*26+Math.floor((b+25.6)/2);
    const score=f.scores&&a>=0&&a<51.2&&b>=-25.6&&b<25.6?" · XGB "+f.scores[j].toFixed(4):"";
    $("probe").textContent=label+score+"\nXYZ   "+point.map(x=>x.toFixed(2)).join("   ")+" m";
    if(focus){center=point;zoom=Math.max(2.5,zoom)}
  }
  redraw();
}

function buildUI(){
  const stats=right.stats,settings=index.arms[right.sweeps];
  const row=(label,s)=>'<div class="stat"><span>'+label+'</span><b>'+s+'</b></div>';
  const bar=(n,d,color)=>'<div class="bar"><span style="background:'+color+';width:'+(d?100*n/d:0)+'%"></span></div>';
  let info='<h2>Frame '+right.id+' · '+right.sweeps+' sweeps</h2>';
  if(demo){
    info+=row("Radar support",fmt(stats.support))+row("Clean voxels",fmt(stats.clean));
    if(left)info+=row(left.sweeps+"-sweep support",fmt(left.stats.support));
    info+='<p class="muted">Clean scans and radar support only. Run the viewer on SSD1 to inspect XGBoost and R2 predictions.</p>';
    $("run").textContent="VoD validation · pre-localization gate";
  }else{
    if(settings.preview){
      info+='<div class="muted">This frame · fog → repair</div>';
      info+=row("Fault-area IoU",pct(stats.rawFault)+" → "+pct(stats.repairedFault));
      info+=row("Fault F@0.2 m",stats.faultF.map(pct).join(" → "));
      info+=row("Beyond 30 m F@0.2 m",stats.farF.map(pct).join(" → "));
      info+=row("Outside-fault FP",fmt(stats.outsideFP));
    }
    info+='<div class="stat">Scene IoU <strong>'+pct(stats.rawIoU)+' → '+pct(stats.repairedIoU)+'</strong></div>';
    info+='<div class="muted">Radar support → XGBoost → eligible</div><b>'+[stats.support,stats.active,stats.eligible].map(fmt).join(" → ")+'</b>';
    info+=row("Hits / added",fmt(stats.hits)+" / "+fmt(stats.added))+bar(stats.hits,stats.added,legend.hit[1]);
    info+=row("Hits / missing",fmt(stats.hits)+" / "+fmt(stats.missing))+bar(stats.hits,stats.missing,legend.missR2[1]);
    if(stats.ng)info+='<div class="muted">Non-ground · lost → radar → eligible → hit</div><b>'+stats.ng.map(fmt).join(' → ')+'</b>';
    if(left)info+=row(left.sweeps+"-sweep repaired IoU",pct(left.stats.repairedIoU));
    if(!right.level)info+='<p style="color:#ffa5af">Clear input · any addition changes clean occupancy.</p>';
    const beta=index.levels[right.level],summary=settings.summary[beta],ap=settings.detection[beta];
    $("aggregate").hidden=!summary;
    if(summary){
      $("aggregate").innerHTML='<h2>Validation · L'+right.level+' · '+fmt(summary.frames)+' frames</h2>'+
        row('Total additions',fmt(summary.added))+row('Unchanged frames',fmt(summary.unchanged))+
        (ap?row("L4DR 3D mAP",ap.map(x=>x.toFixed(2)+"%").join(" → "))+
         '<p class="muted">Raw → repaired · KITTI moderate R40</p>':'');
    }
    $("run").textContent="L4 training · EMA epoch "+settings.epoch+" · XGB ≥ "+settings.cutoff.toFixed(4)+" · R2 ≥ "+settings.threshold.toFixed(3);
    if(settings.preview)$("run").textContent+=" · "+index.ids.length+" of "+settings.total+" inner validation frames. Future scans were used only for training targets.";
  }
  $("stats").innerHTML=info;
  $("layers").replaceChildren();
  for(const [group,list] of Object.entries(groups)){
    const h=document.createElement("h2");h.textContent=group;$("layers").append(h);
    for(const k of list){
      const label=document.createElement("label");
      const count=k==="boxes"?right.boxes.length:k==="tiles"?right.scores.filter(p=>Math.floor(p*10000)>=Math.round(settings.cutoff*10000)).length+" / 676":fmt(right.arrays[k].length/3);
      label.innerHTML='<input type="checkbox" value="'+k+'"><i style="background:'+legend[k][1]+'"></i>'+legend[k][0]+'<small>'+count+'</small>';
      const input=label.firstChild;input.checked=on.has(k);
      input.onchange=()=>{input.checked?on.add(k):on.delete(k);preset="";sync()};
      $("layers").append(label);
    }
  }
  $("meta").textContent="0.20 × 0.20 × 0.25 m voxels · "+(gl?"WebGL":"Canvas")+" · "+right.id;
}
function sync(){
  document.querySelectorAll("#layers input").forEach(e=>e.checked=on.has(e.value));
  document.querySelectorAll("#presets button").forEach(b=>b.setAttribute("aria-pressed",b.textContent===preset));
  mark=null;$("probe").hidden=true;redraw();
}
async function request(path){
  if(demo)return demo[path];
  const response=await fetch("/"+path);
  if(!response.ok){
    const text=await response.text();
    throw Error(new DOMParser().parseFromString(text,"text/html").body.textContent.trim().slice(-270));
  }
  return response.json();
}
function warning(text,error=false){
  $("notice").textContent=text;$("notice").hidden=!text;$("notice").className=error?"error":"";
}
async function load(){
  const key=++version, sw=+$("arm").value, level=+$("fog").value,mode=$("compare").value;
  const frame=i;
  $("fid").value=index.ids[i];$("pos").textContent=fmt(i+1)+" / "+fmt(index.ids.length);
  $("timeline").value=i;$("prev").disabled=!i;$("next").disabled=i===index.ids.length-1;
  mark=null;$("probe").hidden=true;
  const get=async (n,old)=>old&&old.id===index.ids[frame]&&old.sweeps===n&&old.level===level?old:
    prepare(await request("frame/"+n+"/"+frame+"/"+level));
  warning("Loading "+index.ids[i]+"…");$("viewport").style.opacity=".78";
  try{
    const [a,b]=await Promise.all([get(sw,right),mode==="other"?get(25-sw,left):null]);
    if(key!==version){if(a!==right)free(a);if(b!==left)free(b);return}
    if(a!==right)free(right);if(b!==left)free(left);
    right=a;left=b;buildUI();render();warning("");
  }catch(e){if(key===version){warning("Cannot display frame "+index.ids[i]+" · "+e.message,true);console.error(e)}}
  finally{if(key===version)$("viewport").style.opacity="1"}
}
function step(n){i=Math.max(0,Math.min(index.ids.length-1,n));load()}
function reset(a=.29,b=.88){yaw=a;pitch=b;zoom=1;center=[25.6,0,-1.2];mark=null;$("probe").hidden=true;redraw()}
function controls(){
  let pointer;
  const coords=e=>{const r=scene.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
  scene.oncontextmenu=e=>e.preventDefault();
  scene.onpointerdown=e=>{pointer={p:coords(e),pan:e.shiftKey||e.button!==0,moved:0};scene.setPointerCapture(e.pointerId)};
  scene.onpointermove=e=>{
    if(!pointer||!panes.length)return;
    const [x,y]=coords(e),dx=x-pointer.p[0],dy=y-pointer.p[1],t=panes[0].t;
    pointer.p=[x,y];pointer.moved+=Math.abs(dx)+Math.abs(dy);
    if(pointer.pan)center=offset(offset(center,t.u,-dx/t.scale),t.v,dy/t.scale);
    else{yaw-=dx*.006;pitch=Math.max(-1.5,Math.min(Math.PI/2,pitch+dy*.006))}
    redraw();
  };
  scene.onpointerup=e=>{if(pointer&&pointer.moved<4)inspect(...coords(e),false);pointer=null};
  scene.onpointercancel=()=>pointer=null;
  scene.ondblclick=e=>inspect(...coords(e),true);
  scene.onwheel=e=>{e.preventDefault();zoom=Math.max(.35,Math.min(45,zoom*Math.exp(-e.deltaY*.0015)));redraw()};
  $("save").onclick=()=>{
    if(!right)return;
    const c=document.createElement("canvas");c.width=scene.width;c.height=scene.height;
    const g=c.getContext("2d");g.fillStyle="#09131d";g.fillRect(0,0,c.width,c.height);g.drawImage(scene,0,0);g.drawImage(overlay,0,0);
    g.scale(dpr,dpr);g.font="13px system-ui";g.fillStyle="#e0f2ff";
    g.fillText("VoD   "+right.id+"    L"+right.level+"    "+$("tagA").textContent,12,23);
    if(panes.length>1)g.fillText($("tagB").textContent,panes[1].t.x+12,23);
    if(panes.length>2)g.fillText($("tagC").textContent,panes[2].t.x+12,23);
    let x=12,y=scene.clientHeight-14;
    for(const k of on){
      const [l,col]=legend[k];const w=g.measureText(l).width+20;
      if(x+w>scene.clientWidth){x=12;y-=20}
      g.fillStyle=col;g.fillText(l,x,y);x+=w;
    }
    const meta=index.arms[right.sweeps];
    const suffix=meta.preview?"-future"+meta.future+"-ema"+meta.epoch:"";
    const a=document.createElement("a");a.href=c.toDataURL();a.download="VoD-"+right.id+"-L"+right.level+"-radar"+right.sweeps+suffix+".png";a.click();
  };
  $("prev").onclick=()=>step(i-1);$("next").onclick=()=>step(i+1);
  $("fid").onchange=()=>{
    const n=index.ids.indexOf($("fid").value.trim().padStart(5,"0"));
    if(n===-1){$("fid").value=index.ids[i];$("fid").setCustomValidity("Choose a validation frame");$("fid").reportValidity();$("fid").setCustomValidity("")}
    else step(n);
  };
  $("timeline").oninput=()=>{$("pos").textContent=index.ids[+$("timeline").value]};
  $("timeline").onchange=()=>step(+$("timeline").value);
  $("fog").onchange=$("arm").onchange=$("compare").onchange=load;
  for(const k of ["size","opacity","grid","z"])$(k).oninput=redraw;
  $("orbit").onclick=()=>reset();$("top").onclick=()=>reset(0,Math.PI/2);$("side").onclick=()=>reset(Math.PI/2,.055);
  document.onkeydown=e=>{
    if(["INPUT","SELECT"].includes(e.target.tagName))return;
    if(e.key==="ArrowLeft")step(i-1);if(e.key==="ArrowRight")step(i+1);
  };
  new ResizeObserver(redraw).observe(scene);
}
async function start(){
  index=await request("index.json");
  if(demo){
    $("title").textContent="Radar support preview";
    $("compare").querySelector('[value="measured"]').remove();$("condition").hidden=true;$("compare").value="other";
  }
  if(Object.keys(index.arms).length===1)$("compare").querySelector('[value="other"]').remove();
  const meta=Object.values(index.arms)[0];
  if(meta.preview){
    $("title").textContent="R2 · EMA "+meta.epoch+" · L4 fog · future +"+meta.future;
    document.title=$("title").textContent;
    $("condition").hidden=true;
    $("compare").add(new Option("Clean / fog / R2","triple"));
    $("compare").value="triple";
  }
  for(const n of [20,5])if(index.arms[n])$("arm").add(new Option(n+" sweeps",n));
  index.levels.forEach((v,j)=>$("fog").add(new Option(j?"L"+j+" · "+v:"L0 · clear",j)));
  $("fog").value=demo?"0":"4";
  $("timeline").max=index.ids.length-1;
  i=Math.max(0,index.ids.indexOf("00210"));
  index.ids.forEach(id=>$("available").append(new Option(id,id)));
  for(const [label,layers] of Object.entries(presets)){
    const b=document.createElement("button");b.textContent=label;
    b.onclick=()=>{preset=label;on=new Set(layers.split(" "));sync()};$("presets").append(b);
  }
  $("presets").firstChild.click();
  $("guide").textContent="The model covers the radar field within X 0–51.2 m, Y ±25.6 m and Z −3 to 2 m. The support rule requires six distinct radar voxels within 1.6 m of a voxel centre. Counts use the full view regardless of display filters. "+
    (demo?"Blue shows radar support before localization. Yellow shows filtered returns. Stack histories can be shorter at sequence starts.":
    "XGBoost scores 2 m columns. Orange tiles pass the cutoff, blue tiles fall below it. Click a point to read its column score. Radar support splits into rejected cells, protected measured sites and eligible empty sites. R2 can only add to eligible sites. A hit matches any missing clean voxel, including ground. The three miss layers divide all unrecovered voxels. Input-only voxels need not be fog particles. Non-ground counts use estimated clean ground labels. IoU compares all occupied cells in the model region against the clean scan. The side panel describes the right view.");
  controls();await load();
}
start().catch(e=>{warning(e.message,true);console.error(e)});
