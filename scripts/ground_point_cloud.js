// Offline orthographic point-cloud viewer. Coordinates stay in the LiDAR frame, in metres.
(() => {
  const ui = name => document.getElementById('pc-' + name);
  if (!data.examples.length) {
    const buttons = document.querySelectorAll('nav button');
    buttons[0].disabled = true;
    buttons[1].click();
    return;
  }
  const canvas = ui('canvas'), ctx = canvas.getContext('2d');
  const vertical = !!data.planeMode;
  const trained = vertical && !!data.checkpoint;
  let predicted, modelXYZ, scores, positive, cutoff;
  if(vertical) {
    ui('band-label').hidden=false;
    ui('source').parentElement.hidden=true;
    ui('mode').parentElement.firstChild.textContent='Display Δz ';
    ui('mode').replaceChildren(...[1,5,10].map(s=>new Option(s+'×',s)));
    if(trained) {
      ui('model-label').hidden=false;
      ui('plane-tools').hidden=false;
      ui('ransac').checked=false;
      ui('residual').checked=false;
      cutoff=data.checkpoint.threshold;
      ui('threshold').oninput=()=>{cutoff=Number(ui('threshold').value);updatePrediction()};
      ui('tuned').onclick=()=>{cutoff=data.checkpoint.threshold;updatePrediction()};
      ui('model').onchange=requestDraw;
    }
    ui('band').onchange=requestDraw;
  }
  function updatePrediction() {
    const frame=data.examples[ui('frame').selectedIndex];
    const keep=[];
    let tp=0;
    if(cutoff!==null) {
      for(let i=0;i<scores.length;i++) if(scores[i]>=cutoff) {
        keep.push(modelXYZ[3*i],modelXYZ[3*i+1],modelXYZ[3*i+2]);
        tp+=positive[i];
      }
    }
    predicted=new Float32Array(keep);
    ui('threshold').value=cutoff===null?1:cutoff;
    ui('cutoff').textContent=cutoff===null?'No additions':fmt(cutoff,6);
    ui('nmodel').textContent=num(keep.length/3);
    const fp=keep.length/3-tp;
    ui('score').textContent='Frame ground IoU '+fmt(100*tp/Math.max(1,frame.reference+fp),2)+'% · '+num(tp)+' TP · '+num(fp)+' FP';
    requestDraw();
  }
  const cleanColor = '#76dcff', faultyColor = '#80ee94', planeColor = '#ffb348', residualColor = '#ff74ba';
  let clean, faulty, additions, candidates, matched, pairs, bounds, subset, yaw, pitch;
  let zoom, dx, dy, focus, drag, pending, selected = -1, pointer = null;
  let defaultStatus = '';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  function decode(encoded) {
    const s = atob(encoded), bytes = new Uint8Array(s.length);
    for (let i=0; i<s.length; ++i) bytes[i] = s.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  function extent(...clouds) {
    const limits = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (const xyz of clouds) {
      for (let i=0; i<xyz.length; i+=3) {
        for (let j=0; j<3; ++j) {
          limits[j] = Math.min(limits[j], xyz[i+j]);
          limits[j+3] = Math.max(limits[j+3], xyz[i+j]);
        }
      }
    }
    return limits;
  }
  function requestDraw() {
    if (!pending) pending = requestAnimationFrame(render);
  }
  function preset(a, b, close = false) {
    yaw = a; pitch = b; focus = close; zoom = 1; dx = dy = 0;
    pointer = null; selected = -1;
    requestDraw();
  }
  const orbit = () => preset(.52, .47);
  const ransacPoints = () => [additions, candidates, matched][ui('source').selectedIndex];
  function updateLayers() {
    ui('nransac').textContent = num(ransacPoints().length / 3);
    const full = ui('mode').selectedIndex === 1;
    const source = ['Scored additions are filtered to one point per permitted voxel.',
      'All candidate rays show the initial plane intersections before voxel filtering.',
      'Matched rays show the exact RANSAC origins of the training residuals.'][ui('source').selectedIndex];
    ui('description').textContent = vertical ?
      'Orange samples the continuous fit on the XY grid. The band contains up to three unobserved voxels per column. Pink lines show clean targets. Display scaling changes only their length.' :
      source + (full ?
      ' Pink lines connect each matched intersection to the clean XYZ return, including the offset.' :
      ' Pink lines show the signed range correction to the clean projection for each positive target.');
    selected = -1; pointer = null;
    requestDraw();
  }
  function loadFrame(index) {
    ui('frame').selectedIndex = index;
    const frame = data.examples[index];
    clean = decode(frame.clean);
    faulty = decode(frame.faulty);
    additions = decode(frame.ransac);
    candidates = decode(frame.candidates);
    if(vertical) ui('nband').textContent=num(candidates.length/3);
    if(trained) {
      modelXYZ=decode(frame.predictions);
      scores=decode(frame.scores);
      positive=Uint8Array.from(atob(frame.positive),v=>v.charCodeAt(0));
      updatePrediction();
    }
    pairs = frame.points;
    matched = new Float32Array(pairs.length*3);
    const ends = new Float32Array(matched.length);
    let absolute = 0;
    pairs.forEach((v,i) => {
      matched.set(v.slice(2,5), i*3);
      ends.set(v.slice(5,8), i*3);
      absolute += Math.abs(v[1]);
    });
    bounds = extent(clean, faulty, candidates);
    subset = extent(matched, ends);
    ui('nclean').textContent = num(clean.length / 3);
    ui('nfaulty').textContent = num(faulty.length / 3);
    ui('nresidual').textContent = num(pairs.length);
    defaultStatus = vertical ? 'Frame '+frame.id+'   ·   Mean |Δz| '+fmt(absolute/pairs.length,4)+' m   ·   Band covers '+num(pairs.length)+' / '+num(frame.reference)+' missing ground voxels' :
                    'Frame ' + frame.id + '   ·   Mean absolute range correction ' +
                    fmt(absolute / pairs.length, 3) + ' m   ·   ' + num(pairs.length) + ' positive targets';
    updateLayers(); orbit();
  }
  function render() {
    pending = 0;
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
      canvas.width = Math.round(w*ratio); canvas.height = Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const ay = Math.sin(yaw), by = Math.cos(yaw), ap = Math.sin(pitch), bp = Math.cos(pitch);
    const box = focus ? subset : bounds;
    const sx = Math.max(1,box[3]-box[0]), sy = Math.max(1,box[4]-box[1]), sz = Math.max(.5,box[5]-box[2]);
    const cx=(box[0]+box[3])/2, cy=(box[1]+box[4])/2, cz=(box[2]+box[5])/2;
    const k=zoom*Math.min((w-45)/(sx*Math.abs(ay)+sy*Math.abs(by)),
      (h-50)/((sx*Math.abs(by)+sy*Math.abs(ay))*Math.abs(ap)+sz*bp));
    const X=k*ay, Y=-k*by, U=-k*by*ap, V=-k*ay*ap, Z=-k*bp;
    const ox=w/2+dx-X*cx-Y*cy, oy=h/2+dy-U*cx-V*cy-Z*cz;
    const project=(x,y,z)=>[ox+X*x+Y*y, oy+U*x+V*y+Z*z];
    function line(a,b,color,width=1) {
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
      ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
    }
    function circle(x,y,r,color) {
      ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
    }
    function label(x,y,text,color='#bfd1e1',align='center') {
      ctx.font='12px system-ui';ctx.textAlign=align;ctx.fillStyle=color;
      ctx.strokeStyle='#0b1925';ctx.lineWidth=3;ctx.strokeText(text,x,y);ctx.fillText(text,x,y);
    }
    if (Math.abs(pitch)>.05) {
      for(let i=0;i<=32;i+=4) {
        line(project(i,-16,-2),project(i,16,-2),'#21394b');
        line(project(0,i-16,-2),project(32,i-16,-2),'#21394b');
      }
    }
    function dots(points,size,color,alpha) {
      ctx.fillStyle=color;ctx.globalAlpha=alpha;
      const left=ox-size/2, top=oy-size/2;
      for(let i=0;i<points.length;i+=3) {
        const x=points[i],y=points[i+1],u=left+X*x+Y*y,v=top+U*x+V*y+Z*points[i+2];
        if(u>=-size && v>=-size && u<w && v<h)ctx.fillRect(u,v,size,size);
      }
      ctx.globalAlpha=1;
    }
    const showClean=ui('clean').checked, showFaulty=ui('faulty').checked;
    const showPlane=ui('ransac').checked, showResidual=ui('residual').checked;
    const pointSize=clamp(k*.08,1.3,3.8);
    if(showClean) dots(clean,pointSize,cleanColor,(showPlane || showResidual) ? .46 : .82);
    // Draw the surviving returns on top so missing sectors remain blue.
    if(showFaulty) dots(faulty,pointSize,faultyColor,showClean ? .94 : .8);
    const showBand=vertical && ui('band').checked, showModel=trained && ui('model').checked;
    if(showBand) dots(candidates,clamp(k*.065,1.1,3),'#d1dce9',.48);
    if(showPlane) dots(ransacPoints(),clamp(k*.14,2.4,5),planeColor,vertical?.48:.94);
    if(showModel) dots(predicted,clamp(k*.17,3.2,6),'#c6a2ff',1);
    selected=-1;
    if(showResidual) {
      const full=ui('mode').selectedIndex===1;
      let minDist=9*9, highlight;
      for(let i=0;i<pairs.length;++i) {
        const [range,r,x,y,z,a,b,c]=pairs[i];
        const f=vertical?1:1+r/range, start=project(x,y,z);
        const end=vertical?project(x,y,z+r*Number(ui('mode').value)):full?project(a,b,c):project(x*f,y*f,z*f);
        line(start,end,residualColor,1.5);
        circle(end[0],end[1],1.8,residualColor);
        if(!pointer) continue;
        const u=end[0]-start[0],v=end[1]-start[1],px=pointer[0]-start[0],py=pointer[1]-start[1];
        const t=clamp((px*u+py*v)/(u*u+v*v||1),0,1);
        const dist=(px-t*u)**2+(py-t*v)**2;
        if(dist<minDist){minDist=dist;selected=i;highlight=[start,end]}
      }
      if(highlight) {
        line(...highlight,'white',2.5);
        circle(...highlight[0],4,'white');circle(...highlight[1],4,residualColor);
      }
    }
    if(selected>=0) {
      const [d,r,x,y,z,a,b,c]=pairs[selected];
      ui('status').textContent=vertical?'Plane Z '+fmt(z,4)+' m · Clean Z '+fmt(c,4)+' m · Δz '+sign(r)+' m' :
        'RANSAC '+fmt(d,3)+' m   ·   Clean projection '+fmt(d+r,3)+
        ' m   ·   Signed residual '+sign(r)+' m   ·   XYZ distance '+fmt(Math.hypot(a-x,b-y,c-z),3)+' m';
    } else {
      ui('status').textContent=defaultStatus;
    }
    if(!showClean&&!showFaulty&&!showPlane&&!showResidual&&!showBand&&!showModel) label(w/2,h/2,'Select a layer to display its points');
    const unit=10**Math.floor(Math.log10(95/k));
    const metres=[5,2,1].find(m=>m*unit*k<=95)*unit;
    const x0=w-18-metres*k;
    line([x0,h-18],[w-18,h-18],'#bfd1e1',2);
    label((x0+w-18)/2,h-26,Number(metres.toPrecision(3))+' m');
    const origin=[52,h-50];
    for(const [u,v,name,col] of [[X,U,'x','#ffb348'],[Y,V,'y','#76dcff'],[0,Z,'z','#ff74ba']]) {
      if(Math.hypot(u,v)<.2*k) continue;
      line(origin,[origin[0]+u*28/k,origin[1]+v*28/k],col,2);
      label(origin[0]+u*39/k,origin[1]+v*39/k+4,name,col);
    }
  }
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,yaw,pitch,dx,dy,pan:e.shiftKey||e.button!==0};
    pointer=null;
  };
  canvas.onpointermove=e=>{
    if(drag) {
      const a=e.clientX-drag.x,b=e.clientY-drag.y;
      if(drag.pan){dx=drag.dx+a;dy=drag.dy+b}
      else {yaw=drag.yaw+a*.008;pitch=clamp(drag.pitch+b*.008,-Math.PI/2,Math.PI/2)}
    } else if(ui('residual').checked) pointer=[e.offsetX,e.offsetY];
    requestDraw();
  };
  canvas.onlostpointercapture=()=>{drag=null};
  canvas.onpointerleave=()=>{pointer=null;requestDraw()};
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    const next=clamp(zoom*Math.exp(-e.deltaY*.0015),.2,60);
    const x=e.offsetX-canvas.clientWidth/2,y=e.offsetY-canvas.clientHeight/2;
    dx=x-(x-dx)*next/zoom;dy=y-(y-dy)*next/zoom;zoom=next;
    pointer=null;requestDraw();
  },{passive:false});
  for(const name of ['clean','faulty','ransac','residual','source','mode'])ui(name).onchange=updateLayers;
  ui('orbit').onclick=orbit;
  ui('top').onclick=()=>preset(0,Math.PI/2);
  ui('side').onclick=()=>preset(Math.PI/2,0);
  ui('focus').onclick=()=>preset(yaw,pitch,true);
  ui('full').hidden=!document.fullscreenEnabled;
  ui('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('pc').requestFullscreen();
  document.addEventListener('fullscreenchange',()=>{ui('full').textContent=document.fullscreenElement?'Exit full screen':'Full screen'});
  data.examples.forEach(f=>ui('frame').add(new Option(f.id,f.id)));
  ui('frame').onchange=()=>{
    if(!vertical) {
      $('frame').selectedIndex=ui('frame').selectedIndex;
      choose();
    }
    loadFrame(ui('frame').selectedIndex);
  };
  if(!vertical) $('frame').addEventListener('change',()=>loadFrame($('frame').selectedIndex));
  new ResizeObserver(requestDraw).observe(canvas);
  loadFrame(0);
})();
