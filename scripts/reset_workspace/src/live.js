import {decode,diagnostic} from './atlas.js';
import {Grid,defaults,initialPins,query,solve,reasons as names,axisLimits} from './live-grid.js';
import {makeView} from './space.js';
const root=document.getElementById('mw26'),$=id=>root.querySelector('#'+id),all=q=>Array.from(root.querySelectorAll(q));
const icons={
 axes:'M5 4v15h15m-15 0 12-12M3 6l2-3 2 3M17 17l3 2-3 2M14 7h3v3',
 about:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5M12 8h.01',
 load:'M3 8v11a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V8H3ZM3 8V5a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2',
 download:'M12 3v12m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4',
 rotate:'M3 4v6h6M3 10a9 9 0 1 1 1 7',undo:'M9 4 3 10l6 6M3 10h11a6 6 0 0 1 6 6v4',
 cube:'M12 2 2 7v10l10 5 10-5V7ZM2 7l10 5 10-5M12 12v10',
 capsule:'M5 12l7-7a5 5 0 0 1 7 7l-7 7a5 5 0 0 1-7-7ZM8 9l7 7',
 hand:'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 slice:'M2 12 12 6 22 12 12 18ZM2 17l10 5 10-5M2 7l10-5 10 5',
 close:'m6 6 12 12m0-12L6 18'
};
for(const el of all('[data-icon]'))el.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[el.dataset.icon]+'"/></svg>';
const homeExtent=[160,200,200,160,140,200],dirs=['向后','向前','向内','向外','向下','向上'],hands=['左手','右手'];
const palette=['transparent','var(--arm)','var(--red)','var(--amber)','var(--off)','var(--miss)','var(--miss)'];
const labels=['上躯干','下躯干','左前臂','左夹爪','右前臂','右夹爪'];
const pref='mz2603-a2-live-workspace-v2';
function options(){return {side:0,panel:"hip",gain:false,axes:true,bounds:true,blocked:true,caps:false,solo:false,map:false,level:0}}
const press=(el,on)=>el.setAttribute('aria-pressed',String(!!on)),fmt=x=>x.toLocaleString('en-US'),clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi));
let toast;
function msg(text){$('message').textContent=text;$('message').hidden=false;clearTimeout(toast);toast=setTimeout(()=>$('message').hidden=true,3600)}
function savefile(name,body,mime){
 const href=URL.createObjectURL(new Blob([body],{type:mime})),link=document.createElement('a');
 link.href=href;link.download=name;root.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(href),30000)
}

function matches(o){
 const num=(v,lo,hi)=>Number.isFinite(v)&&v>=lo&&v<=hi;
 const pair=(l,n,f)=>Array.isArray(l)&&l.length===2&&l.every(row=>Array.isArray(row)&&row.length===n&&row.every(f));
 return o&&['box','ellipsoid'].includes(o.shape)&&[3,5].includes(o.samples)&&[10,20,40].includes(o.grid)
 &&['mirror','hipRange','linkRot','rotRange','follow'].every(k=>typeof o[k]==='boolean')
 &&pair(o.limits,6,(v,k)=>Number.isInteger(v)&&num(v,20,axisLimits[k]))&&pair(o.rpy,3,v=>num(v,-180,180))
 &&pair(o.spread,3,v=>num(v,0,90))&&num(o.yaw,-60,60)&&num(o.pitch,0,45.83662)
 &&num(o.yawLo,-60,o.yawHi)&&num(o.yawHi,o.yawLo,60)&&num(o.pitchLo,0,o.pitchHi)&&num(o.pitchHi,o.pitchLo,45.83662)
 &&num(o.angle,5,180)&&num(o.margin,0,50);
}
function same(a,b){return JSON.stringify(a)===JSON.stringify(b)}
async function boot(){
 const meta=JSON.parse(document.getElementById('mw-data').textContent);
 const model=await decode(document.getElementById('mw-mesh').textContent.trim());
 const A=new Grid(meta),ui=options();
 let cfg=defaults(),pose,regions,view,targetAt=()=>null,ref,pins,seq=0,timer,control,queryLast,busy=true,refKey,ms=0;
 let preferred=null;
 try{const saved=JSON.parse(localStorage.getItem(pref));if(matches(saved))cfg=saved}catch{}
 pins=initialPins(cfg);
 function remember(){try{localStorage.setItem(pref,JSON.stringify(cfg))}catch{}}
 const pct=e=>e.style.setProperty('--pct',((+e.value-e.min)/(e.max-e.min)*100)+'%');
 function setLength(k,v){
  v=clamp(Math.round(v),20,A.limit[k]);
  if(cfg.limits[ui.side][k]===v)return;
  cfg.limits[ui.side][k]=v;
  if(cfg.mirror)cfg.limits[1-ui.side][k]=v;
  schedule();
 }
 const inputs=[];
 function addSetting(label,axis,key,min,max,step,get,set,unit,container){
  const wrap=document.createElement('div');wrap.className='setting';
  wrap.innerHTML='<label for="s'+key+'">'+(axis?'<span class="axis">'+axis+'</span>':'')+label+'</label><input id="s'+key+'" type="range"><div class="field"><input id="t'+key+'" type="number" inputmode="decimal" aria-label="'+label+' '+unit+'"><span>'+unit+'</span></div>';
  $(container).appendChild(wrap);
  const [slider,field]=wrap.querySelectorAll('input');
  slider.min=field.min=min;slider.max=field.max=max;slider.step=step;field.step=step<1?step:1;
  slider.oninput=()=>{pct(slider);set(+slider.value)};
  field.onchange=()=>{
   if(field.value.trim()!==''){const x=clamp(Math.round(field.valueAsNumber*(step<1?100:1))/(step<1?100:1),min,max);if(Number.isFinite(x))set(x)}
   field.value=String(get())
  };
  field.onkeydown=e=>{if(e.key==='Enter')field.blur();if(e.key==='Escape'){field.value=String(get());field.blur()}};
  inputs.push(()=>{slider.value=get();if(field.valueAsNumber!==get()&&field!==document.activeElement)field.value=get();pct(slider)})
 }
 for(const i of [1,0,3,2,5,4])addSetting(dirs[i],['−X','+X','Y','Y','−Z','+Z'][i],i,20,A.limit[i],10,()=>cfg.limits[ui.side][i],x=>setLength(i,x),'mm','bounds');
 addSetting('关节偏差','','ang',5,180,1,()=>cfg.angle,v=>{cfg.angle=v;schedule()},'°','safety');
 addSetting('最小间距','','gap',0,50,1,()=>cfg.margin,v=>{cfg.margin=v;schedule()},'mm','safety');
 function cameras(mode){for(const el of all('[data-cam]'))press(el,el.dataset.cam===mode)}
 $('closemap').onclick=()=>{ui.map=false;paint()};
 $('level').oninput=e=>{ui.level=+e.target.value;drawMap();view.paintMap()};
 $('info').onclick=()=>$('details').showModal();
 $('closeinfo').onclick=()=>$('details').close();
 $('details').onclick=e=>{if(e.target===$('details')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close()}};
 const canvas=$('map');
 function mapTip(ev){
  const i=targetAt(ev);
  $('hover').textContent=i==null?'点击彩色保留点，预览对应的关节姿态':
   names[regions[ui.side].state[i]]+'　ΔX '+Math.round(A.delta(ui.side,i)[0]*1000)+'　ΔY '+Math.round(A.delta(ui.side,i)[1]*1000)+' mm';
 }
 canvas.onpointermove=mapTip;
 canvas.onpointerleave=()=>$('hover').textContent='点击彩色保留点，预览对应的关节姿态';
 canvas.onclick=e=>{const i=targetAt(e);if(i!=null){mapTip(e);choose(ui.side,i)}};
 function drawMap(){
  const s=ui.side,c=regions[s],sign=s?-1:1,lo=c.lo,hi=c.hi;
  $('sectionmap').hidden=!ui.map;
  if(!ui.map)return;
  $('hover').textContent='点击彩色保留点，预览对应的关节姿态';
  $('sectionlabel').textContent=hands[s]+' · 水平切片';
  const slider=$('level');
  slider.min=lo[2]*A.h;slider.max=hi[2]*A.h;slider.step=A.h;
  ui.level=clamp(ui.level,+slider.min,+slider.max);slider.value=ui.level;pct(slider);
  $('levelval').textContent=(ui.level>0?'+':'')+ui.level+' mm';
  const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
  canvas.width=2*w;canvas.height=2*h;
  const ctx=canvas.getContext('2d'),style=getComputedStyle(root),color=k=>style.getPropertyValue('--'+k).trim();
  ctx.scale(2,2);ctx.fillStyle=color('muted');ctx.textAlign='center';ctx.font='11px system-ui';
  const nx=hi[0]-lo[0]+1,ny=hi[1]-lo[1]+1,p=Math.min((h-44)/nx,(w-54)/ny);
  const px=w/2+sign*(hi[1]+lo[1])*p/2,py=h/2+(hi[0]+lo[0])*p/2;
  ctx.fillText('+X  前',w/2,13);ctx.fillText('后',w/2,h-5);ctx.fillText('左',11,h/2);ctx.fillText('右',w-11,h/2);
  const colors=['',color(s?'right':'left'),color('red'),color('amber'),color('off'),color('miss'),color('miss')];
  for(let x=lo[0];x<=hi[0];x++)for(let y=lo[1];y<=hi[1];y++){
   const i=A.id(x,y,ui.level/A.h),k=c.state[i];
   if(k===0)continue;
   ctx.fillStyle=colors[k];ctx.fillRect(px-y*p*sign-p*.46,py-x*p-p*.46,p*.92,p*.92);
  }
  const [vx,vy,vz]=pose[s].i<0?[0,0,NaN]:A.xyz(pose[s].i);
  function marker(x,y,rr){
   ctx.beginPath();ctx.arc(px-y*p*sign,py-x*p,rr,0,Math.PI*2);
   ctx.strokeStyle=color('paper');ctx.lineWidth=4;ctx.stroke();ctx.strokeStyle=color('ink');ctx.lineWidth=1.5;ctx.stroke();
  }
  if(ui.level===0)marker(0,0,3);
  if(vz*A.h===ui.level)marker(vx,vy,5);
  targetAt=ev=>{
   const rect=canvas.getBoundingClientRect();
   const x=Math.round((py-(ev.clientY-rect.top))/p),y=Math.round(sign*(px-(ev.clientX-rect.left))/p);
   if(x<lo[0]||x>hi[0]||y<lo[1]||y>hi[1])return null;
   const i=A.id(x,y,ui.level/A.h);return c.state[i]?i:null;
  }
 }
 new ResizeObserver(()=>{if(ui.map&&regions)drawMap()}).observe(canvas);
 const deg=v=>+(Math.abs(v)<.05?0:v.toFixed(1))+'°';
 function hip(key,label,min,max,panel){
  addSetting(label,'',key,min,max,.1,()=>cfg[key],x=>{
   cfg[key]=x;
   if(key.endsWith('Lo')){const high=key.slice(0,-2)+'Hi';cfg[high]=Math.max(x,cfg[high])}
   if(key.endsWith('Hi')){const low=key.slice(0,-2)+'Lo';cfg[low]=Math.min(x,cfg[low])}
   schedule();
  },'°',panel);
 }
 hip('yaw','偏航 Yaw',-60,60,'hipfixed');hip('pitch','前俯 Pitch',0,45.83662,'hipfixed');
 hip('yawLo','偏航下限',-60,60,'hipbounds');hip('yawHi','偏航上限',-60,60,'hipbounds');
 hip('pitchLo','前俯下限',0,45.83662,'hipbounds');hip('pitchHi','前俯上限',0,45.83662,'hipbounds');
 const mirrorRotation=()=>{
  const l=ui.side,r=1-l;
  cfg.rpy[r]=cfg.rpy[l].map((v,k)=>k===1?v:-v);cfg.spread[r]=cfg.spread[l].slice();
 };
 function resetAngles(){
  pins.forEach((p,s)=>p.r=cfg.rpy[s].slice());preferred=null;
 }
 for(const key of ['rpy','spread'])for(let j=0;j<3;j++){
  const center=key==='rpy';
  addSetting((center?'':'± ')+['横滚','俯仰','偏航'][j],['X','Y','Z'][j],key+j,center?-180:0,center?180:90,1,
   ()=>cfg[key][ui.side][j],x=>{cfg[key][ui.side][j]=x;if(cfg.linkRot)mirrorRotation();resetAngles();schedule()},'°',key)
 }
 function setTab(name){ui.panel=name;sync()}
 function sync(){
  const s=ui.side;root.dataset.side=s;
  for(const e of all('[data-panel]'))press(e,e.dataset.panel===ui.panel);
  for(const e of all('[data-editor]'))e.hidden=e.dataset.editor!==ui.panel;
  for(const e of all('[data-hold]'))press(e,cfg.follow===(e.dataset.hold==='follow'));
  for(const e of all('[data-waist]'))press(e,cfg.hipRange===(e.dataset.waist==='range'));
  for(const e of all('[data-n]'))press(e,+e.dataset.n===cfg.samples);
  for(const e of all('[data-rot]'))press(e,cfg.rotRange===(e.dataset.rot==='range'));
  for(const e of all('[data-select]'))press(e,+e.dataset.select===s);
  for(const e of all('[data-layer]'))press(e,ui[e.dataset.layer]);
  for(const e of all('[data-shape]'))press(e,cfg.shape===e.dataset.shape);
  $('hiprange').hidden=!cfg.hipRange;$('hipfixed').hidden=cfg.hipRange;
  $('spread').hidden=!cfg.rotRange;
  $('mirror').checked=cfg.mirror;$('linkRot').checked=cfg.linkRot;$('grid').value=cfg.grid;
  const ay=all('#bounds .axis');ay[2].textContent=s?'−Y':'+Y';ay[3].textContent=s?'+Y':'−Y';
  const Q=query(cfg,pins);
  $('nhips').textContent=Q.hips.length+' 组腰角';
  $('hipnote').textContent=cfg.hipRange?'保留任一腰角可达到的点。A2 侧倾锁定为 0°。':'偏航正值向左，前俯正值向前弯腰。A2 侧倾锁定为 0°。切换到“范围合并”可以叠加多个腰角的可达空间。';
  $('rotnote').textContent=cfg.rotRange?'取中心及各轴正负偏移，共 '+Q.rotations[s].length+' 种朝向。':'绕基座轴相对 Reset 旋转。朝向镜像时，左右手的横滚和偏航反号，俯仰同号。';
  inputs.forEach(fn=>fn());
 }
 function setBusy(b){
  busy=b;root.dataset.busy=b;$('computing').hidden=!b;$('computing').querySelector('b').textContent='重算中';
  for(const id of ['export','csv','compareToggle'])$(id).disabled=b;
 }
 function pointToPin(s,i){
  return {d:A.mm(s,i),r:Array.from(A.record(s,i).slice(2,5))};
 }
 function choose(s,i){
  if(busy)return;
  if(i==null||A.regions[s].state[i]!==1||regions[s].state[i]!==1){msg('该点未保留，请选蓝色或绿色区域');return}
  $('message').hidden=true;ui.side=s;
  const pin=pointToPin(s,i);preferred={s,d:pin.d};
  ui.level=pin.d[2];pins[s]=pin;
  A.select(s,i);paint();
  if(!cfg.follow)schedule(0);
 }
 function show(s,i=null){
  if(i===null)i=A.regions[s].nearest;
  if(i<0&&A.regions[1-s].nearest>=0){s=1-s;i=A.regions[s].nearest}
  A.select(s,i);
 }
 function selectSide(s){
  if(ui.side===s)return;
  ui.side=s;
  if(!busy&&A.preview){
   if(cfg.follow){show(s);preferred=A.preview.i>=0?{s:A.preview.s,d:A.mm(A.preview.s,A.preview.i)}:null}
   ui.level=Math.round((A.preview.hands[s].at[2]-A.base[s][2])*1000/A.h)*A.h;
   paint()
  }else sync()
 }
 function updateResult(){
  let i=null,s=preferred?.s??ui.side;
  if(preferred){
   const v=preferred.d.map((x,j)=>Math.round(x/A.h)*(j===1&&s?-1:1));
   const idx=A.id(...v);
   if(idx>=0&&idx<A.n&&A.regions[s].state[idx]===1&&same(A.xyz(idx),v))i=idx;
   else preferred=null;
  }
  show(s,i);ui.level=Math.round(ui.level/A.h)*A.h;
 }
 function compare(s){
  let add=0,lost=0;const now=A.regions[s],base=ref.regions[s];
  const filtered=new Uint8Array(A.n);
  for(let i=0;i<A.n;i++){
   if(now.state[i]===1&&base.state[i]!==1){filtered[i]=1;add++}
   else if(base.state[i]===1&&now.state[i]!==1)lost++;
  }
  return {add,lost,filtered,base:base.tally[1],net:add-lost};
 }
 function paint(){
  if(!A.preview)return;
  const s=ui.side,c=A.regions[s],vals=c.tally;
  const info=c.metrics;
  if(ui.gain&&!info.add)ui.gain=false;
  if(ui.gain&&(A.preview.s!==s||!info.filtered[A.preview.i]))show(s,info.filtered.indexOf(1));
  const g=A.preview;pose=g.hands;
  regions=A.regions.map(r=>ui.gain?{...r,state:r.metrics.filtered}:r);
  sync();
  $('kepttitle').textContent=hands[s]+'可用采样';
  $('kept').innerHTML='<b>'+fmt(vals[1])+'</b> / '+fmt(c.total)+'　'+(100*vals[1]/c.total).toFixed(1)+'%';
  const colors=palette.concat('var(--miss)');
  $('bar').innerHTML=vals.slice(1).map((v,k)=>'<span style="width:'+100*v/c.total+'%;background:'+colors[k+1]+'"></span>').join('');
  $('statkey').innerHTML=(vals[6]?[6]:[2,3,4,5]).map(k=>'<span><i class="key" style="background:'+colors[k]+'"></i>'+names[k]+'<strong>'+fmt(vals[k])+'</strong></span>').join('');
  $('compare').innerHTML='锁腰 '+fmt(info.base)+' 点　<strong>'+(info.net>0?'净增 '+fmt(info.net):info.net<0?'净减 '+fmt(-info.net):'总数持平')+'</strong>';
  $('compare').title='新增 '+fmt(info.add)+' 点，减少 '+fmt(info.lost)+' 点';
  $('compareToggle').disabled=busy||(!info.add&&!ui.gain);
  $('compareToggle').textContent=ui.gain?'显示全部':'看新增点';
  press($('compareToggle'),ui.gain);
  const q=queryLast,usable=A.flags.filter(v=>v[1-s]===1).length;
  const fail=vals[6]>0||!vals[1];
  $('feedback').classList.toggle('warn',fail);
  $('feedback').textContent=vals[6]?'另一手无法保持所选位姿。可清除选点或切换为随腰转动。':!vals[1]?'未找到保留点，请调整范围或姿态。':ui.gain?'仅显示新增 '+fmt(info.add)+' 点。切换后可查看全部区域。':(cfg.follow?'腰角 '+q.hips.length+' 组':'另一手可保持 '+usable+'/'+q.hips.length+' 组腰角')+'　·　朝向 '+q.rotations[s].length+' 种　·　'+(ms>1000?(ms/1000).toFixed(1)+' s':ms+' ms');
  $('pitchlabel').classList.toggle('adapt',A.h!==cfg.grid);
  $('pitchlabel').textContent=A.h!==cfg.grid?'实际 '+A.h+' mm · 自动调整':'实算 '+A.h+' mm';
  for(let j=0;j<2;j++)$('pose'+j).innerHTML=pose[j].at.map((v,k)=>'<span>'+'XYZ'[k]+'<strong>'+Math.round(v*1000)+'</strong></span>').join('');
  const pair=diagnostic(meta,g.caps)[0];
  $('nearest').textContent=g.valid?g.gap.toFixed(1):'—';
  $('pair').textContent=g.valid?labels[pair.a]+' · '+labels[pair.b]:'未取得可行解';
  const state=!g.valid?'仅展示腰部 · 无可行解':ui.gain?'新增区域':pose.every(p=>p.angle<.001)&&g.hip.every(v=>v===0)?'Reset 姿态':hands[g.s]+'姿态预览';
  $('mode').textContent=state+'　偏航 '+deg(g.hip[0])+'　前俯 '+deg(g.hip[1]);
  $('witness').textContent=g.valid?hands[s]+'　'+pose[s].r.map((v,k)=>'XYZ'[k]+' '+deg(v)).join('　'):'双臂为复位关节角';
  drawMap();view.update({pose,cfg,ui,regions});
 }
 async function refresh(id){
  try{
   const t=performance.now(),Q=query(cfg,pins);control=new AbortController();
   const sig=control.signal,Q0={...Q,hips:[[0,0]]};
   const key=JSON.stringify(Q0);
   const raw=await solve(Q,sig);
   if(id!==seq)return;
   if(same(Q.hips,[[0,0]])){ref=null;refKey=null}
   else if(!ref||refKey!==key){
    const r=await solve(Q0,sig);if(id!==seq)return;
    ref=new Grid(meta);ref.load(Q0,r);refKey=key
   }
   A.load(Q,raw);queryLast=Q;
   if(!ref)ref=A;
   A.regions.forEach((c,s)=>c.metrics=compare(s));
   updateResult();ms=Math.round(performance.now()-t);
   setBusy(false);paint();$('loading').hidden=true;root.dataset.loaded='1';root.dataset.revision=id;
  }catch(e){
   if(id!==seq||e.name==='AbortError')return;
   console.error(e);$('loading').textContent='暂时无法重算。请运行目录里的 start.sh，再刷新页面。 '+e.message;
   $('loading').hidden=false;$('computing').hidden=true;root.dataset.busy='error'
  }
 }
 function schedule(wait=165){
  for(let s=0;s<2;s++){
   const d=pins[s].d.map((v,k)=>v*(s&&k===1?-1:1)),lim=cfg.limits[s];
   const u=d.map((v,k)=>Math.abs(v)/lim[2*k+(v>0?1:0)]);
   if(Math.max(...u)>1||(cfg.shape==='ellipsoid'&&u.reduce((a,v)=>a+v*v,0)>1.0000001)){
    pins[s]=initialPins(cfg)[s];if(preferred?.s===s)preferred=null;
    if(!cfg.follow)msg(hands[s]+'原选点超出范围，已恢复参考位置')
   }
  }
  const id=++seq;clearTimeout(timer);control?.abort();setBusy(true);sync();remember();
  timer=setTimeout(()=>refresh(id),wait)
 }
 view=makeView(root,A,model,{length:setLength,directions:dirs,choose,blocked:k=>msg(names[k]+'，请在切片中选择蓝色或绿色保留点'),free:()=>cameras(null)});
 for(const e of all('[data-cam]'))e.onclick=()=>{cameras(e.dataset.cam);view.view(e.dataset.cam)};
 for(const e of all('[data-select]'))e.onclick=()=>selectSide(+e.dataset.select);
 for(const e of all('[data-panel]'))e.onclick=()=>setTab(e.dataset.panel);
 for(const e of all('[data-layer]'))e.onclick=()=>{if(busy)return;const k=e.dataset.layer;ui[k]=!ui[k];paint()};
 for(const e of all('[data-shape]'))e.onclick=()=>{cfg.shape=e.dataset.shape;schedule(0)};
 for(const e of all('[data-waist]'))e.onclick=()=>{cfg.hipRange=e.dataset.waist==='range';schedule(0)};
 for(const e of all('[data-n]'))e.onclick=()=>{cfg.samples=+e.dataset.n;schedule(0)};
 for(const e of all('[data-rot]'))e.onclick=()=>{cfg.rotRange=e.dataset.rot==='range';resetAngles();schedule(0)};
 for(const e of all('[data-hold]'))e.onclick=()=>{
  if(cfg.follow===(e.dataset.hold==='follow'))return;
  cfg.follow=e.dataset.hold==='follow';
  if(!cfg.follow){const p=initialPins(cfg);if(!busy&&A.preview?.valid)p[A.preview.s]=pointToPin(A.preview.s,A.preview.i);pins=p}
  schedule(0)
 };
 $('mirror').onchange=e=>{cfg.mirror=e.target.checked;if(cfg.mirror)cfg.limits[1-ui.side]=cfg.limits[ui.side].slice();schedule(0)};
 $('linkRot').onchange=e=>{cfg.linkRot=e.target.checked;if(cfg.linkRot)mirrorRotation();resetAngles();schedule(0)};
 $('grid').onchange=e=>{cfg.grid=+e.target.value;schedule(0)};
 $('compareToggle').onclick=()=>{
  $('message').hidden=true;
  ui.gain=!ui.gain;
  if(ui.gain){
   const r=A.regions[ui.side],i=r.metrics.filtered.indexOf(1);
   if(i!==-1){show(ui.side,i);ui.level=A.xyz(i)[2]*A.h}
  }else updateResult();
  paint()
 };
 $('zero').onclick=()=>{
  Object.assign(cfg,{hipRange:false,yaw:0,pitch:0,rotRange:false,rpy:[[0,0,0],[0,0,0]]});
  pins=initialPins(cfg);preferred=null;ui.level=0;ui.gain=false;schedule(0)
 };
 $('defaults').onclick=()=>{cfg=defaults();pins=initialPins(cfg);preferred=null;Object.assign(ui,options());view.view('iso');cameras('iso');schedule(0)};
 $('home').onclick=()=>{pins=initialPins(cfg);preferred=null;ui.level=0;ui.gain=false;schedule(0)};
 function snapshot(){
  const w=A.preview;
  const side=s=>{
   const u=A.regions[s],h=w.hands[s],m=u.metrics;
   return {origin_m:A.base[s],axis_y_outward:s?-1:1,counts:Object.fromEntries(names.slice(1).map((name,k)=>[name,u.tally[k+1]])),locked_waist:{count:m.base,gained:m.add,lost:m.lost},preview:{position_m:h.at,rpy_delta_deg:h.r,q_rad:h.q,transform:h.t.toArray()}};
  };
  return {schema:'mz2603.reset-workspace/2',source:'A2@P2',frame:'base_link',points:['Larm09_link','Rarm09_link'],
   settings:cfg,query:{...queryLast,pins},active:ui.side,selected:w.valid?{s:w.s,d:A.mm(w.s,w.i)}:null,
   left:side(0),right:side(1),arm_extent_order:['back','forward','inward','outward','down','up'],resolution_mm:A.h,
   reset:{names:meta.names,q_rad:meta.q,head_rad:meta.head,tcp_reset_transform:meta.tcp},
   policy:{static_only:true,exact_only:true,allow_translated_goal:false,theta_rad:meta.theta,theta_half_range_rad:meta.halfTheta,theta_step_rad:meta.step,
    orientation_deg:'Rz(yaw) Ry(pitch) Rx(roll) R_reset, base_link. RPY order XYZ',preview_transform:'column major',waist_deg:'yaw,pitch; roll=0',joint_constraint:'absolute deviation per arm joint',other_arm:cfg.follow?'reset arm joint angles at shared sampled waist':'fixed base_link target per query.pins (d in mm, r in deg)',require_continuous_recheck:true},
   preview:{valid:w.valid,waist_deg:[...w.hip,0],q_rad:[...w.hip.map(a=>a*Math.PI/180),0,...pose[0].q,...pose[1].q],motor_rad:w.motors,min_gap_mm:w.gap},
   collision:{capsule_settings:meta.collision,reset_capsules_m:meta.capsules,pairs:meta.pairs.map(p=>p.slice(0,2)),clearance_tolerance_mm:.002,preview_capsules_m:w.caps},
   fingerprints:{...meta.hashes,mesh:meta.meshHash,solver:meta.engineHash}}
 }
 $('export').onclick=()=>{if(busy)return;savefile('MZ2603-Waist-Workspace.json',JSON.stringify(snapshot(),null,2),'application/json');msg('已导出重算参数和双臂姿态')};
 $('csv').onclick=()=>{
  if(busy)return;
  const rows=['side,x_mm,y_mm,z_mm,dx_mm,dy_mm,dz_mm,waist_yaw_deg,waist_pitch_deg,waist_roll_deg,roll_delta_deg,pitch_delta_deg,yaw_delta_deg,min_gap_mm,new_vs_locked,'+['L','R'].flatMap(side=>Array.from({length:7},(_,k)=>side+(k+1)+'_rad')).join(',')];
  for(const s of [0,1]){
   const c=A.regions[s];
   for(let i=0;i<A.n;i++)if(c.state[i]===1){
    const a=A.record(s,i);
    rows.push([s?'R':'L',...A.pos(s,i).map(x=>(1000*x).toFixed(4)),...A.mm(s,i),a[0],a[1],0,...a.slice(2,6),c.metrics.filtered[i],...Array.from(a.slice(6),x=>x.toFixed(9))].join(','));
   }
  }
  savefile('MZ2603-Waist-Points.csv',rows.join(String.fromCharCode(10)),'text/csv');msg('已导出全部 '+fmt(rows.length-1)+' 个保留点及各点的腰臂解');
 };
 $('read').onclick=()=>$('file').click();
 $('file').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;e.target.value='';
  try{
   const o=JSON.parse(await f.text()),old=o.schema==='mz2603.reset-workspace/1';
   const c=old?{...defaults(),hipRange:false,follow:false,...o.settings}:o.settings;
   if((!old&&o.schema!=='mz2603.reset-workspace/2')||o.fingerprints?.mesh!==meta.meshHash||!matches(c))throw Error('版本或范围不匹配');
   const p=old?[o.left,o.right].map((a,s)=>({d:a.preview.position_m.map((x,j)=>Math.round((x-A.base[s][j])*1000)),r:[0,0,0]})):o.query.pins;
   if(p.length!==2||!p.every(v=>v.d.length===3&&v.r.length===3&&v.d.every(x=>Number.isFinite(x)&&Math.abs(x)<=1200)&&v.r.every(x=>Number.isFinite(x)&&Math.abs(x)<=360)))throw Error('选点无效');
   cfg=c;pins=p;preferred=!old&&o.selected&&[0,1].includes(o.selected.s)&&o.selected.d?.length===3&&o.selected.d.every(Number.isFinite)?o.selected:null;
   ui.gain=false;ui.side=o.active===1?1:0;ui.level=preferred?.d[2]||0;schedule(0);msg('已载入 '+f.name)
  }catch(e){msg('载入失败，请使用本查看器导出的方案')}
 };
 schedule(0);
}
boot().catch(e=>{console.error(e);$('loading').textContent='请用支持 WebGL 2 的新版浏览器打开。 '+e.message});
