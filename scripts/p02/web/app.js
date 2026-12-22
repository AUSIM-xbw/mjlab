"use strict";
const $=id=>document.getElementById(id);
const fmt=(n,d=2)=>n==null||!Number.isFinite(+n)?"—":Number(n).toLocaleString("zh-CN",{maximumFractionDigits:d});
const percent=n=>n==null?"—":fmt(100*n,1)+"%";
const titleOf={hold:"静止",linear:"直线",stop:"启停",turn:"换向",curve:"曲线",sine:"正弦",rotate:"转腕",pose:"位姿联合",random:"多关节",sparse:"局部联动",waypoints:"构型过渡",coordinated:"腰臂协同",reach:"空间伸展",orient:"姿态受限",conflict:"双手冲突",compressed:"动态受限",offset:"有偏回归",local:"单臂局部",multi:"单臂多轴",waist:"腰部",coupled:"腰臂联合",bimanual:"双臂",small:"小",medium:"中",large:"大",none:"未辨出",stable:"稳定",unrecovered:"未恢复",escaped:"再脱离",early:"提前终止",short:"窗口不足",plus:"正扰动",minus:"负扰动",zero:"零扰动",timed:"有时间见证",pending:"待确认",boundary:"困难区",ordinary:"普通",median:"中位",worst:"最差",event:"事件",negative:"负 pitch",low:"低 pitch",limit:"越界",failure:"终止",slow:"低速",zero_label:"无标签",rejected:"拒收",no_excitation:"无可辨激励",held_hand:"保持手受扰",swallowed:"被保护吸收"};
const label=k=>titleOf[k]||k;
const range=n=>Array.from({length:n},(_,i)=>String(i));
const suites=["D2","D3","D4"],groups=["G1","G2","G3"],parts=["local","multi","waist","coupled","bimanual"],kinds=Object.keys(titleOf).slice(0,17);
const columns={suite:["来源",suites],group:["组织",groups],kind:["动作",kinds],difficulty:["难度",["timed","pending","boundary"]],pair:["配对",["C1","C2","C3","C4","C5","C6"]],part:["部位",parts],grade:["档位",["small","medium","large","none"]],status:["结局",["stable","unrecovered","escaped","none","early","short"]],sign:["方向",["plus","minus"]],axis:["工具轴格",range(48)],twist:["绕轴角格",range(12)],arm:["臂型格",range(13)],yaw:["腰 Yaw 格",["-3","-2","-1","0","1","2"]],pitch:["腰 Pitch",["0","1","2"],["负值","0 至 0.025","≥ 0.025"]],linear:["线速 mm/s",range(8),["静止","< 5","5–20","20–100","100–300","300–800","800–1500","≥ 1500"]],spin:["角速 °/s",range(7),["静止","< 5","5–15","15–30","30–90","90–180","≥ 180"]]};
let info,tab="coverage",batch,grid,screen=[],filterBatch="",offset=0,sort="",asc=false;
let clip=null,cursor=0,mesh=null,playing=false,mark=0,nextFrame=0,loading=0;
let TARGETS=[];
const colors=["#31536f","#e17222","#078a82"];
const cloudScene=new Scene($("space"),drawCloud),stage=new Scene($("scene"),drawSpace);
function notice(t=""){$("notice").textContent=t;$("notice").hidden=!t}
async function api(name,q={}){
 const url="/api/"+name+"?"+new URLSearchParams(q);
 const r=await fetch(url);if(!r.ok)throw Error("未找到此记录或分片暂不可用");
 return r.json();
}
function controls(container,keys){
 $(container).replaceChildren();
 for(const k of keys){
  const [name,opts,names]=columns[k],el=document.createElement("label"),s=document.createElement("select");s.dataset.filter=k;
  s.add(new Option((container==="filters"?"全部":"全部"+name),""));
  opts.forEach((x,i)=>s.add(new Option(names?.[i]||label(x),x)));
  if(container==="filters")el.textContent=name;
  el.append(s);$(container).append(el);
 }
}
function query(container){
 return Object.fromEntries([...$(container).querySelectorAll("select")].filter(s=>s.value).map(s=>[s.dataset.filter,s.value]));
}
function metrics(id,items){$(id).innerHTML=items.map(([t,v])=>"<div>"+t+"<b>"+v+"</b></div>").join("")}
function table(head,rs,attrs=false){
 const cell=(t,k)=>"<th"+(attrs?' data-sort="'+k+'"':"")+">"+t+"</th>";
 return "<thead><tr>"+head.map(cell).join("")+"</tr></thead><tbody>"+rs.map(r=>"<tr>"+r.map(t=>"<td>"+(t??"—")+"</td>").join("")+"</tr>").join("")+"</tbody>";
}
function buttons(container,keys,current,title,cb){
 $(container).replaceChildren();
 keys.forEach(k=>{let b=document.createElement("button");b.textContent=title(k);b.className=k===current?"chosen":"";b.onclick=()=>cb(k);$(container).append(b)});
}
async function refresh(){
 const token=++loading,layer=$("layer").value;
 buttons("hours",info.batches,batch,k=>k==="DEV"?"小样":40*(+k.slice(1))+" h",k=>{batch=k;refresh()});
 const f=query("filters"),h=$("hand").value,mm=parseInt($("resolution").value);
 const fs=layer==="bank"?Object.fromEntries(Object.entries(f).filter(([k])=>["pitch","axis","twist"].includes(k))):f;
 notice("正在统计全量网格…");
 const data=await api("cloud",{batch,layer,h,mm,...fs});
 if(token!==loading)return;
 grid=data;
 const r=grid.rows;
 metrics("gridKpi",[["命中网格",fmt(data.total)],["相对上批新增",layer==="bank"?"—":fmt(data.new)],[layer==="bank"?"格内最多构型":"格内最多母族",fmt(data.max_count)],["画面点数",fmt(r.length)]]);
 const rows=info.growth.filter(x=>x.grid==="h"+h+"_"+mm&&x.layer==="target");
 $("growth").innerHTML="<table>"+table(["全量 · "+mm+" mm","目标格","本批新增","构型库交集","库外命中","无监督格","空洞拍数"],rows.map(x=>[x.batch,fmt(x.cumulative),fmt(x.new),fmt(x.bank_intersection)+" / "+fmt(x.bank_cells),fmt(x.outside_bank),fmt(x.no_supervision),fmt(x.hole_ticks)]))+"</table>";
 $("hint").textContent=layer==="bank"?"构型库只按手别、方向、绕轴角和 pitch 筛选":"拖动旋转，滚轮缩放，悬停读数。最多绘制 50,000 格，统计使用全部记录。";
 notice();fitCloud();
}
function fitCloud(){
 cloudScene.reset();
 if(grid?.rows.length)cloudScene.fit(grid.rows.map(t=>t.slice(0,3).map(x=>x/1000)));
 drawCloud();
}
function drawCloud(){
 if(!grid||tab!=="coverage")return;
 const cam=cloudScene.prepare(),g=cam.g;
 screen=[];
 const layer=$("layer").value;
 for(let i=0;i<grid.rows.length;i++){
  const r=grid.rows[i],p=cam.project(r.slice(0,3).map(x=>x/1000));
  const c=layer==="error"?Math.min(1,r[10]/65):Math.min(1,Math.log2(1+r[3])/5);
  const color=layer==="holes"?"#ca6444":layer==="error"?"hsl("+(163-155*c)+" 66% 42%)":"hsl("+(211-52*c)+" 72% "+(54-21*c)+"%)";
  g.globalAlpha=.63;g.fillStyle=color;g.beginPath();g.arc(p[0],p[1],(grid.rows.length>10000?1.5:3)+2.3*c,0,2*Math.PI);g.fill();
  screen.push([p[0],p[1],i]);
 }
 g.globalAlpha=1;
 g.font="12px sans-serif";g.fillStyle="#536c77";g.fillText(layer==="error"?"蓝绿 → 红  ·  M2, 0–65+ mm":layer==="holes"?"橙色  ·  无有效监督":"蓝 → 绿  ·  格内独立来源增加",16,22);
 if(!grid.rows.length)g.fillText("未命中所选组合",cam.w/2-60,cam.h/2);
}
$("space").addEventListener("pointermove",e=>{
 if(e.buttons)return;
 let best=144,i=-1;
 for(const [x,y,j] of screen){let d=(e.offsetX-x)**2+(e.offsetY-y)**2;if(d<best){i=j;best=d}}
 if(i<0)return;
 const x=grid.rows[i];
 $("hint").textContent=x.slice(0,3).join(", ")+" mm　·　母族 / 构型 "+fmt(x[3])+" / "+fmt(x[4])+"　·　"+fmt(x[5]/200)+" s　·　运动 "+fmt(x[6]/200)+" s　·　有效 "+fmt(x[7])+" 拍　·　事件 "+fmt(x[8])+"　·　M2 "+fmt(x[10])+" mm　 M3 "+fmt(x[11])+"°";
});
async function view(name){
 pause();tab=name;
 for(const b of document.querySelectorAll("nav button"))b.classList.toggle("active",b.dataset.ref===name);
 $("coverage").hidden=name!=="coverage";$("player").hidden=name!=="player";$("reports").hidden=!["native","forks"].includes(name);
 if(name==="coverage"){if(grid)drawCloud();else await refresh();return}
 if(name==="player"){if(!clip)await openClip($("picks").options[1].value);else drawSpace();return}
 const f=name==="forks";
 offset=0;sort="";asc=false;filterBatch="";$("query").value="";
 $("title").textContent=f?"受控纠偏":"A2 原生闭环";
 $("subtitle").textContent=f?"03　/　RECOVERY":"02　/　TEACHER";
 $("tableTitle").textContent=f?"恢复分支":"基础轨迹";
 controls("searchFields",f?["part","grade","status","sign"]:["suite","group","kind","pair","difficulty"]);
 await report();
}
function report(){
 const f=tab==="forks";
 buttons("reportTop",["",...info.batches],filterBatch,x=>x||"全部",v=>{filterBatch=v;offset=0;report()});
 const records=info.stats.filter(x=>!filterBatch||x.batch===filterBatch);
 const sum=fn=>records.reduce((n,x)=>n+fn(x),0);
 const key=filterBatch||info.batches.at(-1)+"+",agg=info[tab].filter(x=>x.batch===key);
 const main=agg.find(x=>x.group_by==="all");
 metrics("cards",f?[["恢复分支",fmt(main.n)],["净偏离峰值 · mm",fmt(main.peak_mm)],["1 s 内未恢复",percent(main.unrecovered)],["有效纠偏拍占比",percent(main.correction)],["有效监督",fmt(sum(x=>x.forks.valid))]]:[["基础轨迹",fmt(main.n)],["锁时延 M2 · mm",fmt(main.M2)],["锁时延 M3 · °",fmt(main.M3)],["命令越界 · 拍",fmt(sum(x=>x.health.command_limit))],["反馈越界 · 拍",fmt(sum(x=>x.health.state_limit))],["有效监督",fmt(sum(x=>x.native.valid))]]);
 const items=agg.filter(x=>x.group_by!=="all");
 $("stats").innerHTML="<table>"+(f?table(["部位 / 档位","条数","峰值 mm","峰值 °","稳定 ms","未恢复","有效纠偏拍"],items.map(x=>[label(x.level),fmt(x.n),fmt(x.peak_mm),fmt(x.peak_deg),fmt(x.stable_ms),percent(x.unrecovered),percent(x.correction)])):table(["动作","条数","M2 mm","M3 °","位置时延 ms","角度时延 ms","有效监督"],items.map(x=>[label(x.level),fmt(x.n),fmt(x.M2),fmt(x.M3),fmt(x.p_ms),fmt(x.r_ms),percent(x.available)])))+"</table>";
 return listing();
}
async function listing(){
 const pool=tab,f=pool==="forks";
 const data=await api("list",{pool,query:$("query").value,offset,batch:filterBatch,sort,asc:+asc,...query("searchFields")});
 const head=f?["ID","扰动","部位","偏离","位移 mm","角差 °","稳定 ms","结局","纠偏拍","有效拍"]:["ID","来源","动作","配对","M2 mm","M3 °","时延 ms","拒收","修正","越界","有效拍"];
 const seq=f?["","","","","peak_mm","peak_deg","stable_ms","","deviated_valid","valid"]:["","","","","M2","M3","p_ms","not_received","corrected","command_limit","valid"];
 const rows=data.rows.map(r=>{
  const link='<button class="rowLink" data-uid="'+r.id+'">'+r.id+'</button>';
  return f?[link,label(r.sign),label(r.part),label(r.grade),fmt(r.peak_mm),fmt(r.peak_deg),fmt(r.stable_ms),label(r.status),fmt(r.deviated_valid),fmt(r.valid)]:[link,r.suite+" · "+r.group,label(r.kind),r.pair||"—",fmt(r.M2),fmt(r.M3),fmt(r.p_ms),r.not_received,r.corrected,r.command_limit,fmt(r.valid)];
 });
 $("records").innerHTML=table(head,rows,true);
 for(const el of $("records").querySelectorAll("th")){const field=seq[el.dataset.sort];if(field)el.onclick=()=>{asc=field===sort?!asc:false;sort=field;offset=0;listing()}}
 for(const b of document.querySelectorAll(".rowLink"))b.onclick=()=>openClip(b.dataset.uid);
 $("prevPage").disabled=!offset;$("nextPage").disabled=offset+40>=data.n;
 $("page").textContent="共 "+fmt(data.n)+" 条　·　"+(data.n?offset+1:0)+"–"+Math.min(offset+40,data.n)+"　·　点击 ID 回放或点击数值表头排序";
 $("records").parentElement.scrollTop=0;
}

let meshPromise;
function loadRig(){
 if(!meshPromise)meshPromise=new Promise((resolve,reject)=>{
   const el=document.createElement("script");el.src="/robot.js";el.onload=()=>{mesh=new MeshView();resolve(true)};el.onerror=reject;document.head.append(el);
 });
 return meshPromise;
}
const unpack=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
function pose(z,t,h){return z.feedback.subarray(t*59+38+h*7,t*59+45+h*7)}
function targetAt(z,t,h){return z.poses.subarray(14*t+7*h,14*t+7*h+7)}
function joints(z,t){return z.feedback.subarray(t*59,t*59+19)}
function command(z,t,i){return t>=z.ticks?null:z.commands[t*83+i]}
function focus(){
 if(!clip)return;
 stage.reset();stage.yaw=1.12;stage.pitch=.21;
 let points=[];
 for(const z of clip.layers)for(let i=0;i<=6;i++)points.push(...boundsOf(forwardLinks(joints(z,Math.floor(i*(z.n-1)/6)))));
 stage.fit(points);stage.zoom=1.12;
 drawSpace();
}
async function openClip(uid,t){
 pause();const id=uid.trim();if(!id)return;
 const token=++loading;notice("正在读取 "+id+" 的反馈与目标…");
 const [raw]=await Promise.all([api("replay",{id}),loadRig()]);
 if(token!==loading)return;
 clip=raw;
 for(const [j,z] of clip.layers.entries()){
   z.feedback=unpack(z.feedback);z.commands=unpack(z.commands);z.poses=unpack(z.poses);z.color=colors[j];z.show=true;
   z.errors=Array.from({length:z.n},(_,i)=>{
     const zero=clip.layers[0];
     return [0,1].map(h=>Spatial.error(Array.from(pose(z,i,h)),Array.from(clip.pulse&&i<zero.n?pose(zero,i,h):targetAt(z,i,h))));
   });
 }
 const first=clip.layers[0];
 TARGETS=Array.from({length:clip.n},(_,i)=>[0,1].map(h=>Array.from(targetAt(first,i,h))));
 cursor=Math.min(clip.n-1,t??(clip.pulse?clip.pulse+12:clip.source.includes("C6")?535:clip.source.includes("D4")?1500:400));
 $("jumpId").value=id;
 const picks=$("picks");
 if(picks.value!==id){
   const match=Array.from(picks.options).find(x=>x.value===id);
   picks.value=match?match.value:"";
 }
 $("clipTitle").textContent=id+"　"+label(clip.caption);
 $("timeline").max=clip.n-1;
 $("family").replaceChildren();
 if(clip.members.length>1)buttons("family",clip.members.map(x=>x.id),id,k=>k.slice(-1)+" · "+label(clip.members.find(x=>x.id===k).kind),k=>openClip(k,cursor));
 if(clip.parent)buttons("family",[clip.parent],"",x=>"母轨迹　"+x,x=>openClip(x,clip.start+cursor));
 $("layers").innerHTML=clip.layers.map((z,i)=>'<label style="color:'+z.color+'"><input type="checkbox" checked data-index="'+i+'">'+label(z.key)+'</label>').join("");
 for(const e of $("layers").querySelectorAll("input"))e.onchange=()=>{clip.layers[+e.dataset.index].show=e.checked;drawSpace()};
 let choice=0,maximum=-1;
 for(let j=0;j<16;j++){
   const z=clip.layers[1]||clip.layers[0];
   let v=0;for(let i=0;i<z.ticks;i++)v=Math.max(v,Math.abs(command(z,i,j)-(clip.pulse?command(z,i,16+j):0)));
   if(v>maximum){choice=j;maximum=v}
 }
 $("joint").value=choice;
 $("criterion").textContent=clip.pulse?"金色区间为注入段。峰后双手位置和角度均进入各自峰值的 10% 与零支噪声容差中的较大值，并保持 100 ms 后确认稳定。":"A2 原生执行。实线为实际采用量，虚线为原始驱动请求。分叉按源时间对齐。";
 notice();await view("player");focus();
}
function graph(id,lines){
 const g0=surface($(id)),{g,w,h}=g0;
 const values=lines.flatMap(l=>l.values.filter(x=>x!=null&&Number.isFinite(x)));
 const top=Math.max(.0001,...values),bottom=Math.min(0,...values),min=31,dx=(w-min-6)/Math.max(1,clip.n-1);
 const y=v=>8+(top-v)*(h-21)/(top-bottom);
 g.clearRect(0,0,w,h);
 if(clip.pulse){g.fillStyle="#ffefd1";g.fillRect(min,0,clip.pulse*dx,h)}
 g.strokeStyle="#d4e0e3";g.lineWidth=1;g.font="10px sans-serif";g.fillStyle="#5b7380";
 for(const v of [top,0,bottom]){g.fillText(fmt(v,1),0,y(v)+3);g.beginPath();g.moveTo(min,y(v));g.lineTo(w-5,y(v));g.stroke()}
 for(const {values,color,dash} of lines){
  g.beginPath();g.setLineDash(dash?[4,3]:[]);g.strokeStyle=color;g.lineWidth=dash?1:1.6;
  for(let i=0;i<values.length;i++)if(values[i]!=null)g.lineTo(min+i*dx,y(values[i]));
  g.stroke();
 }
 g.setLineDash([]);g.strokeStyle="#8d3ec8";g.lineWidth=1.5;g.beginPath();g.moveTo(min+cursor*dx,0);g.lineTo(min+cursor*dx,h);g.stroke();
 $(id).dataset.tick=cursor;
 $(id).onclick=e=>seek(Math.round((e.offsetX-min)/dx));
}
function drawSpace(){
 if(tab!=="player"||!clip||!mesh)return;
 const camera=stage.prepare(),robots=[],fk=[],values=[],lines=[],req=[],app=[],j=+$("joint").value;
 for(const z of clip.layers){
  if(!z.show)continue;
  const color=z.color;
  lines.push({color,values:z.errors.map(pair=>Math.max(pair[0][0],pair[1][0]))});
  const series=a=>Array.from({length:z.ticks},(_,i)=>command(z,i,a+j));
  req.push({color,values:series(0)});app.push({color,values:series(16),dash:true},{color,values:series(32)});
  if(cursor>=z.n)continue;
  robots.push({links:forwardLinks(joints(z,cursor)),color});
  const row='<b style="color:'+color+'">'+label(z.key)+'</b>';
  const mask=Array.from({length:16},(_,i)=>command(z,cursor,48+i)).join("");
  for(let h=0;h<2;h++){
   const p=pose(z,cursor,h),delta=Spatial.error(Array.from(p),Array.from(targetAt(z,cursor,h)));
   const pos=camera.project(p);
   if($("trail").checked)for(let l=Math.max(1,cursor-60);l<=cursor;l++)camera.line(camera.project(pose(z,l-1,h)),camera.project(pose(z,l,h)),color+"99",1.7);
   const {g}=camera;g.fillStyle=color;g.beginPath();g.arc(pos[0],pos[1],4,0,2*Math.PI);g.fill();
   fk.push([row,h?"右":"左",...Array.from(p.slice(0,3),x=>fmt(1000*x,1)),fmt(delta[0]),fmt(delta[1]),fmt(z.errors[cursor][h][0]),fmt(z.errors[cursor][h][1]),"<code>"+(mask||"末端反馈")+"</code>"]);
  }
  const b=command(z,cursor,j+48);
  values.push([row,...[0,16,32].map(i=>fmt(command(z,cursor,i+j))),b??"—",command(z,cursor,64+j)??"—"]);
 }
 mesh.draw(camera,robots,.86);
 if($("targets").checked)drawTargets(camera,cursor);
 $("scene").dataset.robots=robots.length;$("scene").dataset.tick=cursor;
 $("clock").textContent="k "+(clip.start+cursor)+"　"+fmt((clip.start+cursor)*5)+" ms";
 $("timeline").value=cursor;
 $("values").innerHTML="<table>"+table(["分支","请求","驱动","采用","掩码","修正"],values)+"</table>";
 $("poses").innerHTML="<table>"+table(["分支","手","X mm","Y mm","Z mm","目标 mm","目标 °",clip.pulse?"净偏离 mm":"同步 mm",clip.pulse?"净偏离 °":"同步 °","16 轴监督掩码"],fk)+"</table>";
 const state=["偏离前","偏离中","已稳定","再脱离","不可判定"];
 let phase="";
 if(clip.pulse){
   phase=cursor<clip.pulse?"注入中 · 不监督":cursor===clip.pulse+200?"第 200 拍后反馈 · 不监督":"恢复 "+(cursor-clip.pulse)*5+" ms　"+clip.phase.map((p,i)=>(i?"−":"+")+" "+state[p[cursor-clip.pulse]]).join("　");
 }else if(clip.windows)phase=Object.entries(clip.windows).filter(([,v])=>v[0]<=cursor&&cursor<v[1]).map(([k])=>({enter:"进入",dwell:"受限",back:"返回",recovery:"恢复",moving_return:"跟踪验证",hold:"保持",active:"活动",cruise:"匀速"}[k]||k)).join(" · ");
 if(clip.termination)phase+="　提前终止 · "+clip.termination+"　缺 "+fmt(clip.missing)+" 主拍";
 $("stageText").textContent=clip.source+"　/　"+phase+"　/　"+MZ2603.meshCount+" STL　·　拖动旋转，滚轮缩放";
 graph("tracking",lines);graph("request",req);graph("accel",app);
}
function seek(x){cursor=Math.min(clip.n-1,Math.max(0,x));drawSpace()}
function pause(){playing=false;cancelAnimationFrame(nextFrame);$("play").textContent="播放"}
function animate(now){
 if(!playing)return;
 const t=Math.floor((now-mark)/5*Number($("speed").value));
 if(t!==cursor)seek(t);
 if(cursor>=clip.n-1){pause();return}
 nextFrame=requestAnimationFrame(animate);
}
$("play").onclick=()=>{
 if(playing)return pause();
 if(cursor>=clip.n-1)seek(0);
 mark=performance.now()-cursor*5/Number($("speed").value);playing=true;$("play").textContent="暂停";nextFrame=requestAnimationFrame(animate);
};
$("speed").onchange=()=>{if(playing)mark=performance.now()-cursor*5/Number($("speed").value)};
$("back").onclick=()=>{pause();seek(cursor-1)};
$("next").onclick=()=>{pause();seek(cursor+1)};
$("timeline").oninput=()=>{pause();seek(+$("timeline").value)};
$("fit").onclick=focus;$("joint").onchange=$("trail").onchange=drawSpace;
$("picks").onchange=()=>openClip($("picks").value,+$("picks").selectedOptions[0].dataset.tick);
$("open").onclick=()=>openClip($("jumpId").value);
$("jumpId").onkeydown=e=>{if(e.key==="Enter")$("open").click()};
$("fitCloud").onclick=fitCloud;
$("refresh").onclick=$("hand").onchange=$("resolution").onchange=$("layer").onchange=refresh;
$("resetFilter").onclick=()=>{for(const s of $("filters").querySelectorAll("select"))s.value="";refresh()};
$("search").onclick=()=>{offset=0;listing()};
$("query").onkeydown=e=>{if(e.key==="Enter")$("search").click()};
$("prevPage").onclick=()=>{offset-=40;listing()};$("nextPage").onclick=()=>{offset+=40;listing()};
window.onresize=()=>{drawSpace();drawCloud()};
window.addEventListener("unhandledrejection",e=>notice(e.reason.message));
async function init(){
 info=await api("summary");batch=info.batches.at(-1);
 for(let b of document.querySelectorAll("nav button"))b.onclick=()=>view(b.dataset.ref);
 for(const [key,text] of Object.entries({target:"目标位置",bank:"候选构型",accepted:"入口接收",FK:"实测 FK",supervised:"有效监督",error:"A2 位置误差",holes:"监督空洞"}))$("layer").add(new Option(text,key));
 controls("filters",["suite","group","kind","difficulty","axis","twist","yaw","pitch","arm","linear","spin"]);
 info.axes.forEach((x,i)=>$("joint").add(new Option(x,i)));
 const prompt=new Option("选择代表片段…","");prompt.disabled=true;$("picks").add(prompt);
 for(const row of info.clips.filter(x=>x.id)){
   const el=new Option(label(row.event)+" · "+label(row.selection)+"　"+row.id,row.id);el.dataset.tick=row.tick;$("picks").add(el);
 }
 const uid=new URLSearchParams(location.search).get("id");if(uid)await openClip(uid);else await refresh();
}
init();
