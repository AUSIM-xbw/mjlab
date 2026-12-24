import * as T from 'three';
import {decode} from './atlas.js';
import {articulated} from './geometry.js';
import {toCreasedNormals} from 'three/addons/utils/BufferGeometryUtils.js';
const v=(...a)=>new T.Vector3(...a),vec=a=>v(...a),mat=()=>new T.Matrix4(),clamp=T.MathUtils.clamp;
const axes=[[1,0,0],[0,1,0],[0,0,1]];
function line(parent,p,color,opacity=1,dash=false){
 const m=dash?new T.LineDashedMaterial({dashSize:.012,gapSize:.01}):new T.LineBasicMaterial();
 m.color.set(color);m.transparent=true;m.opacity=opacity;m.depthWrite=false;
 const l=new T.LineSegments(new T.BufferGeometry().setFromPoints(p.map(vec)),m);
 if(dash)l.computeLineDistances();parent.add(l);return l;
}
function dispose(g){
 g.traverse(o=>{o.geometry?.dispose();o.material?.dispose()});g.clear()
}
function shell(a,s,region,type){
 // Surface nets on the sampled centres. Only catalogue centres are selectable.
 const [i,j,k]=region.lo.map(x=>x-1),[u,w,h]=region.hi.map(x=>x+1);
 const nx=u-i+1,ny=w-j+1,nz=h-k+1;
 const stride=[1,nx,nx*ny],n=nx*ny*nz;
 const filled=new Uint8Array(n),idx=new Int32Array(n).fill(-1);
 const q=(x,y,z)=>x-i+nx*(y-j+ny*(z-k));
 for(let z=k+1;z<h;z++)for(let y=j+1;y<w;y++)for(let x=i+1;x<u;x++){
  const c=region.state[a.id(x,y,z)];filled[q(x,y,z)]=+(type===c);
 }
 const vertices=[],faces=[],edges=[];
 for(let t=0;t<8;t++)for(let d=0;d<3;d++)if(!(t&(1<<d)))edges.push([t,(t&1)+((t>>1)&1)*nx+(t>>2)*nx*ny,d]);
 for(let z=k;z<h;z++)for(let y=j;y<w;y++)for(let x=i;x<u;x++){
  const m=q(x,y,z),b=filled[m],o=m+nx*ny;
  if(b===filled[m+1]&&b===filled[m+nx]&&b===filled[m+nx+1]&&b===filled[o]&&b===filled[o+1]&&b===filled[o+nx]&&b===filled[o+nx+1])continue;
  let sx=0,sy=0,sz=0,count=0;
  for(const [t,l,d] of edges)if(filled[m+l]!==filled[m+l+stride[d]]){
   sx+=(t&1)+(d===0?.5:0);sy+=((t>>1)&1)+(d===1?.5:0);sz+=(t>>2)+(d===2?.5:0);count++;
  }
  idx[m]=vertices.length/3;
  // Trim the half-voxel rim at the requested envelope, including asymmetric ellipsoids.
  const c=a.base[s],lim=region.lim;
  const dx=(x+sx/count)*a.h,dy=(y+sy/count)*a.h,dz=(z+sz/count)*a.h;
  const f=region.ell?Math.max(1,Math.hypot(dx/lim[dx>0?1:0],dy/lim[dy>0?3:2],dz/lim[dz>0?5:4])):1;
  vertices.push(c[0]+clamp(dx/f,-lim[0],lim[1])*.001,c[1]+clamp(dy/f,-lim[2],lim[3])*(s?-.001:.001),c[2]+clamp(dz/f,-lim[4],lim[5])*.001);
  for(let d=0;d<3;d++)if(filled[m+stride[d]]!==b){
   const p=stride[(d+1)%3],r=stride[(d+2)%3];
   const A=idx[m],B=idx[m-p],C=idx[m-p-r],D=idx[m-r];
   if((b===1)!==!!s)faces.push(A,B,C,A,C,D);else faces.push(A,D,C,A,C,B);
  }
 }
 if(!vertices.length)return null;
 const g=new T.BufferGeometry();
 g.setAttribute('position',new T.Float32BufferAttribute(vertices,3));g.setIndex(faces);g.computeVertexNormals();return g;
}
function water(color,bad){
 const mat0=new T.ShaderMaterial({
  uniforms:{tint:{value:new T.Color(color)},reject:{value:+bad}},side:T.DoubleSide,transparent:true,depthWrite:false,
  vertexShader:'varying vec3 vn; varying vec3 xyz; void main(){vn=normalMatrix*normal;xyz=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:`varying vec3 vn; varying vec3 xyz; uniform vec3 tint; uniform float reject;
  void main(){
    vec3 normal=normalize(vn);
    float rim=pow(1.-abs(normal.z),2.);
    float d=xyz.z*14.;
    if(reject>.5)d=(xyz.z+xyz.x)*47.;
    float ring=1.-smoothstep(.006,.012+max(.003,fwidth(d)),abs(fract(d+.5)-.5));
    float lit=.82+.23*dot(normal,normalize(vec3(.2,.65,.8)));
    float alpha=.096+.36*rim+(.24-.11*reject)*ring+.050*reject;
    if(!gl_FrontFacing)alpha*=.65;
    gl_FragColor=vec4(tint*lit,alpha);
    #include <colorspace_fragment>
  }`
 });return mat0;
}
function boundary(c,extent,sign,shape,group,color,active){
 const lo=[0,2,4].map(d=>-extent[d]/1000),hi=[1,3,5].map(d=>extent[d]/1000);
 const at=a=>a.map((x,d)=>c[d]+x*(d===1?sign:1));
 const pts=[];
 if(shape==='box'){
  const corners=Array.from({length:8},(_,i)=>at(lo.map((x,d)=>i&(1<<d)?hi[d]:x)));
  for(let n=0;n<8;n++)for(let d=0;d<3;d++)if(!(n&(1<<d)))pts.push(corners[n],corners[n+(1<<d)]);
 }else for(let d=0;d<3;d++)for(let t=0;t<96;t++)for(let j=0;j<2;j++){
  const f=2*Math.PI*(t+j)/96;
  pts.push(at([0,1,2].map(k=>{let x=k===d?0:k===(d+1)%3?Math.sin(f):Math.cos(f);return Math.abs(x)*(x>0?hi[k]:lo[k])})));
 }
 line(group,pts,color,active?.80:.46,true);
 if(active){
  let a=[];for(let d=0;d<3;d++)a.push(at(axes[d].map(k=>k*lo[d])),at(axes[d].map(k=>k*hi[d])));
  line(group,a,color,.33,true);
 }
}
function pointMark(group,p,col,r){
 const b=new T.Mesh(new T.SphereGeometry(r,24,16),new T.MeshStandardMaterial({color:col,roughness:.4}));b.position.copy(vec(p));group.add(b);
 const ring=new T.Mesh(new T.RingGeometry(r*1.35,r*1.6,44),new T.MeshBasicMaterial({color:col,transparent:true,side:T.DoubleSide,depthTest:false,depthWrite:false}));ring.position.copy(b.position);ring.renderOrder=20;group.add(ring);return ring;
}

const $=id=>document.getElementById(id);
async function start(){
 const M=JSON.parse($('data').textContent);
 const [binary,states]=await Promise.all(['mesh','status'].map(id=>decode($(id).textContent)));
 const host=$('world'),scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,20);
 const colors=['#00aa92','#5678e7'];const color=k=>k==='grid'?'#94acbb':k;
 const renderer=new T.WebGLRenderer({alpha:true,antialias:true});
 renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));host.appendChild(renderer.domElement);
 const dirLight=(x,y,z,i,c)=>{const l=new T.DirectionalLight(c,i);l.position.set(x,y,z);scene.add(l)};
 scene.add(new T.HemisphereLight(0xfaffff,0x8ca1b8,1.92));
 dirLight(1,-2,3,1.75,0xfff7eb);dirLight(.1,1,1,.94,0xe4f6ff);dirLight(-2,.4,.55,.69,0xecf4ff);
 const grid=new T.GridHelper(4,40,color('grid'),color('grid'));
 grid.rotation.x=Math.PI/2;grid.position.set(.1,0,0);grid.material.transparent=true;grid.material.depthWrite=false;grid.material.opacity=.16;scene.add(grid);
 const axpts=[[0,-.76,0],[0,.76,0],[-.42,0,0],[1.02,0,0]];
 line(scene,axpts,color('grid'),.50);
 const shade=document.createElement('canvas');shade.width=shade.height=256;
 const ctx=shade.getContext('2d'),radial=ctx.createRadialGradient(128,128,0,128,128,128);
 radial.addColorStop(0,'rgba(30,65,87,.27)');radial.addColorStop(.36,'rgba(30,65,87,.10)');radial.addColorStop(1,'rgba(30,65,87,0)');ctx.fillStyle=radial;ctx.fillRect(0,0,256,256);
 const shadow=new T.Mesh(new T.PlaneGeometry(.76,.68),new T.MeshBasicMaterial({map:new T.CanvasTexture(shade),transparent:true,depthWrite:false}));shadow.position.set(0,0,.001);scene.add(shadow);
 const robot=new T.Group();scene.add(robot);
 const parts=[];
 for(const entry of M.meshes){
  const {v:[off,cnt],f:[fi,len]}=entry;
  const pos=new Float32Array(binary.buffer,off,cnt);
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));
  g.setIndex(new T.BufferAttribute(new Uint16Array(binary.buffer,fi,len),1));
  const geom=toCreasedNormals(g,.57);
  let albedo=new T.Color().setRGB(...entry.color,T.SRGBColorSpace);
  if(entry.name==='base_link')albedo.setHex(0x62788b);
  if(entry.name.includes('arm08'))albedo.setHex(0x424d5d);
  if(entry.name.includes('head02'))albedo.setHex(0x6d7c8a);
  const m=new T.Mesh(geom,new T.MeshStandardMaterial({color:albedo,roughness:.64,metalness:.16,side:T.DoubleSide}));
  const edge=new T.LineSegments(new T.EdgesGeometry(g,50),new T.LineBasicMaterial({color:0x263848,transparent:true,opacity:.20}));
  m.add(edge);g.dispose();m.matrixAutoUpdate=false;
  parts.push([entry,m]);robot.add(m);
 }
 const C=M.stats,lim=M.limits;
 const low=[0,2,4].map(k=>-Math.floor(lim[k]/20)),high=[1,3,5].map(k=>Math.floor(lim[k]/20)),ns=high.map((n,k)=>n-low[k]+1);
 const n=ns[0]*ns[1]*ns[2];
 const A={base:M.tcp.map(t=>t.slice(0,3).map(row=>row[3])),h:20,
  id(x,y,z){return x-low[0]+ns[0]*(y-low[1]+ns[1]*(z-low[2]))},
  pos(s,i){return [i%ns[0],Math.floor(i/ns[0])%ns[1],Math.floor(i/ns[0]/ns[1])].map((u,k)=>this.base[s][k]+.02*(u+low[k])*(s&&k===1?-1:1))}
 };
 const volume=[new T.Group(),new T.Group()];scene.add(...volume);
 if(n*2!==states.length)throw Error('数据长度不符');
 for(let s=0;s<2;s++){
  const group=volume[s],c=colors[s],state=states.subarray(s*n,(s+1)*n),region={lo:low,hi:high,lim,ell:true,state};
  boundary(A.base[s],lim,s?-1:1,'ellipsoid',group,s?'#355dce':'#00796c',false);
  for(const k of [1,2,3]){
   const g=shell(A,s,region,k);if(!g)continue;
   const col=k===1?c:k===2?'#ef5447':'#e69924';
   const obj=new T.Mesh(g,water(col,k!==1));obj.renderOrder=k===1?3:5;group.add(obj);
   const p=[];
   for(let i=0;i<n;i++)if(state[i]===k)p.push(...A.pos(s,i));
   const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(p,3));
   const pts=new T.Points(geo,new T.PointsMaterial({color:col,size:k===1?1.05:1.95,opacity:k===1?.24:.59,sizeAttenuation:false,transparent:true,depthWrite:false}));
   pts.renderOrder=k===1?4:6;group.add(pts)
  }
 }
 const reference={hip:[0,0],arms:[M.q.slice(3,10),M.q.slice(10)]};
 let mode=2,view='iso',pose,rings=[],markers=new T.Group();scene.add(markers);
 const captions=['左手运动，右手固定','右手运动，左手固定','双手复位'];
 const cams={iso:[1.8,-1.12,1.55],front:[1,0,0],side:[0,-1,0],top:[0,0,1]};
 function draw(){
  const width=host.clientWidth,height=host.clientHeight;
  if(!width||!height)return;
  const look=v(view==='side'?.44:.42,0,view==='top'?.23:.275);
  const h=Math.max(view==='front'?1.37:view==='side'?1.38:view==='top'?1.78:1.73, (view==='side'?1.61:2.42)*height/width);
  camera.up.set(...(view==='top'?[1,0,0]:[0,0,1]));
  camera.position.copy(vec(cams[view]).normalize().multiplyScalar(4).add(look));camera.lookAt(look);
  camera.left=-h*width/height/2;camera.right=-camera.left;camera.top=h/2;camera.bottom=-h/2;
  camera.updateProjectionMatrix();camera.updateMatrixWorld();
  renderer.setSize(width,height,false);
  for(const ring of rings)ring.quaternion.copy(camera.quaternion);
  for(const s of [0,1]){
   const p=vec(pose.hands[s].at).project(camera),el=$('hand'+s);
   el.textContent=(s?'右手':'左手')+(mode===2?'':s===mode?' · 运动':' · 固定');
   el.style.left=clamp((p.x+1)*width/2+(view==='top'?-1:1)*(s?-1:1)*(mode===2?34:52),42,width-42)+'px';
   el.style.top=clamp((1-p.y)*height/2+(view==='side'&&s===1?22:-20),18,height-18)+'px';
  }
  const c=$('xyz');c.width=190;c.height=190;
  const ctx=c.getContext('2d');ctx.translate(95,95);ctx.lineWidth=4;ctx.font='600 28px system-ui';ctx.textBaseline='middle';ctx.textAlign='center';
  axes.forEach((axis,k)=>{const u=vec(axis).applyQuaternion(camera.quaternion.clone().invert());
   ctx.strokeStyle=ctx.fillStyle=['#bd5140','#007d69','#3860bb'][k];ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(u.x*59,-u.y*59);ctx.stroke();ctx.fillText('XYZ'[k],u.x*79,-u.y*79)
  });
  renderer.render(scene,camera);
 }
 function select(){
  const plan=mode===2?reference:M.examples[mode];pose=articulated(M,plan.hip,plan.arms);
  for(const [part,mesh] of parts){
   const x=part.side<0?pose.parts[part.name]:pose.arms[part.side][part.joint];
   if(x)mesh.matrix.copy(x);else mesh.matrix.identity();mesh.matrixWorldNeedsUpdate=true
  }
  dispose(markers);rings=[];
  for(let s=0;s<2;s++){
   volume[s].visible=mode===2||mode===s;
   rings.push(pointMark(markers,pose.hands[s].at,colors[s],.014));
   if(s===mode){
    rings.push(pointMark(markers,A.base[s],'#52667a',.009));
    line(markers,[pose.hands[s].at,A.base[s]],'#374d5f',.7,true)
   }
  }
  $('caseTitle').textContent=captions[mode];
  $('casePose').textContent=mode===2?'两种单臂工况叠加显示，各自固定另一只手。':'示例姿态　Pitch 0.5 rad　Yaw '+(mode===0?'−':'+')+'0.5 rad　·　净距 '+plan.gap.toFixed(1)+' mm';
  $('caseDetail').textContent=mode===2?'蓝色和绿色区域分别表示各可行腰角下可达点的并集。':'彩色范围仍为全部可行腰角的并集，虚线连接复位点和示例点。';
  for(const e of document.querySelectorAll('[data-side]'))e.setAttribute('aria-pressed',+e.dataset.side===mode);
  draw()
 }
 for(const e of document.querySelectorAll('[data-cam]'))e.onclick=()=>{view=e.dataset.cam;for(const a of document.querySelectorAll('[data-cam]'))a.setAttribute('aria-pressed',e===a);draw()};
 for(const e of document.querySelectorAll('[data-side]'))e.onclick=()=>{mode=+e.dataset.side;select()};
 select();new ResizeObserver(draw).observe(host);$('loading').hidden=true;document.body.dataset.ready='1';
}
start().catch(e=>{$('loading').textContent='请在支持 WebGL 2 的浏览器中打开。 '+e.message;console.error(e)});
