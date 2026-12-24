import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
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
    float d=xyz.z*20.;
    if(reject>.5)d=(xyz.z+xyz.x)*47.;
    float ring=1.-smoothstep(.006,.012+max(.003,fwidth(d)),abs(fract(d+.5)-.5));
    float lit=.82+.23*dot(normal,normalize(vec3(.2,.65,.8)));
    float alpha=.104+.38*rim+(.27-.15*reject)*ring+.034*reject;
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
function capsule(group,a,col,highlight){
 const p=vec(a.slice(0,3)),q=vec(a.slice(3,6)),d=q.clone().sub(p);
 const g=new T.CapsuleGeometry(a[6],d.length(),9,22),b=new T.Mesh(g,new T.MeshPhongMaterial({color:col,depthWrite:false,transparent:true,opacity:highlight?.23:.16,side:T.DoubleSide}));
 b.quaternion.setFromUnitVectors(v(0,1,0),d.clone().normalize());
 b.position.copy(q).add(p).multiplyScalar(.5);group.add(b);
 const lines=[];
 for(let k=0;k<2;k++)for(let n=0;n<36;n++)for(let t of [n,n+1])lines.push([a[6]*Math.cos(t*Math.PI/18),(k-.5)*d.length(),a[6]*Math.sin(t*Math.PI/18)]);
 for(let n=0;n<8;n++)for(let k=0;k<2;k++)lines.push([a[6]*Math.cos(n*Math.PI/4),(k-.5)*d.length(),a[6]*Math.sin(n*Math.PI/4)]);
 const net=line(group,lines,col,.44);net.quaternion.copy(b.quaternion);net.position.copy(b.position);
}
const camvec={iso:[1.85,-.92,1.4],top:[-.0001,0,1],front:[1,0,0],side:[0,-1,0]};
export function makeView(el,A,binary,api){
 const {meta:M}=A;
 const css=getComputedStyle(el),color=k=>css.getPropertyValue('--'+k).trim();
 const colors=[color('left3'),color('right3')],host=el.querySelector('#renderer'),marks=el.querySelector('#marks');
 const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,24);
 camera.up.set(0,0,1);
 const renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:false});
 renderer.setPixelRatio(Math.min(2,devicePixelRatio));renderer.outputColorSpace=T.SRGBColorSpace;
 const canvas=renderer.domElement;host.appendChild(canvas);
 const controls=new OrbitControls(camera,canvas);controls.enableDamping=false;controls.zoomSpeed=.96;
 controls.minZoom=.42;controls.maxZoom=5.5;controls.screenSpacePanning=true;controls.maxPolarAngle=Math.PI*.95;
 controls.addEventListener('change',draw);
 let change=false;
 controls.addEventListener('start',()=>{change=true});controls.addEventListener('end',()=>{change=false});
 controls.addEventListener('change',()=>{if(change)api.free()});
 const dirLight=(x,y,z,i,c)=>{const l=new T.DirectionalLight(c,i);l.position.set(x,y,z);scene.add(l)};
 scene.add(new T.HemisphereLight(0xfaffff,0x8ca1b8,1.92));
 dirLight(1,-2,3,1.75,0xfff7eb);dirLight(.1,1,1,.94,0xe4f6ff);dirLight(-2,.4,.55,.69,0xecf4ff);
 const grid=new T.GridHelper(2.6,26,color('grid'),color('grid'));
 grid.rotation.x=Math.PI/2;grid.position.set(.1,0,0);grid.material.transparent=true;grid.material.depthWrite=false;grid.material.opacity=.19;scene.add(grid);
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
 let world=new T.Group(),shells=[],rings=[],decor=new T.Group(),pose,cfg,ui,regions,drawn=false,w=0,h=0,fixCam='iso';
 scene.add(world,decor);
 function poseRobot(){
  if(A.preview){
   const g=A.preview;
   for(const [part,o] of parts){
    const tr=part.side<0?g.parts[part.name]:g.arms[part.side][part.joint];
    if(tr)o.matrix.copy(tr);else o.matrix.identity();
    o.matrixWorldNeedsUpdate=true
   }
   return;
  }
  const transforms=M.joints.map((arm,s)=>{
   const out=mat();return arm.map((j,k)=>{
    const p=vec(j.at),t=mat().makeTranslation(p),r=mat().makeRotationAxis(vec(j.axis),pose[s].q[k]-A.q0[s][k]),inv=mat().makeTranslation(p.multiplyScalar(-1));
    out.multiply(t.multiply(r).multiply(inv));return out.clone()
   })
  });
  for(const [data,o] of parts)if(data.side>=0){o.matrix.copy(transforms[data.side][data.joint]);o.matrixWorldNeedsUpdate=true}
 }
 const handles=Array.from({length:6},(_,k)=>{
  const e=document.createElement('button');e.type='button';e.className='handle';e.innerHTML='<span></span>';marks.appendChild(e);
  let drag=null;
  e.onpointerdown=ev=>{
   if(ev.button!==0)return;ev.preventDefault();e.setPointerCapture(ev.pointerId);
   const d=handleDirection(k),p=vec(A.base[ui.side]),a=project(p),b=project(p.addScaledVector(d,.1));
   const dx=b.x-a.x,dy=b.y-a.y;
   drag={x:ev.clientX,y:ev.clientY,value:cfg.limits[ui.side][k],dx,dy};e.style.zIndex='3';
  };
  e.onpointermove=ev=>{
   if(!drag)return;const d=drag;
   const inc=((ev.clientX-d.x)*d.dx+(ev.clientY-d.y)*d.dy)*100/Math.max(2,d.dx*d.dx+d.dy*d.dy);
   api.length(k,Math.round((d.value+inc)/10)*10)
  };
  e.onlostpointercapture=()=>{drag=null;e.style.zIndex=''};
  e.onkeydown=ev=>{if(ev.key.startsWith('Arrow')){ev.preventDefault();api.length(k,cfg.limits[ui.side][k]+(['ArrowRight','ArrowUp'].includes(ev.key)?10:-10))}};
  return e;
 });
 const tags=[0,1].map(s=>{const e=document.createElement('div');e.className='handtag';e.dataset.s=s;marks.appendChild(e);return e});
 const handleDirection=k=>vec(axes[k>>1]).multiplyScalar((k%2?1:-1)*(ui.side&&k>>1===1?-1:1));
 function project(p){const a=p.clone().project(camera);return {x:(1+a.x)*w/2,y:(1-a.y)*h/2}}
 const place=(e,p)=>{e.style.left=p.x+'px';e.style.top=p.y+'px'};
 function overlay(){
  const s=ui.side,origin=vec(A.base[s]),a=project(origin);
  for(let k=0;k<6;k++){
   const e=handles[k],p=project(origin.clone().addScaledVector(handleDirection(k),cfg.limits[s][k]*.001));
   e.hidden=!ui.bounds||Math.hypot(p.x-a.x,p.y-a.y)<13||p.y>h-60||p.y<46;
   if(!e.hidden)place(e,p);
  }
  for(let j=0;j<2;j++){
   const p=project(vec(pose[j].at));const tag=tags[j];
   const left=j===1? -1:1;
   tag.hidden=(ui.solo&&j!==s)||p.x<-10||p.x>w+10||p.y<38||p.y>h-44;
   if(!tag.hidden){
    const spots=[[38,-15],[38,18],[-38,-15],[-38,18],[49,-43],[48,43],[0,-41],[0,41],[0,-65]];
    const pts=spots.map(([x,y])=>({x:clamp(p.x+left*x,28,w-28),y:clamp(p.y+y,58,h-80)}));
    const free=t=>handles.every(e=>e.hidden||Math.abs(t.x-parseFloat(e.style.left))>37||Math.abs(t.y-parseFloat(e.style.top))>23);
    place(tag,pts.find(free)||pts[0]);
   }
  }
  for(const r of rings)r.quaternion.copy(camera.quaternion);
  const c=el.querySelector('#triad canvas');c.width=c.height=200;
  const g=c.getContext('2d');g.translate(100,100);g.font='bold 27px system-ui';g.textAlign='center';g.textBaseline='middle';
  const cam=camera.quaternion.clone().invert();
  for(let k=0;k<3;k++){
   let u=vec(axes[k]).applyQuaternion(cam);g.fillStyle=g.strokeStyle=['#c35048','#138371','#4b68c2'][k];g.lineWidth=4;g.beginPath();g.moveTo(0,0);
   g.lineTo(u.x*59,-u.y*59);g.stroke();g.fillText('XYZ'[k],u.x*83,-u.y*83);
  }
 }
 function draw(){
  if(drawn)return;drawn=true;requestAnimationFrame(()=>{drawn=false;if(!h||!cfg)return;camera.updateMatrixWorld();overlay();renderer.render(scene,camera)});
 }
 function resize(){
  w=host.clientWidth;h=host.clientHeight;if(!w||!h)return;
  const scale=Math.max(1.24,1.41*h/w);
  camera.left=-scale*w/h/2;camera.right=-camera.left;camera.top=scale/2;camera.bottom=-scale/2;
  camera.updateProjectionMatrix();renderer.setSize(w,h,false);draw();
 }
 function view(name){
  fixCam=name;const at=v(.235,0,name==='top'?.2:.282);
  controls.target.copy(at);camera.position.copy(vec(camvec[name]).normalize().multiplyScalar(3.7).add(at));camera.zoom=name==='top'?.98:1;camera.updateProjectionMatrix();controls.update();draw()
 }
 function paintMap(){
  dispose(decor);
  if(ui.map){
   const s=ui.side,c=A.base[s],ext=cfg.limits[s],x=c[0]+(ext[1]-ext[0])/2000,y=c[1]+(s?-1:1)*(ext[3]-ext[2])/2000;
   const plane=new T.Mesh(new T.PlaneGeometry((ext[0]+ext[1])/1000,(ext[2]+ext[3])/1000),new T.MeshBasicMaterial({color:colors[s],transparent:true,opacity:.15,depthWrite:false,side:T.DoubleSide}));
   plane.position.set(x,y,c[2]+ui.level*.001);decor.add(plane);
   const edge=new T.LineSegments(new T.EdgesGeometry(plane.geometry),new T.LineBasicMaterial({color:colors[s]}));edge.position.copy(plane.position);decor.add(edge);
  }
  draw()
 }
 function update(data){
  ({pose,cfg,ui,regions}=data);
  dispose(world);shells=[];rings=[];
  poseRobot();
  for(let s=0;s<2;s++){
   const c=colors[s],center=A.base[s],visible=!ui.solo||s===ui.side;
   tags[s].textContent=['L  左手','R  右手'][s];
   rings.push(pointMark(world,pose[s].at,c,.011));
   if(ui.axes&&A.preview){
    const t=A.preview.hands[s].t,base=vec(pose[s].at);
    for(let d=0;d<3;d++){
     const dir=vec(axes[d]).transformDirection(t);
     const arrow=new T.ArrowHelper(dir,base,.101,[0xd74b3f,0x148f5b,0x275cce][d],.021,.011);
     for(const child of arrow.children){
      child.material.transparent=true;child.material.depthTest=false;child.material.depthWrite=false;child.renderOrder=17;
     }
     world.add(arrow)
    }
   }
   if(!visible)continue;
   if(pose[s].i!==A.home){
    rings.push(pointMark(world,center,color('muted'),.006));
    line(world,[pose[s].at,center],c,.64,true)
   }
   if(ui.bounds)boundary(center,cfg.limits[s],s?-1:1,cfg.shape,world,c,s===ui.side);
   for(const code of [1,2,3]){
    if(code!==1&&!ui.blocked)continue;
    const g=shell(A,s,regions[s],code);if(!g)continue;
    const obj=new T.Mesh(g,water(code===1?c:color(code===2?'red3':'amber'),code!==1));obj.userData.side=s;obj.userData.code=code;
    obj.renderOrder=code===1?3:5;world.add(obj);shells.push(obj)
   }
   const values=regions[s].state,pts=[[],[],[]];
   for(let i=0;i<A.n;i++){
    const k=values[i];
    if(k>0&&k<4&&(k===1||ui.blocked))pts[k-1].push(...A.pos(s,i))
   }
   pts.forEach((p,k)=>{
    if(!p.length)return;
    const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(p,3));
    const obj=new T.Points(geo,new T.PointsMaterial({color:[c,color('red'),color('amber')][k],size:k?2.2:1.25,sizeAttenuation:false,opacity:k?.49:.28,transparent:true,depthWrite:false}));obj.renderOrder=k?7:4;world.add(obj)
   })
  }
  if(ui.caps)A.caps(pose).forEach((a,k)=>capsule(world,a,k<2?color('amber'):colors[k<4?0:1],k<2));
  for(const [j,o] of handles.entries()){
   const title=api.directions[j]+' '+cfg.limits[ui.side][j]+' mm';
   o.firstChild.textContent=title;o.setAttribute('aria-label',title)
  }
  paintMap()
 }
 let down=null;const ray=new T.Raycaster();
 canvas.addEventListener('pointerdown',e=>{if(!e.button)down=[e.clientX,e.clientY]});
 canvas.addEventListener('pointerup',e=>{
  if(!down||e.button||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return;
  down=null;const r=canvas.getBoundingClientRect();ray.setFromCamera({x:(e.clientX-r.left)*2/w-1,y:1-2*(e.clientY-r.top)/h},camera);
  const hit=ray.intersectObjects(shells,false)[0];if(!hit)return;
  if(hit.object.userData.code!==1){api.blocked(hit.object.userData.code);return}
  const s=hit.object.userData.side,p=hit.point;
  let best=-1,d=.04*.04;
  const q=p.toArray().map((x,k)=>Math.round((x-A.base[s][k])*1000/A.h*(s&&k===1?-1:1)));
  for(let z=q[2]-2;z<=q[2]+2;z++)for(let y=q[1]-2;y<=q[1]+2;y++)for(let x=q[0]-2;x<=q[0]+2;x++){
   let i=A.id(x,y,z);if(regions[s].state[i]!==1)continue;
   const dist=p.distanceToSquared(vec(A.pos(s,i)));if(dist<d){best=i;d=dist}
  }
  if(best>=0)api.choose(s,best)
 });
 new ResizeObserver(resize).observe(host);resize();view('iso');
 return {update,view,paintMap};
}
