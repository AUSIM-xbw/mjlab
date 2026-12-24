// All distances here are in metres, thresholds shown in the editor in mm.
const rad=Math.PI/180;
export const degrees=1/rad;
export const names=['未纳入','保留点','自碰撞','间距不足','超出偏角','未找到精确解'];
export async function decode(data){
 const text=atob(data),bits=new Uint8Array(text.length);
 for(let i=0;i<bits.length;i++)bits[i]=text.charCodeAt(i);
 const stream=new Blob([bits]).stream().pipeThrough(new DecompressionStream('gzip'));
 return new Uint8Array(await new Response(stream).arrayBuffer());
}
// Same branch and segment endpoint order as A2 closestPointsBetweenSegments.
// The ordered pair table comes from inspectCollisionWithGrippers at reset.
function segment(a,b){
 const x=a[3]-a[0],y=a[4]-a[1],z=a[5]-a[2],u=b[3]-b[0],v=b[4]-b[1],w=b[5]-b[2];
 const i=a[0]-b[0],j=a[1]-b[1],k=a[2]-b[2];
 const A=x*x+y*y+z*z,B=x*u+y*v+z*w,C=u*u+v*v+w*w,E=x*i+y*j+z*k,F=u*i+v*j+w*k,D=A*C-B*B;
 let s=0,t=0;
 if(D<1e-6){s=A<1e-6?0:clip(-E/A);t=C<1e-6?0:clip((B*s+F)/C)}
 else{
  s=(B*F-C*E)/D;t=(A*F-B*E)/D;
  if(s<0){s=0;t=C<1e-6?0:clip(F/C)}
  else if(s>1){s=1;t=C<1e-6?0:clip((B+F)/C)}
  else if(t<0){t=0;s=A<1e-6?0:clip(-E/A)}
  else if(t>1){t=1;s=A<1e-6?0:clip((B-E)/A)}
 }
 return Math.sqrt((i+x*s-u*t)**2+(j+y*s-v*t)**2+(k+z*s-w*t)**2)-a[6]-b[6];
}
function clip(x){return Math.min(1,Math.max(0,x))}
export function diagnostic(M,caps){
 return M.pairs.map(([a,b])=>({a,b,gap:segment(caps[a],caps[b])})).sort((a,b)=>a.gap-b.gap);
}
export class Atlas{
 constructor(M,raw){
  this.meta=M;
  const [x,y,z,nx,ny,nz,h]=M.grid;
  Object.assign(this,{x,y,z,nx,ny,nz,h,n:nx*ny*nz});
  this.cells=raw.slice(0,this.n*2);
  this.head=new Int32Array(this.cells.length+1);
  for(let i=0;i<this.cells.length;i++)this.head[i+1]=this.head[i]+(this.cells[i]===255?0:this.cells[i]);
  const n=this.head.at(-1);
  if((raw.length-this.cells.length)!==52*n)throw Error('采样文件长度错误');
  const data=new Uint8Array(52*n);
  for(let b=0;b<52;b++)for(let r=0,j=this.cells.length+b*n;r<n;r++)data[r*52+b]=raw[j+r];
  this.data=new Float32Array(data.buffer);
  this.base=M.tcp.map(mat=>mat.slice(0,3).map(row=>row[3]));
  this.home=this.id(0,0,0);
  this.q0=[M.q.slice(3,10),M.q.slice(10,17)];
  this.limit=[-x*h,(x+nx-1)*h,-y*h,(y+ny-1)*h,-z*h,(z+nz-1)*h];
  if(this.cells[this.home]===0||this.cells[this.n+this.home]===0)throw Error('缺少复位构型');
 }
 id(x,y,z){return x-this.x+this.nx*(y-this.y+this.ny*(z-this.z))}
 xyz(i){return [i%this.nx+this.x,Math.floor(i/this.nx)%this.ny+this.y,Math.floor(i/(this.nx*this.ny))+this.z]}
 delta(s,i){return this.xyz(i).map((v,k)=>v*this.h*.001*(s&&k===1?-1:1))}
 pos(s,i){return this.delta(s,i).map((v,k)=>this.base[s][k]+v)}
 isReset(s,i,r){return i===this.home&&r===this.head[this.home+s*this.n]}
 node(s,i,r){
  const d=this.data,j=r*13;
  return {i,r,q:this.isReset(s,i,r)?this.q0[s].slice():Array.from(d.subarray(j,j+7)),at:this.pos(s,i),angle:d[j+10]*degrees};
 }
 reset(s){return this.node(s,this.home,this.head[this.home+s*this.n])}
 arm(s,i,r){
  const v=this.delta(s,i),a=this.meta.capsules.slice(2+2*s,4+2*s).map(c=>c.slice());
  for(let k=0;k<3;k++){
   a[0][k]+=v[k];a[0][k+3]=this.data[13*r+7+k];a[1][k]+=v[k];a[1][k+3]+=v[k];
  }
  return a;
 }
 caps(pose){
  return [...this.meta.capsules.slice(0,2),...this.arm(0,pose[0].i,pose[0].r),...this.arm(1,pose[1].i,pose[1].r)];
 }
 range(s,cfg,pose){
  const lim=cfg.limits[s],sideIndex=s*this.n,ell=cfg.shape==='ellipsoid',angle=cfg.angle*rad,margin=cfg.margin/1000;
  const other=pose[1-s],otherHome=this.isReset(1-s,other.i,other.r),back=this.arm(1-s,other.i,other.r);
  const dbOther=this.data[13*other.r+11];
  const state=new Uint8Array(this.n),which=new Int32Array(this.n).fill(-1),gaps=new Float32Array(this.n);
  const tally=[0,0,0,0,0,0];
  const lo=[0,2,4].map(k=>-Math.floor(lim[k]/this.h)),hi=[1,3,5].map(k=>Math.floor(lim[k]/this.h));
  for(let z=lo[2];z<=hi[2];z++)for(let y=lo[1];y<=hi[1];y++)for(let x=lo[0];x<=hi[0];x++){
   if(ell && (x*this.h/lim[x>0?1:0])**2+(y*this.h/lim[y>0?3:2])**2+(z*this.h/lim[z>0?5:4])**2>1+1e-7)continue;
   const i=this.id(x,y,z),k=i+sideIndex;
   let code=this.cells[k]===255?2:5,top=-Infinity,selected=-1,allowed=false;
   for(let r=this.head[k];r<this.head[k+1];r++){
    const j=r*13;
    let gap=this.data[j+12];
    if(!otherHome){
     const a=this.arm(s,i,r),L=s?back:a,R=s?a:back;
     gap=Math.min(this.data[j+11],dbOther,segment(L[0],R[0]),segment(L[0],R[1]),segment(L[1],R[0]),segment(L[1],R[1]));
    }
    top=Math.max(gap,top);
    if(gap<=margin+0.000002)continue;
    allowed=true;
    if(this.data[j+10]<=angle+1e-7){
     code=1;selected=r;gaps[i]=gap;
     if(i!==pose[s].i||pose[s].r===r||pose[s].r<r)break;
    }
   }
   if(selected<0&&this.cells[k]>0&&this.cells[k]!==255)code=allowed?4:top<=0?2:3;
   which[i]=selected;state[i]=code;tally[code]++;
  }
  return {state,which,tally,gaps,lo,hi,lim,ell,total:tally.reduce((a,b)=>a+b,0)};
 }
}
