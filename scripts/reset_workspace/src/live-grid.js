import {articulated} from './geometry.js';
export const axisLimits=[640,660,920,760,900,700];
export const reasons=['范围外','保留点','自碰撞','间距不足','偏角超限','未解出','另一手无解'];
const series=(l,h,n)=>Array.from(new Set([...(l<=0&&h>=0?[0]:[]),...Array.from({length:n},(_,i)=>+(l+(h-l)*i/(n-1)).toFixed(5))]));
const product=(...lists)=>lists.reduce((a,b)=>a.flatMap(p=>b.map(v=>p.concat(v))),[[]]);
export const defaults=()=>({
 limits:[[160,200,200,160,140,200],[160,200,200,160,140,200]],angle:45,margin:5,shape:'box',mirror:true,
 yaw:0,pitch:0,hipRange:true,yawLo:-25,yawHi:25,pitchLo:0,pitchHi:24,samples:3,
 rpy:[[0,0,0],[0,0,0]],spread:[[15,15,15],[15,15,15]],rotRange:false,linkRot:true,
 follow:true,grid:20
});
export const initialPins=c=>c.rpy.map(r=>({r:r.slice(),d:[0,0,0]}));
const norm2=p=>p.reduce((a,b)=>a+b*b,0);
export function query(c,pins){
 const hips=c.hipRange?product(series(c.yawLo,c.yawHi,c.samples),series(c.pitchLo,c.pitchHi,c.samples)).sort((a,b)=>norm2(a)-norm2(b)):[[c.yaw,c.pitch]];
 const rotations=c.rpy.map((r,s)=>product(...r.map((v,k)=>c.rotRange?Array.from(new Set([v,v-c.spread[s][k],v+c.spread[s][k]])):[v])).sort((a,b)=>norm2(a.map((v,k)=>v-r[k]))-norm2(b.map((v,k)=>v-r[k]))));
 let step=c.grid;
 for(;;){
  const size=c.limits.map(l=>[0,2,4].reduce((a,k)=>a*(1+Math.floor(l[k]/step)+Math.floor(l[k+1]/step)),1));
  if(size[0]+size[1]<=620000 && hips.length*(size[0]*rotations[0].length+size[1]*rotations[1].length)<=14000000)break;
  step+=10;
 }
 return {hips,rotations,limits:c.limits.map(a=>a.slice()),ell:c.shape==='ellipsoid',follow:c.follow,angle:c.angle,margin:c.margin,step,pins:structuredClone(pins)};
}
export class Grid{
 constructor(m){
  this.meta=m;this.limit=axisLimits;
  this.q0=[m.q.slice(3,10),m.q.slice(10,17)];this.base=m.tcp.map(t=>t.slice(0,3).map(v=>v[3]));
 }
 id(x,y,z){return x-this.x+this.nx*(y-this.y+this.ny*(z-this.z))}
 xyz(i){return [i%this.nx+this.x,Math.floor(i/this.nx)%this.ny+this.y,Math.floor(i/(this.nx*this.ny))+this.z]}
 delta(s,i){return this.xyz(i).map((v,k)=>v*this.h*.001*(s&&k===1?-1:1))}
 mm(s,i){return this.xyz(i).map((v,k)=>v*this.h*(s&&k===1?-1:1))}
 pos(s,i){return this.delta(s,i).map((v,k)=>this.base[s][k]+v)}
 load(Q,raw){
  this.query=Q;const h=this.h=Q.step;
  const lim=Q.limits[0].map((v,k)=>Math.max(v,Q.limits[1][k]));
  const dim=k=>1+Math.floor(lim[k]/h)+Math.floor(lim[k+1]/h);
  [this.x,this.y,this.z]=[0,2,4].map(k=>-Math.floor(lim[k]/h));this.nx=dim(0);this.ny=dim(2);this.nz=dim(4);
  this.n=this.nx*this.ny*this.nz;this.home=this.id(0,0,0);
  const bytes=new Uint8Array(raw);
  this.flags=Array.from({length:Q.hips.length},(_,k)=>[bytes[2*k],bytes[2*k+1]]);
  let k=this.flags.length*2,cursor=0;
  this.regions=Q.limits.map((lim,s)=>{
   const lo=[0,2,4].map(j=>-Math.floor(lim[j]/h)),hi=[1,3,5].map(j=>Math.floor(lim[j]/h));
   const tally=[0,0,0,0,0,0,0],state=new Uint8Array(this.n),which=new Int32Array(this.n).fill(-1);
   let nearest=-1,dist=Infinity;
   const pin=Q.pins[s].d;
   for(let z=lo[2];z<=hi[2];z++)for(let y=lo[1];y<=hi[1];y++)for(let x=lo[0];x<=hi[0];x++,k++){
    const code=bytes[k];if(!code)continue;
    const i=this.id(x,y,z);state[i]=code;tally[code]++;
    if(code===1){
     which[i]=cursor;cursor+=20;
     const dd=(x*h-pin[0])**2+((s?-y:y)*h-pin[1])**2+(z*h-pin[2])**2;
     if(dd<dist){dist=dd;nearest=i}
    }
   }
   return {lo,hi,lim,ell:Q.ell,tally,total:tally.reduce((a,b)=>a+b,0),state,which,nearest};
  });
  if(k+cursor*4!==raw.byteLength)throw Error('求解结果长度不匹配');
  this.data=new Float32Array(raw.slice(k));return this.regions
 }
 record(s,i){const r=this.regions[s].which[i];return this.data.subarray(r,r+20)}
 select(s,i){
  let hip=this.query.hips[0],q=this.q0,valid=i>=0&&this.regions[s].state[i]===1;
  if(valid){const a=this.record(s,i);hip=Array.from(a.slice(0,2));q=[6,13].map(k=>Array.from(a.slice(k,k+7)))}
  const g=articulated(this.meta,hip,q);
  for(const [j,p] of g.hands.entries()){
   const d=p.at.map((v,k)=>(v-this.base[j][k])*1000/this.h);
   const ix=this.id(Math.round(d[0]),Math.round(d[1])*(j?-1:1),Math.round(d[2]));
   p.i=d.every(x=>Math.abs(x-Math.round(x))<.01)&&ix>=0&&ix<this.n?ix:-1;
  }
  const gap=valid?this.record(s,i)[5]:null;
  return this.preview={...g,valid,gap,s,i};
 }
 caps(){return this.preview.caps}
}
export async function solve(Q,signal){
 const response=await fetch('/solve',{method:'POST',body:JSON.stringify(Q),headers:{'Content-Type':'application/json'},signal});
 if(!response.ok)throw Error('求解器响应 '+response.status);
 return response.arrayBuffer();
}
