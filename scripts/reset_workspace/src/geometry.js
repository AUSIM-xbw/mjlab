// P2 joint and parallel-link transforms in the base_link frame. Matrices act
// on the mesh coordinates at the reference pose baked by bake.py.
import * as T from 'three';
const rad=Math.PI/180,vec=p=>new T.Vector3(...p),M=()=>new T.Matrix4();
const trans=p=>M().makeTranslation(p),neg=p=>p.clone().negate(),rot=(v,a)=>M().makeRotationAxis(v,a);
const turn=(p,v,a)=>trans(p).multiply(rot(v,a)).multiply(trans(neg(p)));
const frame=(source,target)=>M().makeRotationFromQuaternion(new T.Quaternion().setFromUnitVectors(source.clone().normalize(),target.clone().normalize()));
const position=(p,m)=>vec(p).applyMatrix4(m).toArray();
export function articulated(meta,hip,q){
 const yaw=hip[0]*rad,pitch=hip[1]*rad;
 const pivot=vec(meta.waist.pivot);
 const a=turn(pivot,vec([0,0,1]),yaw);
 const b=a.clone().multiply(turn(pivot,vec([0,1,0]),pitch));
 const parts={waist01_link:a,waist02_link:b,waist03_link:b,head01_link:b,head02_link:b};
 const motors=[];
 // P2 pitch/roll inverse kinematics on the zero-roll branch.
 const base=M().set(...meta.waist.rollFrame.flat());
 const yawFrame=M().set(...meta.waist.yawFrame.flat());
 const waist=b.clone().multiply(base),back=base.clone().invert();
 for (const side of meta.waist.sides){
  const pt=k=>vec(side[k].xyz);
  const anchor=pt('anchor').applyMatrix4(yawFrame).applyMatrix4(a).applyMatrix4(waist.clone().invert());
  const crank=pt('crank'),swing=pt('swing'),d=anchor.clone().sub(crank);
  const c=d.y*swing.y+d.z*swing.z,s=-d.y*swing.z+d.z*swing.y;
  const rhs=(d.lengthSq()+swing.lengthSq()-2*d.x*swing.x-pt('tip').lengthSq())/2;
  const da=Math.acos(T.MathUtils.clamp(rhs/Math.hypot(c,s),-1,1)),ph=Math.atan2(s,c);
  const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x));
  const ang=[wrap(ph+da),wrap(ph-da)].sort((x,y)=>Math.abs(x)-Math.abs(y))[0];
  motors.push(ang*side.crank.axis[0]);
  const k=M().makeRotationX(ang);
  const rod=crank.clone().add(swing),joint=crank.clone().add(swing.clone().applyMatrix4(k));
  const upper=pt('upper'),lower=upper.clone().add(pt('slide'));
  const foot=lower.clone().sub(crank).applyMatrix4(k).add(crank);
  const spring=frame(pt('slide'),foot.clone().sub(upper));
  function link(name,orig,dest,rotation){
   parts[side.prefix+'_'+name+'_link']=waist.clone().multiply(trans(dest)).multiply(rotation).multiply(trans(neg(orig))).multiply(back)
  }
  link('crank',crank,crank,k);
  link('rod',rod,joint,frame(pt('tip'),anchor.sub(joint)));
  link('spring_cylinder',upper,upper,spring);
  link('spring_rod',lower,foot,spring);
 }
 const home=[meta.q.slice(3,10),meta.q.slice(10,17)];
 const arms=meta.joints.map((list,s)=>{
  const out=b.clone();return list.map((j,k)=>out.multiply(turn(vec(j.at),vec(j.axis),q[s][k]-home[s][k])).clone());
 });
 const caps=meta.capsules.map((c,i)=>{
  let x,y;
  if(i===0)x=y=b;
  else if(i===1){x=M();y=b}
  else{const arm=arms[i>=4?1:0];x=arm[6];y=i%2?x:arm[2]}
  return [...position(c.slice(0,3),x),...position(c.slice(3,6),y),c[6]]
 });
 const hands=arms.map((arm,s)=>{
  const t=arm[6].clone().multiply(M().set(...meta.tcp[s].flat()));
  const init=M().set(...meta.tcp[s].flat());
  const rel=t.clone().multiply(init.invert());
  const r=new T.Euler().setFromRotationMatrix(rel,'ZYX');
  return {q:q[s],at:new T.Vector3().setFromMatrixPosition(t).toArray(),angle:Math.max(...q[s].map((v,j)=>Math.abs(v-home[s][j])/rad)),r:[r.x/rad,r.y/rad,r.z/rad],t}
 });
 return {parts,arms,hands,caps,hip,motors}
}
