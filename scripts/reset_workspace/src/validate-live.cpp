// Independent native forward pass for CSV witnesses. Input is yaw, pitch,
// 7 left, 7 right arm angles, all radians. Output is 12 clearances and 2x TCP.
#define main sample_offline_main
#include "sample.cpp"
#undef main
int main(int argc,char**argv){
 if(argc!=2)return 2;
 Rig rig(YAML::LoadFile(argv[1]));
 auto gs=rig.G;auto es=rig.E;
 float q[16];
 while(std::cin.read((char*)q,sizeof(q))){
  float roll=0;Mat waist;
  rig.model.pWaistKine->forward(q[0],q[1],roll,rig.S[0],rig.S[1],waist);
  rig.model.pCollisionChecker->setBodyCapsulesFromTransforms(Vec::Zero(),waist,rig.S[0],rig.S[1]);
  for(int s=0;s<2;s++){
   Mat local;Vec elbow;VectorXf x=VectorXf::Map(q+2+7*s,7);
   if(!rig.arm(s).forwardTargetPose(x,local,&elbow))return 4;
   gs[s]=rig.S[s]*local;
   es[s]=::apply(rig.S[s],elbow);
  }
  auto d=rig.inspect(gs,es);
  if(d.checked_pairs.size()!=12)return 6;
  for(auto&p:d.checked_pairs)std::cout.write((char*)&p.clearance,sizeof(float));
  for(int s=0;s<2;s++){
   Mat tcp=gs[s]*rig.arm(s).getAnalyticToTargetPose();
   std::cout.write((char*)tcp.data(),sizeof(float)*16);
  }
 }
 return 0;
}
