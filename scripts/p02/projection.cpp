// Same 6 x 9 spatial Jacobian as p01.features.Kinematics, reduced in double precision.
#include <mujoco/mujoco.h>
#include <vector>
extern "C" void task_sums(const mjModel* m, mjData* data, int n, const int* ix,
 const int* dofs, const int* bodies, const double* nominal, const double* state,
 const double* raw, const unsigned char* valid, double* sums) {
  std::vector<double> jac(6*m->nv);
  for(int i=0;i<n;++i) {
    if(!valid[2*i] && !valid[2*i+1])continue;
    for(int mode=0;mode<2;++mode) {
      for(int j=0;j<16;++j)data->qpos[ix[j]]=mode?state[32*i+j]:nominal[16*i+j];
      mj_kinematics(m,data);
      mj_comPos(m,data);
      for(int h=0;h<2;++h) {
        if(!valid[2*i+h])continue;
        mj_jacBody(m,data,jac.data(),jac.data()+3*m->nv,bodies[h]);
        for(int a=0;a<6;++a) {
          double v=0.;
          for(int k=0;k<(mode?16:9);++k) {
            int j=(mode||k<2)?k:k+7*h;
            v+=jac[a*m->nv+dofs[j]]*(mode?state[32*i+16+j]:raw[16*i+j]);
          }
          sums[mode*2+a/3]+=v*v;
        }
      }
    }
  }
}
