// Same FP64 MuJoCo FK / spatial Jacobian as p01.features, rounded only for storage.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cstring>
#include <vector>

constexpr int stride = 270;
extern "C" void convert(const mjModel* m, mjData* data, int n,
    const int* ix, const int* dofs, const int* body, const double* qv,
    const double* pre, const double* y, const unsigned char* ok,
    float* out, double* sums) {
  std::vector<double> jac(6*m->nv);
  for (int i=0;i<n;++i) {
    float* dst=out+i*stride;
    for(int mode=0;mode<2;++mode) {
      const double* x=mode ? pre+48*i : qv+32*i;
      for(int j=0;j<16;++j) data->qpos[ix[j]]=x[j];
      mj_kinematics(m,data);
      mj_comPos(m,data);
      for(int h=0;h<2;++h) {
        const int b=body[h];
        auto p=dst+(mode ? 128 : 50)+9*h;
        for(int j=0;j<3;++j) {
          p[j]=data->xpos[3*b+j];
          p[j+3]=data->xmat[9*b+3*j];
          p[j+6]=data->xmat[9*b+3*j+1];
        }
        mj_jacBody(m,data,jac.data(),jac.data()+3*m->nv,b);
        for(int a=0;a<6;++a) {
          double v=0;
          for(int k=0;k<(mode?9:16);++k) {
            const int j=(!mode||k<2)?k:k+7*h;
            const double e=jac[a*m->nv+dofs[j]];
            if(mode) dst[162+54*h+9*a+k]=e;
            v+=e*(mode ? y[16*i+j] : x[16+j]);
          }
          if (!mode) dst[68+6*h+a]=v;
          if (ok[2*i+h]) sums[(1-mode)*2+a/3]+=v*v;
        }
      }
    }
  }
}

static inline void expand(const float* p, float* out) {
  for (int j=-8;j<=0;++j)
    std::memcpy(out+(8+j)*18,p+j*stride,18*sizeof(float));
  std::memcpy(out+162,p+18,128*sizeof(float));
  for(int j=1;j<=4;++j) {
    std::memcpy(out+290+48*(j-1),p-j*stride+18,32*sizeof(float));
    std::memcpy(out+322+48*(j-1),p-j*stride+112,16*sizeof(float));
  }
  std::memcpy(out+482,p-12*stride+18,16*sizeof(float));
  std::memcpy(out+498,p-40*stride+18,16*sizeof(float));
  std::memcpy(out+514,p+146,124*sizeof(float));
}

extern "C" void gather(const float* base, const int* rows, const int* slots,
                       long n, float* out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic,1024) if(threads>1)
  for(long i=0;i<n;++i)
    expand(base+long(rows[i])*stride,out+long(slots?slots[i]:i)*638);
}
