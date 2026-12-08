#include "block_neon.h"
#include <array>
#include <cstring>
#include <numeric>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
using Index=long long;
using Lane=std::array<float,4>;
struct Cache {
  bool dirty=true, usable=false;
  Index width=0, blocks=0, packs=0;
  std::vector<Index> old_p,old_i,parent,local,indices,rp,ri;
  std::vector<Lane> coefficients,diagonal,values;
  FqNeonStats stats{};

  Index root(Index x) {
    while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}
    return x;
  }
  void topology(Index n,const Index* p,const Index* i) {
    usable=false;
    old_p.assign(p,p+n+1);old_i.clear();
    if(p[n])old_i.assign(i,i+p[n]);
    parent.resize(n);std::iota(parent.begin(),parent.end(),0);
    for(Index j=0;j<n;++j) {
      if(p[j]<0 || p[j+1]<p[j])return;
      for(Index k=p[j];k<p[j+1];++k) {
        if(i[k]<=j || i[k]>=n)return;
        parent[root(i[k])]=root(j);
      }
    }
    std::vector<std::vector<Index>> groups(n);
    for(Index j=0;j<n;++j)groups[root(j)].push_back(j);
    width=0;blocks=0;indices.clear();local.resize(n);
    for(const auto& group:groups)if(!group.empty()) {
      if(!width)width=group.size();
      if(static_cast<Index>(group.size())!=width)return;
      ++blocks;
      for(Index j=0;j<width;++j){local[group[j]]=j;indices.push_back(group[j]);}
    }
    if(blocks<2)return;
    packs=(blocks+3)/4;rp.clear();ri.clear();
    for(Index j=0;j<width;++j) {
      rp.push_back(ri.size());const auto col=indices[j];
      for(Index k=p[col];k<p[col+1];++k)ri.push_back(local[i[k]]);
    }
    rp.push_back(ri.size());
    for(Index b=1;b<blocks;++b)for(Index j=0;j<width;++j) {
      const auto col=indices[b*width+j];
      if(p[col+1]-p[col]!=rp[j+1]-rp[j])return;
      for(Index k=p[col];k<p[col+1];++k)
        if(local[i[k]]!=ri[rp[j]+k-p[col]])return;
    }
    coefficients.assign(ri.size()*packs,Lane{});
    diagonal.assign(width*packs,Lane{});values.assign(width*packs,Lane{});
    usable=true;
  }
  void prepare(Index n,const Index* p,const Index* i,const float* l,const float* d) {
    if(!dirty)return;
    if(old_p.size()!=static_cast<std::size_t>(n+1) ||
       std::memcmp(old_p.data(),p,(n+1)*sizeof(Index)) ||
       old_i.size()!=static_cast<std::size_t>(p[n]) ||
       (p[n] && std::memcmp(old_i.data(),i,p[n]*sizeof(Index))))topology(n,p,i);
    if(usable) {
      for(Index b=0;b<blocks;++b)for(Index j=0;j<width;++j) {
        const auto col=indices[b*width+j];
        diagonal[j*packs+b/4][b%4]=d[col];
        for(Index k=p[col];k<p[col+1];++k)
          coefficients[(rp[j]+k-p[col])*packs+b/4][b%4]=l[k];
      }
      ++stats.repacks;
    }
    dirty=false;
  }
};
}
extern "C" void* fq_neon_create(void) {try{return new Cache;}catch(...){return nullptr;}}
extern "C" void fq_neon_destroy(void* cache){delete static_cast<Cache*>(cache);}
extern "C" void fq_neon_invalidate(void* cache){if(cache)static_cast<Cache*>(cache)->dirty=true;}
extern "C" FqNeonStats fq_neon_stats(const void* cache) {
  return cache?static_cast<const Cache*>(cache)->stats:FqNeonStats{};
}
extern "C" int fq_neon_solve(void* opaque,Index n,const Index* p,const Index* i,
                              const float* l,const float* d,float* x) {
  auto* c=static_cast<Cache*>(opaque);
  if(!c)return 0;
#if defined(__aarch64__)
  if(n>0 && p && d && x && p[0]==0 && p[n]>=0 && (!p[n] || (i && l))) {
    try {
      c->prepare(n,p,i,l,d);
      if(c->usable) {
        for(Index b=0;b<c->blocks;++b)for(Index j=0;j<c->width;++j)
          c->values[j*c->packs+b/4][b%4]=x[c->indices[b*c->width+j]];
        for(Index j=0;j<c->width;++j)for(Index k=c->rp[j];k<c->rp[j+1];++k)
          for(Index b=0;b<c->packs;++b) {
            auto& dst=c->values[c->ri[k]*c->packs+b];
            const auto product=vmulq_f32(vld1q_f32(c->coefficients[k*c->packs+b].data()),vld1q_f32(c->values[j*c->packs+b].data()));
            vst1q_f32(dst.data(),vsubq_f32(vld1q_f32(dst.data()),product));
          }
        for(std::size_t j=0;j<c->values.size();++j)
          vst1q_f32(c->values[j].data(),vmulq_f32(vld1q_f32(c->values[j].data()),vld1q_f32(c->diagonal[j].data())));
        for(Index j=c->width;j-->0;)for(Index k=c->rp[j];k<c->rp[j+1];++k)
          for(Index b=0;b<c->packs;++b) {
            auto& dst=c->values[j*c->packs+b];
            const auto product=vmulq_f32(vld1q_f32(c->coefficients[k*c->packs+b].data()),vld1q_f32(c->values[c->ri[k]*c->packs+b].data()));
            vst1q_f32(dst.data(),vsubq_f32(vld1q_f32(dst.data()),product));
          }
        // No allocations or throwing operations after this point.
        for(Index b=0;b<c->blocks;++b)for(Index j=0;j<c->width;++j)
          x[c->indices[b*c->width+j]]=c->values[j*c->packs+b/4][b%4];
        ++c->stats.optimized;return 1;
      }
    }catch(...){c->usable=false;c->dirty=true;}
  }
#endif
  ++c->stats.fallback;return 0;
}
