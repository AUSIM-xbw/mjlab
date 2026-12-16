// Stateless network, stateful 200 Hz host. The host sees measured feedback,
// executed receipts and arrived hand targets only. All poses are xyz+rot6d.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>

namespace {
constexpr int64_t tick=5000000, timeout=150000000, gap=40000000, window=25000000;
constexpr int width=512;
using Pose=std::array<float,9>;
using Packet=std::array<float,20>;
using Snap=std::array<float,48>;
struct Event {
  int64_t stamp, arrival;
  Packet value;
};
bool jump(const float* a,const float* b) {
  double dist=0,trace=0;
  for(int i=0;i<3;++i) {
    const int j=3+(i+1)%3,k=3+(i+2)%3;
    const double x=a[i]-b[i];
    dist+=x*x;
    const double ca=a[j]*a[k+3]-a[k]*a[j+3],cb=b[j]*b[k+3]-b[k]*b[j+3];
    trace+=a[3+i]*b[3+i]+a[6+i]*b[6+i]+ca*cb;
  }
  return dist>0.09*0.09 || trace<1+2*0.8660254037844386;
}
// Accepted source stamps increase strictly. Arrival controls admission only.
// A 25 ms window has five visible packets including the current packet.
// Keep the extra legacy history slot missing even on bursts (384-D ABI).
struct TargetPoseBuffer {
  static_assert(window == 5*tick);
  static constexpr int capacity = window/tick;
  std::array<Event,capacity> recent{};
  int count = 0;
  std::optional<Event> anchor;
  // For each of the next five control ticks only the last packet crossing
  // the left edge can become the anchor. Preserve that packet even when a
  // sub-tick burst evicts it from the five visible entries.
  std::array<std::optional<Event>,capacity> due{};

  void advance(int64_t t) {
    auto& next = due[(t/tick)%capacity];
    if (next) {
      anchor = *next;
      next.reset();
    }
    int first = 0;
    while (first < count && t-recent[first].stamp >= window) ++first;
    if (first) {
      std::move(recent.begin()+first,recent.begin()+count,recent.begin());
      count -= first;
    }
  }

  void push(int64_t t, const Event& event) {
    const auto age = t-event.stamp;
    if (age >= window) {
      // Late arrival, including the exact boundary.
      anchor = event;
      return;
    }
    const auto until = (window-age+tick-1)/tick;
    due[(t/tick+until)%capacity] = event;
    if (count == capacity) {
      std::move(recent.begin()+1,recent.end(),recent.begin());
      --count;
    }
    recent[count++] = event;
  }

  const Event* newest(int offset) const {
    return offset < count ? &recent[count-1-offset] : nullptr;
  }

  void encode(int64_t t, float* x) const {
    auto clock=[t](const Event* e,float* dst) {
      dst[0]=e?float(t-e->stamp)/tick:-1;
      dst[1]=e?float(e->arrival-e->stamp)/tick:0;
    };
    clock(newest(0),x+118);
    for (int i=0;i<6;++i) {
      float* out=x+120+22*i;
      const Event* e=i<5 ? newest(i+1) : (anchor ? &*anchor : nullptr);
      // Missing = held pose, zero validity and negative age, not a
      // stationary target. The caller has zero-initialized the vector.
      if(e) std::copy_n(e->value.data(),20,out);
      else std::copy_n(x,18,out);
      clock(e,out+20);
    }
  }
};
struct Host {
  int64_t step=0,seed=0,last=-1,source=std::numeric_limits<int64_t>::min();
  TargetPoseBuffer targets;
  std::array<Snap,41> history{};
  Pose trusted[2]{},held[2]{};
  bool holding[2]{};
#ifdef MZ2603_TRAIN_REACQUIRE
  // Simulation training only. Require two adjacent, mutually consistent
  // fresh packets before accepting a new reference far from trusted FK.
  Event pending{};
  bool confirming=false;
#endif
  void reset(const float* fk) {
#ifdef MZ2603_TRAIN_REACQUIRE
    confirming=false;
#endif
    seed=step;last=-1;targets={};
    for(int h=0;h<2;++h) {
      std::copy_n(fk+h*9,9,held[h].data());
      trusted[h]=held[h];holding[h]=false;
    }
  }
  // measured = q, v, FK, nominal q, nominal v, previous applied acceleration
  void update(const float* measured,const int64_t* stamp,const int64_t* recv,
              const float* value,int n,float* x,int32_t* stats) {
    const auto t=step*tick;
    const float* fk=measured+32;
    bool reseed=last>=0 && t-last>timeout;
    if(step==0 || reseed) reset(fk);
    targets.advance(t);
    int index=-1,admitted=0,reason=0;
    for(int i=0;i<n;++i) {
      const float* p=value+i*21;
#ifdef MZ2603_TRAIN_REACQUIRE
      const bool previous=confirming;
      confirming=false;
#endif
      if(recv[i]>t || stamp[i]>recv[i] || stamp[i]<=source) {reason=1;continue;}
      source=stamp[i];
      if(t-source>timeout) {reason=2;continue;}
      if(p[20]) {reason=3;continue;}
      const bool far=(p[18] && jump(p,trusted[0].data())) ||
                     (p[19] && jump(p+9,trusted[1].data()));
      if(far) {
#ifdef MZ2603_TRAIN_REACQUIRE
        const auto* prior=pending.value.data();
        const bool stable=previous && source-pending.stamp<=gap &&
            recv[i]>=pending.arrival && recv[i]-pending.arrival<=gap &&
            p[18]==prior[18] && p[19]==prior[19] &&
            (!p[18] || !jump(p,prior)) && (!p[19] || !jump(p+9,prior+9));
        if(!stable) {
          pending.stamp=source;pending.arrival=recv[i];
          std::copy_n(p,20,pending.value.data());
          confirming=true;reason=4;continue;
        }
#else
        reason=4;continue;
#endif
      }
      Event e{};
      e.stamp=source;e.arrival=recv[i];
      for(int h=0;h<2;++h) {
        bool ok=p[18+h];
        const float* hand=ok?p+9*h:fk+9*h;
        std::copy_n(hand,9,trusted[h].data());
        if(ok || !holding[h]) held[h]=trusted[h];
        holding[h]=!ok;
        std::copy_n(held[h].data(),9,e.value.data()+9*h);
        e.value[18+h]=ok;
      }
      if(p[18] || p[19]) {last=recv[i];index=i;reason=far?7:5;++admitted;}
      else {index=-1;reason=6;}
      targets.push(t,e);
    }
    std::fill_n(x,width,0.0f);
    for(int h=0;h<2;++h) {
      std::copy_n(held[h].data(),9,x+9*h);
      if(index>=0) x[18+h]=value[index*21+18+h];
    }
    std::copy_n(measured,98,x+20);
    targets.encode(t,x);
    x[252]=index>=0;x[253]=admitted-(index>=0);x[254]=0;
    x[255]=float(std::min<int64_t>(40,step-seed));
    float* dst=history[step%41].data();
    std::copy_n(measured,32,dst);
    std::copy_n(measured+82,16,dst+32);
    auto past=[&](int ticks) {return history[std::max(seed,step-ticks)%41].data();};
    std::copy_n(past(1),48,x+256);
    std::copy_n(past(4),48,x+304);
    std::copy_n(past(12),16,x+352);
    std::copy_n(past(40),16,x+368);
    int extra=384;
    for(int i:{2,8,20,30}) {std::copy_n(past(i),32,x+extra);extra+=32;}
    stats[0]=index;stats[1]=reason;stats[2]=reseed;
    stats[3]=last<0 || t-last>gap || reason==3 || reason==4 || reason==6;
    ++step;
  }
};
}
extern "C" void* host_create(int n) {return new Host[n]();}
extern "C" void host_destroy(void* ptr) {delete[] static_cast<Host*>(ptr);}
extern "C" void observe(void* ptr,int n,int stride,const float* measured,
    const int64_t* stamp,const int64_t* recv,const float* poses,const int32_t* boundaries,
    float* x,int32_t* stats) {
  auto hosts=static_cast<Host*>(ptr);
  for(int i=0;i<n;++i) {
    int k=boundaries[i];
    hosts[i*stride].update(measured+98*i,stamp+k,recv+k,poses+21*k,
        boundaries[i+1]-k,x+width*i,stats+4*i);
  }
}
