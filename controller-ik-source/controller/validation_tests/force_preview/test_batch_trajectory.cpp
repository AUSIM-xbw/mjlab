#include "force_control/batch_trajectory.h"
#include <gtest/gtest.h>
#include <cmath>
using namespace force_control;
namespace {
constexpr TimeNs ms=1000000;
std::vector<PositionKnot> initial() {
  return {{0,0},{20*ms,.01},{40*ms,.03},{60*ms,.04},{100*ms,.08},{200*ms,.1}};
}
void same(const std::vector<CubicSegment>& a,const std::vector<CubicSegment>& b) {
  ASSERT_EQ(a.size(),b.size());
  for (std::size_t i=0;i<a.size();++i) {
    EXPECT_EQ(a[i].begin_ns,b[i].begin_ns); EXPECT_EQ(a[i].end_ns,b[i].end_ns);
    EXPECT_EQ(a[i].c,b[i].c);
  }
}
}
TEST(BatchTrajectory, FourFutureKnotsPreserveSeedPositionAndVelocity) {
  constexpr TimeNs now = 100 * ms;
  const std::vector<PositionKnot> future{
    {now + 20 * ms, .21}, {now + 40 * ms, .23},
    {now + 60 * ms, .25}, {now + 80 * ms, .26}};
  BatchTrajectory curve(future.size());
  ASSERT_TRUE(curve.seed({now, .20}, .15));
  ASSERT_TRUE(curve.replaceFuture(future, 0, /*terminal_hold=*/false).accepted);

  ReferenceSample sample;
  ASSERT_TRUE(curve.sample(now, sample));
  EXPECT_DOUBLE_EQ(sample.q, .20);
  EXPECT_DOUBLE_EQ(sample.v, .15);
  ASSERT_TRUE(curve.sample(now + 5 * ms, sample));
  for (const auto& knot : future) {
    ASSERT_TRUE(curve.sample(knot.time_ns, sample));
    EXPECT_NEAR(sample.q, knot.q, 1e-12);
  }
  EXPECT_EQ(curve.endTime(), now + 80 * ms);
}
TEST(BatchTrajectory, StrictThresholdSkipsEqualityAndConflictingOverlap) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial()));
  ASSERT_TRUE(curve.freezeThrough(40*ms));
  const auto old=curve.segments();
  auto result=curve.replaceFuture({{30*ms,1},{40*ms,-1},{45*ms,.9},
    {59*ms,.8},{60*ms,.7},{70*ms,.1},{100*ms,.15}},20*ms);
  ASSERT_TRUE(result.accepted); EXPECT_EQ(result.boundary_ns,40*ms);
  EXPECT_EQ(result.connect_ns,70*ms); EXPECT_EQ(result.skipped_points,5u);
  ASSERT_GE(curve.segments().size(),3u);
  EXPECT_EQ(curve.segments()[0].c,old[0].c);
  EXPECT_EQ(curve.segments()[1].c,old[1].c);
  ReferenceSample value; ASSERT_TRUE(curve.sample(70*ms,value)); EXPECT_NEAR(value.q,.1,1e-12);
  ASSERT_TRUE(curve.sample(100*ms,value)); EXPECT_NEAR(value.q,.15,1e-12);
  EXPECT_NEAR(value.v,0,1e-12);
}
TEST(BatchTrajectory, BothEndsC1AndNewSuffixKnotsInterpolated) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial()));
  curve.freezeThrough(40*ms);
  auto result=curve.replaceFuture({{45*ms,3},{70*ms,.4},{90*ms,.5},{140*ms,.2}},20*ms);
  ASSERT_TRUE(result.accepted);
  const auto& s=curve.segments();
  for (std::size_t i=1;i<s.size();++i) {
    ASSERT_EQ(s[i-1].end_ns,s[i].begin_ns);
    const auto a=s[i-1].sample(s[i-1].end_ns),b=s[i].sample(s[i].begin_ns);
    EXPECT_NEAR(a.q,b.q,1e-12); EXPECT_NEAR(a.v,b.v,1e-10);
  }
  EXPECT_NEAR(s[2].sample(70*ms).v,5,1e-10);
}
TEST(BatchTrajectory, NoCandidateAndMalformedBatchKeepOldCoefficients) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial())); curve.freezeThrough(40*ms);
  const auto old=curve.segments();
  EXPECT_FALSE(curve.replaceFuture({{40*ms,8},{60*ms,9}},20*ms).accepted); same(old,curve.segments());
  EXPECT_FALSE(curve.replaceFuture({{80*ms,8},{80*ms,9}},20*ms).accepted); same(old,curve.segments());
  EXPECT_FALSE(curve.replaceFuture({{80*ms,8},{100*ms,NAN}},20*ms).accepted); same(old,curve.segments());
}
TEST(BatchTrajectory, InteriorCommitSplitsPolynomialWithoutChangingPastOrBoundaryState) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial()));
  const auto old=curve;
  ASSERT_TRUE(curve.freezeThrough(80*ms)); EXPECT_EQ(curve.boundary(),80*ms);
  auto result=curve.replaceFuture({{105*ms,.5},{120*ms,.4},{130*ms,.3}},20*ms);
  ASSERT_TRUE(result.accepted); EXPECT_EQ(result.connect_ns,105*ms);
  for (TimeNs t=0;t<=80*ms;t+=ms) {
    ReferenceSample before,after;
    ASSERT_TRUE(old.sample(t,before));ASSERT_TRUE(curve.sample(t,after));
    EXPECT_DOUBLE_EQ(before.q,after.q);EXPECT_DOUBLE_EQ(before.v,after.v);
  }
  const auto& segments=curve.segments();
  for (std::size_t i=1;i<segments.size();++i) {
    ASSERT_EQ(segments[i-1].end_ns,segments[i].begin_ns);
    auto left=segments[i-1].sample(segments[i].begin_ns),right=segments[i].sample(segments[i].begin_ns);
    EXPECT_NEAR(left.q,right.q,1e-12); EXPECT_NEAR(left.v,right.v,1e-10);
  }
  EXPECT_EQ(segments[3].c,old.segments()[3].c);
  EXPECT_EQ(segments[3].end_ns,80*ms);
}
TEST(BatchTrajectory, LongBridgeNeverFreezesUnissuedSeconds) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize({{0,0},{10000*ms,1}}));
  for(int tick=0;tick<100;++tick) {
    const auto phase=tick*20*ms;
    ASSERT_TRUE(curve.advanceTo(phase)); ASSERT_TRUE(curve.freezeThrough(phase+20*ms));
    EXPECT_EQ(curve.boundary(),phase+20*ms);
    ReferenceSample before; ASSERT_TRUE(curve.sample(phase+20*ms,before));
    auto update=curve.replaceFuture({{phase+30*ms,2},{phase+60*ms,.5},{phase+10000*ms,1}},20*ms);
    ASSERT_TRUE(update.accepted); EXPECT_EQ(update.connect_ns,phase+60*ms);
    ReferenceSample after; ASSERT_TRUE(curve.sample(phase+20*ms,after));
    EXPECT_DOUBLE_EQ(before.q,after.q); EXPECT_DOUBLE_EQ(before.v,after.v);
    EXPECT_LE(curve.segments().size(),5u);
  }
}
TEST(BatchTrajectory, FiniteTailHoldsAndCanBeReplacedAfterCompletion) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial()));
  ASSERT_TRUE(curve.advanceTo(400*ms)); ASSERT_TRUE(curve.freezeThrough(420*ms));
  auto result=curve.replaceFuture({{440*ms,.3},{450*ms,.4},{500*ms,.5}},20*ms);
  ASSERT_TRUE(result.accepted); EXPECT_EQ(result.connect_ns,450*ms);
  ReferenceSample sample; ASSERT_TRUE(curve.sample(420*ms,sample)); EXPECT_DOUBLE_EQ(sample.q,.1);
  EXPECT_DOUBLE_EQ(sample.v,0); ASSERT_TRUE(curve.sample(1000*ms,sample));
  EXPECT_DOUBLE_EQ(sample.q,.5); EXPECT_DOUBLE_EQ(sample.v,0);
}
TEST(BatchTrajectory, ReplacementRemovesEntireObsoleteTail) {
  BatchTrajectory curve; ASSERT_TRUE(curve.initialize(initial())); curve.freezeThrough(20*ms);
  ASSERT_TRUE(curve.replaceFuture({{50*ms,-.2},{70*ms,-.3}},20*ms).accepted);
  EXPECT_EQ(curve.endTime(),70*ms);
  ReferenceSample sample; ASSERT_TRUE(curve.sample(200*ms,sample)); EXPECT_DOUBLE_EQ(sample.q,-.3);
}
TEST(BatchTrajectory, RepeatedUpdatesPreserveCommittedSegmentsAndBoundMemory) {
  BatchTrajectory curve(30); ASSERT_TRUE(curve.initialize(initial()));
  for (int tick=0;tick<100;++tick) {
    const auto t=tick*20*ms;
    ASSERT_TRUE(curve.advanceTo(t)); ASSERT_TRUE(curve.freezeThrough(t+20*ms));
    const auto old=curve.segments(); const auto boundary=curve.boundary();
    std::vector<PositionKnot> next;
    for (int k=-1;k<=10;++k) next.push_back({boundary+k*10*ms,.1*std::sin(tick*.1+k*.2)});
    ASSERT_TRUE(curve.replaceFuture(next,20*ms).accepted);
    for (const auto& s:old) if (s.end_ns<=boundary) {
      bool found=false;
      for (const auto& n:curve.segments()) if (n.begin_ns==s.begin_ns) { EXPECT_EQ(n.c,s.c); found=true; }
      EXPECT_TRUE(found);
    }
    EXPECT_LE(curve.segments().size(),30u);
  }
}
TEST(BatchTrajectory, CapacityAndNonfiniteCoefficientsRejectAtomically) {
  BatchTrajectory curve(6); ASSERT_TRUE(curve.initialize(initial())); curve.freezeThrough(100*ms);
  const auto old=curve.segments();
  EXPECT_FALSE(curve.replaceFuture({{130*ms,1},{140*ms,2},{150*ms,3},{160*ms,4}},20*ms).accepted);
  same(old,curve.segments());
}
