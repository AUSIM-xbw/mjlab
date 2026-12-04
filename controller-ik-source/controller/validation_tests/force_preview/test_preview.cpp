#include "force_control/discrete_trajectory.h"
#include "force_control/acceleration_mpc.h"
#include <gtest/gtest.h>
#include <osqp.h>
#include <cmath>
#include <limits>
using namespace force_control;
constexpr TimeNs ms = 1000000;

TEST(DiscreteTrajectory, InterpolatesAllKnotsAndIsC1) {
  DiscreteTrajectory t(25*ms);
  const double positions[] = {0, .2, -.1, .4};
  for (int i=0;i<4;++i) ASSERT_TRUE(t.push({i*25*ms,positions[i]}));
  ASSERT_TRUE(t.ready());
  for (int i=0;i<4;++i) {
    ReferenceSample s; ASSERT_TRUE(t.sample(i*25*ms,s));
    EXPECT_NEAR(s.q,positions[i],1e-12);
  }
  const auto segments=t.segments();
  for (int i=0;i<2;++i) {
    auto l=segments[i].sample(segments[i].end_ns);
    auto r=segments[i+1].sample(segments[i+1].begin_ns);
    EXPECT_NEAR(l.q,r.q,1e-12); EXPECT_NEAR(l.v,r.v,1e-11);
  }
  ReferenceSample s;
  EXPECT_FALSE(t.sample(-1,s)); EXPECT_FALSE(t.sample(75*ms+1,s));
}

TEST(DiscreteTrajectory, EarlyArrivalDoesNotMoveCursorAndPromotionFreezesOldSegment) {
  DiscreteTrajectory t(25*ms);
  for(int i=0;i<4;++i) ASSERT_TRUE(t.push({i*25*ms,.1*i}));
  const auto old=t.segments();
  ASSERT_TRUE(t.push({100*ms,-.2}));
  EXPECT_EQ(t.pendingCount(),1U);
  EXPECT_EQ(t.beginTime(),0);
  EXPECT_EQ(t.segments()[0].c,old[0].c);
  ASSERT_TRUE(t.advanceTo(30*ms));
  ASSERT_EQ(t.knots().size(),4U);
  EXPECT_EQ(t.beginTime(),25*ms);
  EXPECT_EQ(t.endTime(),100*ms);
  EXPECT_EQ(t.segments()[0].c,old[1].c);
  EXPECT_NE(t.segments()[1].c,old[2].c);
  for (int k=0;k<=25;++k) {
    auto a=old[1].sample((25+k)*ms);
    auto b=t.segments()[0].sample((25+k)*ms);
    EXPECT_DOUBLE_EQ(a.q,b.q); EXPECT_DOUBLE_EQ(a.v,b.v);
  }
  EXPECT_FALSE(t.advanceTo(29*ms));
}

TEST(DiscreteTrajectory, LateArrivalPreservesAlreadyExecutingSegment) {
  DiscreteTrajectory t(20*ms);
  for(int i=0;i<4;++i) ASSERT_TRUE(t.push({i*20*ms,.1*i}));
  ASSERT_TRUE(t.advanceTo(25*ms));
  const auto frozen=t.segments()[0];
  ASSERT_TRUE(t.push({80*ms,-.1}));
  EXPECT_EQ(t.segments()[0].c,frozen.c);
  ReferenceSample s;
  ASSERT_TRUE(t.sample(80*ms,s)); EXPECT_NEAR(s.q,-.1,1e-12);
}

TEST(DiscreteTrajectory, CrossingSeveralKnotsFreezesOldCurveBeforeRebuilding) {
  DiscreteTrajectory t(20*ms);
  for(int i=0;i<4;++i) ASSERT_TRUE(t.push({i*20*ms,.1*i}));
  const auto old=t.segments();
  ASSERT_TRUE(t.push({80*ms,-.2}));
  ASSERT_TRUE(t.push({100*ms,.8}));
  ASSERT_TRUE(t.advanceTo(45*ms));
  EXPECT_EQ(t.beginTime(),40*ms);
  EXPECT_EQ(t.segments().front().c,old[2].c);
}

TEST(DiscreteTrajectory, RejectsBadSamplesAndBoundsFutureQueue) {
  DiscreteTrajectory t(20*ms,1);
  EXPECT_FALSE(t.push({0,std::numeric_limits<double>::quiet_NaN()}));
  ASSERT_TRUE(t.push({0,0}));
  EXPECT_FALSE(t.push({0,1})); EXPECT_FALSE(t.push({40*ms,1}));
  for(int i=1;i<5;++i) ASSERT_TRUE(t.push({i*20*ms,.1*i}));
  EXPECT_FALSE(t.push({100*ms,0}));
  EXPECT_EQ(t.pendingCount(),1U);
  t.reset(); EXPECT_FALSE(t.ready()); ASSERT_TRUE(t.push({0,1}));
}

TEST(AccelerationMpc, ClipsLastIntervalAndAcceptsSingleStep) {
  EXPECT_EQ(AccelerationMpc::timeGrid(0,75*ms,10*ms),
            (std::vector<TimeNs>{0,10*ms,20*ms,30*ms,40*ms,50*ms,60*ms,70*ms,75*ms}));
  EXPECT_EQ(AccelerationMpc::timeGrid(7*ms,75*ms,10*ms).back(),75*ms);
  EXPECT_THROW(AccelerationMpc::timeGrid(0,75*ms,10*ms,7),std::invalid_argument);
  AccelerationMpcConfig c; c.dt2_ns=20*ms; c.time_limit_sec=.1;
  AccelerationMpc m(c);
  auto r=m.solve({0,0,0},{{0,20*ms},{0,.1},{0,0}},0);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
  EXPECT_EQ(r.next.time_ns,20*ms);
}

TEST(AccelerationMpc, ClosedFormOneStepOptimumAndIntegration) {
  AccelerationMpcConfig c; c.dt2_ns=100*ms; c.time_limit_sec=.1;
  c.max_acceleration=100; c.max_velocity=100; c.acceleration_change_weight=0;
  c.tolerance=1e-9;
  AccelerationMpc m(c);
  auto r=m.solve({0,0,0},{{0,100*ms},{0,.1},{0,0}},0);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
  const double bq=.005,bv=.1;
  const double expected=c.position_weight*bq*.1/
    (c.position_weight*bq*bq+c.velocity_weight*bv*bv+c.acceleration_weight);
  EXPECT_NEAR(r.acceleration,expected,1e-7);
  EXPECT_NEAR(r.next.q,.5*r.acceleration*.01,1e-12);
  EXPECT_NEAR(r.next.v,r.acceleration*.1,1e-12);
}

TEST(AccelerationMpc, MissingPreviousAccelerationLeavesFirstStepUnanchored) {
  AccelerationMpcConfig cfg;
  cfg.dt2_ns = 100 * ms;
  cfg.max_acceleration = 100;
  cfg.max_velocity = 100;
  cfg.acceleration_change_weight = 10;
  cfg.time_limit_sec = 0.1;
  cfg.tolerance = 1e-9;
  AccelerationMpc mpc(cfg);
  const PlanningState start{0, 0, 0};
  const ReferenceGrid grid{{0, 100 * ms}, {0, 0.1}, {0, 0}};
  const auto anchored = mpc.solve(start, grid, 0.0);
  const auto unanchored = mpc.solve(start, grid);
  ASSERT_EQ(anchored.status, AccelerationMpcStatus::kSolved);
  ASSERT_EQ(unanchored.status, AccelerationMpcStatus::kSolved);
  const double bq = 0.005, bv = 0.1;
  const auto tracking_cost =
      cfg.position_weight * bq * bq + cfg.velocity_weight * bv * bv +
      cfg.acceleration_weight;
  const auto tracking_linear = cfg.position_weight * bq * grid.q[1];
  EXPECT_NEAR(anchored.acceleration,
              tracking_linear / (tracking_cost + cfg.acceleration_change_weight),
              1e-7);
  EXPECT_NEAR(unanchored.acceleration, tracking_linear / tracking_cost, 1e-7);
}

TEST(AccelerationMpc, LimitsHoldForEveryPredictionAndChangingHorizon) {
  AccelerationMpcConfig c; c.dt2_ns=10*ms; c.max_velocity=.3;
  c.max_acceleration=2; c.time_limit_sec=.1; c.max_iterations=10000;
  AccelerationMpc m(c); PlanningState s{0,0,0}; double previous=0;
  for(int tick=0;tick<100;++tick) {
    ReferenceGrid g; g.time_ns=m.timeGrid(s.time_ns,s.time_ns+(tick%2?75:60)*ms,c.dt2_ns);
    g.q.assign(g.time_ns.size(),tick<50?10:-10); g.v.assign(g.q.size(),0);
    auto r=m.solve(s,g,previous);
    ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved) << tick;
    for(std::size_t i=0;i<r.acceleration_plan.size();++i) {
      EXPECT_LE(std::abs(r.acceleration_plan[i]),c.max_acceleration+1e-12);
      EXPECT_LE(std::abs(r.prediction[i+1].v),c.max_velocity+1e-12);
    }
    EXPECT_NEAR(r.next.q,s.q+s.v*.01+.5*r.acceleration*.0001,1e-12);
    s=r.next; previous=r.acceleration;
  }
}

TEST(AccelerationMpc, InvalidInputAndBrakeWithoutOvershoot) {
  AccelerationMpcConfig c; c.dt2_ns=10*ms;
  AccelerationMpc m(c);
  EXPECT_EQ(m.solve({0,0,0},{{0,5*ms},{0,1},{0,0}},0).status,
            AccelerationMpcStatus::kInvalidInput);
  EXPECT_EQ(m.solve({0,0,0},{{0,10*ms},{0,1},{0}},0).status,
            AccelerationMpcStatus::kInvalidInput);
  PlanningState s{0,0,.7};
  for(int i=0;i<10;++i) {
    auto r=m.brake(s); ASSERT_EQ(r.status,AccelerationMpcStatus::kBraking);
    EXPECT_GE(r.next.v,-1e-15); EXPECT_LE(r.next.v,s.v+1e-15); s=r.next;
  }
  EXPECT_NEAR(s.v,0,1e-12);
}

#include <random>

namespace {
AccelerationMpcConfig protectedConfig() {
  AccelerationMpcConfig c; c.dt2_ns=20*ms; c.max_velocity=9;
  c.max_acceleration=90; c.position_weight=3000; c.velocity_weight=20;
  c.acceleration_weight=.03; c.acceleration_change_weight=.03;
  c.stopping_distance_enabled=true; c.time_limit_sec=.1; c.max_iterations=10000;
  return c;
}
void checkIssuedInterval(const PlanningState& s, const AccelerationMpcResult& r,
                         PositionBounds bounds, double h=.02) {
  for (int k=0;k<=100;++k) {
    const double t=h*k/100;
    const double q=s.q+s.v*t+.5*r.acceleration*t*t;
    EXPECT_GE(q,bounds.lower-2e-9);
    EXPECT_LE(q,bounds.upper+2e-9);
  }
  EXPECT_NEAR(r.next.q,s.q+s.v*h+.5*r.acceleration*h*h,1e-12);
  EXPECT_NEAR(r.next.v,s.v+r.acceleration*h,1e-12);
}
}



TEST(AccelerationMpcStopping, FeasibleIntervalIsBoundedAndMirrorsBothArms) {
  for (double sign : {1.,-1.}) {
    auto c=protectedConfig();AccelerationMpc m(c);
    PlanningState s{0,sign*.99,sign*1.};
    PositionBounds b=sign>0 ? PositionBounds{0,1} : PositionBounds{-1,0};
    ReferenceGrid g{{0,20*ms,30*ms},{sign,sign*100,sign*100},{0,sign*9,sign*9},b};
    auto r=m.solve(s,g,0);
    ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
    checkIssuedInterval(s,r,b);
    EXPECT_NEAR(r.next.q,sign,2e-9);
    EXPECT_NEAR(r.next.v,0,2e-7);
    // Future tentative states are not subject to extra hard position rows.
    EXPECT_GT(sign*r.prediction.back().q,1.+1e-6);
  }
}

TEST(AccelerationMpcStopping, RejectsStateThatFitsShortHorizonButCannotStop) {
  auto c=protectedConfig();AccelerationMpc m(c);
  // The first 30ms fit below 1, but even maximum braking cannot stop before 1.
  // The stopping guard rejects this immediately, before OSQP is called.
  PlanningState s{0,.8,6.5};PositionBounds b{0,1};
  ReferenceGrid g{{0,20*ms,30*ms},{1,1,1},{0,0,0},b};
  auto r=m.solve(s,g,0);
  EXPECT_EQ(r.status,AccelerationMpcStatus::kSolverFailure);
  EXPECT_TRUE(r.boundary_infeasible);EXPECT_EQ(r.iterations,0);
  r=m.brake(s,b);
  EXPECT_TRUE(r.boundary_infeasible);EXPECT_DOUBLE_EQ(r.acceleration,-90);
  EXPECT_NEAR(r.next.q,.8+6.5*.02-.5*90*.02*.02,1e-12);
}

TEST(AccelerationMpcStopping, RecordedApproachBrakesBeforeOvershootBothArms) {
  for(double sign:{1.,-1.}) {
    auto c=protectedConfig();AccelerationMpc m(c);
    PlanningState s{0,sign*.7624747327,sign*-7.9549444802};
    PositionBounds b=sign>0?PositionBounds{.3705465794,1.8}:PositionBounds{-1.8,-.3705465794};
    double previous=sign*22.0401;
    for(int k=0;k<250;++k) {
      ReferenceGrid g{{s.time_ns,s.time_ns+20*ms,s.time_ns+30*ms},
                      {sign*.3705465794,sign*.3705465794,sign*.3705465794},{0,0,0},b};
      auto r=m.solve(s,g,previous);
      ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved) << k;
      ASSERT_FALSE(r.boundary_infeasible);checkIssuedInterval(s,r,b);
      s=r.next;previous=r.acceleration;
    }
    EXPECT_NEAR(s.q,sign*.3705465794,2e-4);EXPECT_NEAR(s.v,0,2e-3);
  }
}

TEST(AccelerationMpcStopping, RandomFeasibleInputsRespectIssuedInterval) {
  auto c=protectedConfig();AccelerationMpc m(c);PositionBounds b{0,1};
  std::mt19937 rng(19);
  std::uniform_real_distribution<double> target(-2,3),velocity(-15,15),position(.1,.9);
  int solved=0;
  for(int tick=0;tick<600;++tick) {
    PlanningState s{0,position(rng),0};
    ReferenceGrid g{{0,20*ms,30*ms},
                    {target(rng),target(rng),target(rng)},
                    {velocity(rng),velocity(rng),velocity(rng)},b};
    auto r=tick%7==0 ? m.brake(s,b) : m.solve(s,g,0);
    if(r.status==AccelerationMpcStatus::kSolved)++solved;
    if(r.status!=AccelerationMpcStatus::kSolved && r.status!=AccelerationMpcStatus::kBraking)
      r=m.brake(s,b);
    ASSERT_FALSE(r.boundary_infeasible);checkIssuedInterval(s,r,b);
    ASSERT_LE(std::abs(r.acceleration),90+1e-12);
  }
  EXPECT_GT(solved,400);
}

TEST(AccelerationMpcStopping, RejectsBadBoundsAndReportsImpossibleRetarget) {
  auto c=protectedConfig();AccelerationMpc m(c);
  ReferenceGrid g{{0,20*ms,30*ms},{0,0,0},{0,0,0}};
  EXPECT_EQ(m.solve({0,.5,0},g,0).status,AccelerationMpcStatus::kInvalidInput);
  g.position_bounds=PositionBounds{1,0};
  EXPECT_EQ(m.solve({0,.5,0},g,0).status,AccelerationMpcStatus::kInvalidInput);
  g.position_bounds=PositionBounds{0,.51};
  const PlanningState s{0,.5,5};auto r=m.solve(s,g,0);
  EXPECT_TRUE(r.boundary_infeasible);
  r=m.brake(s,g.position_bounds);EXPECT_TRUE(r.boundary_infeasible);
  EXPECT_DOUBLE_EQ(r.acceleration,-90);EXPECT_GT(r.next.q,.51);
  EXPECT_NEAR(r.next.q,.5+5*.02-.5*90*.02*.02,1e-12);
}

TEST(AccelerationMpc, FineGridTracksAllThreePointsAndPublishesTwentyMsEndpoint) {
  auto grid=AccelerationMpc::predictionTimeGrid(0,30*ms,10*ms,20*ms);
  ASSERT_EQ(grid,(std::vector<TimeNs>{0,10*ms,20*ms,30*ms}));
  AccelerationMpcConfig c; c.dt2_ns=20*ms;c.time_limit_sec=.1;c.tolerance=1e-9;
  c.max_acceleration=100;c.max_velocity=100;c.position_weight=3000;
  c.velocity_weight=20;c.acceleration_weight=.001;c.acceleration_change_weight=.03;
  AccelerationMpc solver(c);
  const double targets[]={.01,.02,-.01};
  ReferenceGrid ref{grid,{0,targets[0],targets[1],targets[2]},{0,0,0,0}};
  const auto r=solver.solve({0,0,0},ref,0);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
  ASSERT_EQ(r.prediction.size(),4U);ASSERT_EQ(r.acceleration_plan.size(),3U);
  EXPECT_DOUBLE_EQ(r.acceleration_plan[0],r.acceleration_plan[1]);
  EXPECT_EQ(r.next.time_ns,20*ms);
  EXPECT_DOUBLE_EQ(r.next.q,r.prediction[2].q);
  EXPECT_NEAR(r.next.q,.0002*r.acceleration,1e-12);
  EXPECT_NEAR(r.next.v,.02*r.acceleration,1e-12);
  // Independent two-variable analytic solution: the issued acceleration u
  // acts for 20 ms; the future acceleration w acts for the last 10 ms.
  // Each of the three future states has unit tracking weight.
  const double q_u[]={.00005,.0002,.0004},q_w[]={0,0,.00005};
  const double v_u[]={.01,.02,.02},v_w[]={0,0,.01};
  double h00=c.acceleration_weight+2*c.acceleration_change_weight;
  double h11=.5*c.acceleration_weight+c.acceleration_change_weight;
  double h01=-c.acceleration_change_weight,b0=0,b1=0;
  for(int k=0;k<3;++k){
    h00+=(c.position_weight*q_u[k]*q_u[k]+c.velocity_weight*v_u[k]*v_u[k]);
    h11+=(c.position_weight*q_w[k]*q_w[k]+c.velocity_weight*v_w[k]*v_w[k]);
    h01+=(c.position_weight*q_u[k]*q_w[k]+c.velocity_weight*v_u[k]*v_w[k]);
    b0+=c.position_weight*q_u[k]*targets[k];
    b1+=c.position_weight*q_w[k]*targets[k];
  }
  const double det=h00*h11-h01*h01;
  EXPECT_NEAR(r.acceleration,(b0*h11-b1*h01)/det,1e-6);
  EXPECT_NEAR(r.acceleration_plan[2],(b1*h00-b0*h01)/det,1e-6);
  ref.q[1]+=.1; // Only the 10 ms target changes; it must affect the command.
  const auto changed=solver.solve({0,0,0},ref,0);
  ASSERT_EQ(changed.status,AccelerationMpcStatus::kSolved);
  EXPECT_GT(changed.acceleration,r.acceleration+.01);
}

TEST(AccelerationMpc, MixedPeriodsIncludeIkKnotsAndControlBoundaries) {
  EXPECT_EQ(AccelerationMpc::predictionTimeGrid(0,30*ms,10*ms,15*ms),
            (std::vector<TimeNs>{0,10*ms,15*ms,20*ms,30*ms}));
  EXPECT_EQ(AccelerationMpc::predictionTimeGrid(10*ms,75*ms,25*ms,20*ms),
            (std::vector<TimeNs>{10*ms,25*ms,30*ms,50*ms,70*ms,75*ms}));
  EXPECT_THROW(AccelerationMpc::predictionTimeGrid(0,30*ms,10*ms,20*ms,2),std::invalid_argument);
  AccelerationMpcConfig c;c.dt2_ns=15*ms;c.time_limit_sec=.1;
  AccelerationMpc solver(c);ReferenceGrid ref;
  ref.time_ns=solver.predictionTimeGrid(0,30*ms,10*ms,15*ms);
  ref.q.assign(ref.time_ns.size(),.1);ref.v.assign(ref.q.size(),0);
  const auto r=solver.solve({0,0,0},ref,0);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
  EXPECT_EQ(r.next.time_ns,15*ms);
  EXPECT_DOUBLE_EQ(r.acceleration_plan[0],r.acceleration_plan[1]);
  EXPECT_DOUBLE_EQ(r.acceleration_plan[2],r.acceleration_plan[3]);
  // A reference interval crossing the actual actuator update is invalid.
  EXPECT_EQ(solver.solve({0,0,0},{{0,10*ms,20*ms,30*ms},{0,0,0,0},{0,0,0,0}},0).status,
            AccelerationMpcStatus::kInvalidInput);
}

TEST(AccelerationMpcStopping, FineGridGuardCoversFullPublishIntervalAndCacheResize) {
  auto c=protectedConfig();AccelerationMpc solver(c);
  for(int step=0;step<8;++step){
    ReferenceGrid ref;
    // Same number of variables but different number of equality rows.
    ref.time_ns=step%2 ? std::vector<TimeNs>{0,20*ms,40*ms,60*ms}
                       : std::vector<TimeNs>{0,10*ms,20*ms,30*ms};
    ref.q.assign(4,100);ref.v.assign(4,9);ref.position_bounds=PositionBounds{0,1};
    PlanningState start{0,.99,1.};const auto r=solver.solve(start,ref,0);
    ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
    EXPECT_EQ(r.next.time_ns,20*ms);checkIssuedInterval(start,r,*ref.position_bounds);
    if(step%2==0) EXPECT_DOUBLE_EQ(r.acceleration_plan[0],r.acceleration_plan[1]);
  }
}

TEST(TimestampTrajectory, UsesRealDurationsAndInterpolatesUniformQueryGrid) {
  DiscreteTrajectory t(10*ms, 16, true);
  for (const auto time : {0LL, 12000000LL, 25000000LL, 37000000LL, 51000000LL})
    ASSERT_TRUE(t.push({time, .7*time*1e-9}));
  for (TimeNs time=0;time<=50*ms;time+=ms) {
    ReferenceSample s;
    ASSERT_TRUE(t.sample(time,s));
    EXPECT_NEAR(s.q,.7*time*1e-9,1e-12);
    EXPECT_NEAR(s.v,.7,1e-12);
  }
  for (std::size_t i=1;i<t.segments().size();++i) {
    const auto& a=t.segments()[i-1];const auto& b=t.segments()[i];
    EXPECT_NEAR(a.sample(a.end_ns).q,b.sample(b.begin_ns).q,1e-12);
    EXPECT_NEAR(a.sample(a.end_ns).v,b.sample(b.begin_ns).v,1e-12);
  }
  ReferenceSample s;EXPECT_FALSE(t.sample(52*ms,s));
  EXPECT_FALSE(t.push({51*ms,2}));EXPECT_FALSE(t.push({50*ms,2}));
}

TEST(TimestampTrajectory, FreezesEntireCommittedIntervalAcrossMultipleRealSegments) {
  DiscreteTrajectory t(10*ms,16,true);
  for(int i=0;i<4;++i)ASSERT_TRUE(t.push({i*12500000LL,.1*i}));
  ASSERT_TRUE(t.freezeThrough(20*ms));
  const auto before=t.segments();
  ASSERT_TRUE(t.push({50*ms,-.5}));
  EXPECT_EQ(t.segments()[0].c,before[0].c);
  EXPECT_EQ(t.segments()[1].c,before[1].c);
  EXPECT_NE(t.segments()[2].c,before[2].c);
  ASSERT_TRUE(t.advanceTo(20*ms));
  EXPECT_EQ(t.segments()[0].c,before[1].c);
  ASSERT_TRUE(t.freezeThrough(40*ms));
  const auto committed=t.segments();
  ASSERT_TRUE(t.push({63*ms,.9}));
  for(size_t i=0;i<committed.size();++i)
    if(committed[i].begin_ns<40*ms)EXPECT_EQ(t.segments()[i].c,committed[i].c);
}

TEST(TimestampTrajectory, BoundsRealLookaheadAndReclaimsHistory) {
  DiscreteTrajectory t(10*ms,2,true);
  for(int i=0;i<6;++i)ASSERT_TRUE(t.push({i*12*ms,.1*i}));
  EXPECT_FALSE(t.push({72*ms,1}));
  ASSERT_TRUE(t.advanceTo(36*ms));
  ASSERT_TRUE(t.push({72*ms,1}));
  t.reset();EXPECT_FALSE(t.ready());ASSERT_TRUE(t.push({0,0}));
}


TEST(AccelerationMpc, SixtyMsFineGridHoldsAllThreeControlBlocks) {
  AccelerationMpcConfig c;c.dt2_ns=20*ms;c.max_horizon_steps=6;c.time_limit_sec=.1;
  AccelerationMpc solver(c);
  ReferenceGrid ref;
  ref.time_ns=AccelerationMpc::predictionTimeGrid(0,60*ms,10*ms,20*ms,6);
  EXPECT_EQ(ref.time_ns,(std::vector<TimeNs>{0,10*ms,20*ms,30*ms,40*ms,50*ms,60*ms}));
  ref.q.assign(7,.05);ref.v.assign(7,.1);
  const auto r=solver.solve({0,0,0},ref,0);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
  ASSERT_EQ(r.prediction.size(),7U);ASSERT_EQ(r.acceleration_plan.size(),6U);
  for(int k=0;k<6;k+=2)EXPECT_DOUBLE_EQ(r.acceleration_plan[k],r.acceleration_plan[k+1]);
  EXPECT_EQ(r.next.time_ns,20*ms);
  EXPECT_DOUBLE_EQ(r.next.q,r.prediction[2].q);
  EXPECT_DOUBLE_EQ(r.next.v,r.prediction[2].v);
  EXPECT_NEAR(r.next.q,.0002*r.acceleration,1e-12);
  EXPECT_NEAR(r.next.v,.02*r.acceleration,1e-12);
  ref.q[6]=.5;
  const auto changed=solver.solve({0,0,0},ref,0);
  ASSERT_EQ(changed.status,AccelerationMpcStatus::kSolved);
  EXPECT_GT(std::abs(changed.acceleration-r.acceleration),1e-4);
}

TEST(AccelerationMpc, IndependentGridIncludesControlBoundariesAndPartialTail) {
  EXPECT_EQ(AccelerationMpc::predictionTimeGrid(0,65*ms,15*ms,20*ms,7),
      (std::vector<TimeNs>{0,15*ms,20*ms,30*ms,40*ms,45*ms,60*ms,65*ms}));
  EXPECT_THROW(AccelerationMpc::predictionTimeGrid(0,60*ms,10*ms,20*ms,5),std::invalid_argument);
}

TEST(AccelerationMpc, ActualFirstBlockKeepsNominalFutureBlocksAndControlEquality) {
  AccelerationMpcConfig c;c.dt2_ns=20*ms;c.time_limit_sec=.1;
  AccelerationMpc solver(c);
  for (TimeNs first : {18*ms,25*ms,45*ms}) {
    ReferenceGrid ref;
    ref.first_control_period_ns=first;
    ref.time_ns={0,first/2,first,first+10*ms,first+20*ms};
    ref.q.assign(5,.1);ref.v.assign(5,.2);
    PlanningState start{0,0,.1};
    const auto r=solver.solve(start,ref,0);
    ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
    EXPECT_EQ(r.next.time_ns,first);
    ASSERT_EQ(r.acceleration_plan.size(),4U);
    EXPECT_DOUBLE_EQ(r.acceleration_plan[0],r.acceleration_plan[1]);
    EXPECT_DOUBLE_EQ(r.acceleration_plan[2],r.acceleration_plan[3]);
    const double dt=first*1e-9;
    EXPECT_NEAR(r.next.q,start.q+start.v*dt+.5*r.acceleration*dt*dt,1e-12);
    EXPECT_NEAR(r.next.v,start.v+r.acceleration*dt,1e-12);
  }
}

TEST(AccelerationMpc, VariableFirstBlockRejectsMissingBoundaryAndUsesActualBrakingTime) {
  AccelerationMpcConfig c;c.dt2_ns=20*ms;c.max_acceleration=2;c.time_limit_sec=.1;
  AccelerationMpc solver(c);
  ReferenceGrid ref;ref.first_control_period_ns=25*ms;
  ref.time_ns={0,20*ms,40*ms};ref.q={0,.1,.2};ref.v={0,0,0};
  EXPECT_EQ(solver.solve({0,0,0},ref,0).status,AccelerationMpcStatus::kInvalidInput);
  ref.first_control_period_ns=0;
  EXPECT_EQ(solver.solve({0,0,0},ref,0).status,AccelerationMpcStatus::kInvalidInput);
  const auto r=solver.brake({0,0,1},std::nullopt,45*ms);
  ASSERT_EQ(r.status,AccelerationMpcStatus::kBraking);
  EXPECT_EQ(r.next.time_ns,45*ms);EXPECT_NEAR(r.next.v,.91,1e-12);
  EXPECT_NEAR(r.next.q,.045-.5*2*.045*.045,1e-12);
}

TEST(AccelerationMpc, VariableFirstBlockPreservesStoppingFeasibility) {
  AccelerationMpcConfig c;c.dt2_ns=20*ms;c.time_limit_sec=.1;
  c.max_acceleration=2;c.max_velocity=2;c.stopping_distance_enabled=true;
  AccelerationMpc solver(c);
  for (TimeNs first : {18*ms,25*ms,45*ms}) {
    ReferenceGrid ref;ref.first_control_period_ns=first;
    ref.time_ns={0,first,first+20*ms,first+40*ms};
    ref.q.assign(4,2);ref.v.assign(4,1);
    ref.position_bounds=PositionBounds{-1,1};
    const auto r=solver.solve({0,.95,.3},ref,0);
    ASSERT_EQ(r.status,AccelerationMpcStatus::kSolved);
    ASSERT_FALSE(r.boundary_infeasible);
    auto state=r.next;
    for (int i=0;i<60 && std::abs(state.v)>1e-9;++i) {
      EXPECT_LE(state.q,1.+1e-8);EXPECT_GE(state.q,-1.-1e-8);
      const auto stop=solver.brake(state,ref.position_bounds);
      ASSERT_FALSE(stop.boundary_infeasible);state=stop.next;
    }
    EXPECT_NEAR(state.v,0,1e-9);EXPECT_LE(state.q,1.+1e-8);
  }
}

TEST(AccelerationMpcDiagnostics, DistinguishesInputAndGridFailuresWithoutOsqp) {
  AccelerationMpcConfig config;
  config.time_limit_sec = .1;
  AccelerationMpc solver(config);
  const PlanningState start{0, 0, 0};
  const ReferenceGrid reference{{0, 20*ms}, {0, .1}, {0, 0}};
  auto check = [](const AccelerationMpcResult& result, const char* reason) {
    EXPECT_EQ(result.status, AccelerationMpcStatus::kInvalidInput);
    EXPECT_STREQ(result.diagnostics.failure_reason, reason);
    EXPECT_STREQ(result.diagnostics.api_stage, "not_called");
    EXPECT_FALSE(result.diagnostics.solve_called);
    EXPECT_FALSE(result.diagnostics.info_available);
    EXPECT_EQ(result.diagnostics.status_val, -1);
    EXPECT_EQ(result.diagnostics.api_return_code, -1);
  };
  check(solver.solve({0, NAN, 0}, reference, 0), "invalid_start_state");
  check(solver.solve(start, reference, NAN), "nonfinite_previous_acceleration");
  auto bad = reference;
  bad.v.pop_back();
  check(solver.solve(start, bad, 0), "reference_velocity_size");
  bad = reference;
  bad.time_ns = {0, 10*ms};
  check(solver.solve(start, bad, 0), "missing_first_control_endpoint");
  bad.time_ns = {0, 30*ms};
  check(solver.solve(start, bad, 0), "reference_crosses_control_boundary");
  bad = reference;
  bad.time_ns[1] = 0;
  check(solver.solve(start, bad, 0), "reference_time_not_increasing");
  bad = reference;
  bad.q.back() = NAN;
  check(solver.solve(start, bad, 0), "nonfinite_reference_position");
  // A rejected call after a real solve must not report stale solved status.
  ASSERT_EQ(solver.solve(start, reference, 0).status, AccelerationMpcStatus::kSolved);
  check(solver.solve(start, bad, 0), "nonfinite_reference_position");
}

TEST(AccelerationMpcDiagnostics, CapturesSuccessForSetupAndWorkspaceReuse) {
  AccelerationMpcConfig config;
  config.time_limit_sec = .1;
  AccelerationMpc solver(config);
  for (int tick = 0; tick < 2; ++tick) {
    const auto result = solver.solve({0, 0, 0}, {{0, 20*ms}, {0, .1}, {0, 0}}, 0);
    ASSERT_EQ(result.status, AccelerationMpcStatus::kSolved);
    const auto& info = result.diagnostics;
    EXPECT_STREQ(info.failure_reason, "none");
    EXPECT_STREQ(info.api_stage, "solve");
    EXPECT_EQ(info.api_return_code, 0);
    EXPECT_TRUE(info.solve_called);
    EXPECT_TRUE(info.info_available);
    EXPECT_EQ(info.status_val, OSQP_SOLVED);
    EXPECT_EQ(info.iterations, result.iterations);
    EXPECT_GT(info.iterations, 0);
    EXPECT_GE(info.setup_time_sec, 0);
    EXPECT_GE(info.update_time_sec, 0);
    EXPECT_GE(info.solve_time_sec, 0);
    EXPECT_GE(info.run_time_sec, 0);
    EXPECT_GE(info.primal_residual, 0);
    EXPECT_GE(info.dual_residual, 0);
    EXPECT_DOUBLE_EQ(info.solve_wall_time_sec, result.solve_time_sec);
    EXPECT_NEAR(result.next.q, .0002*result.acceleration, 1e-12);
    EXPECT_NEAR(result.next.v, .02*result.acceleration, 1e-12);
  }
}

TEST(AccelerationMpcDiagnostics, IterationLimitSnapshotSurvivesIndependentBrake) {
  AccelerationMpcConfig config;
  config.time_limit_sec = .1;
  config.max_iterations = 1;
  config.tolerance = 1e-12;
  AccelerationMpc solver(config);
  const PlanningState start{0, 0, .3};
  const auto failure = solver.solve(start, {{0, 20*ms}, {0, 10}, {0, 0}}, 0);
  ASSERT_EQ(failure.status, AccelerationMpcStatus::kSolverFailure);
  EXPECT_STREQ(failure.diagnostics.failure_reason, "osqp_status_not_solved");
  EXPECT_EQ(failure.diagnostics.status_val, OSQP_MAX_ITER_REACHED);
  EXPECT_EQ(failure.diagnostics.iterations, 1);
  EXPECT_EQ(failure.diagnostics.api_return_code, 0);
  EXPECT_TRUE(failure.diagnostics.solve_called);
  const auto brake = solver.brake(start);
  ASSERT_EQ(brake.status, AccelerationMpcStatus::kBraking);
  EXPECT_FALSE(brake.diagnostics.solve_called);
  EXPECT_EQ(brake.diagnostics.status_val, -1);
  EXPECT_EQ(failure.diagnostics.status_val, OSQP_MAX_ITER_REACHED);
  EXPECT_NEAR(brake.next.v, 0, 1e-12);
  EXPECT_NEAR(brake.next.q, .5*start.v*.02, 1e-12);
}

TEST(AccelerationMpcDiagnostics, DistinguishesBrakeValidationAndBoundaryFailure) {
  AccelerationMpc solver(AccelerationMpcConfig{});
  const auto invalid_period = solver.brake({0, 0, 0}, std::nullopt, 0);
  EXPECT_EQ(invalid_period.status, AccelerationMpcStatus::kInvalidInput);
  EXPECT_STREQ(invalid_period.diagnostics.failure_reason, "brake_invalid_first_control_period");
  EXPECT_STREQ(solver.brake({0, NAN, 0}).diagnostics.failure_reason, "brake_invalid_start_state");
  EXPECT_STREQ(solver.brake({0, 0, 4}).diagnostics.failure_reason, "brake_start_velocity_out_of_bounds");
  EXPECT_STREQ(solver.brake({std::numeric_limits<TimeNs>::max(), 0, 0}).diagnostics.failure_reason,
               "brake_endpoint_time_overflow");
  auto config = protectedConfig();
  AccelerationMpc protected_solver(config);
  EXPECT_STREQ(protected_solver.brake({0, .5, 0}).diagnostics.failure_reason,
               "brake_missing_position_bounds");
  const auto result = protected_solver.brake({0, .5, 5}, PositionBounds{0, .51});
  EXPECT_EQ(result.status, AccelerationMpcStatus::kBraking);
  EXPECT_TRUE(result.boundary_infeasible);
  EXPECT_STREQ(result.diagnostics.failure_reason, "brake_stopping_boundary_infeasible");
  EXPECT_DOUBLE_EQ(result.acceleration, -90);
}

TEST(AccelerationMpcDiagnostics, NamesOriginalOsqpStatusWithoutWorkspace) {
  EXPECT_STREQ(accelerationMpcOsqpStatusName(-1), "not_available");
  EXPECT_STREQ(accelerationMpcOsqpStatusName(OSQP_SOLVED), "OSQP_SOLVED");
  EXPECT_STREQ(accelerationMpcOsqpStatusName(OSQP_SOLVED_INACCURATE),
               "OSQP_SOLVED_INACCURATE");
  EXPECT_STREQ(accelerationMpcOsqpStatusName(OSQP_MAX_ITER_REACHED),
               "OSQP_MAX_ITER_REACHED");
  EXPECT_STREQ(accelerationMpcOsqpStatusName(OSQP_TIME_LIMIT_REACHED),
               "OSQP_TIME_LIMIT_REACHED");
  EXPECT_STREQ(accelerationMpcOsqpStatusName(987654), "unknown");
}
