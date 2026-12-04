#include "wb_jerk_mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include "joint_feedback_policy.h"
#include "mpc_base/mpc_solver.h"

namespace {
int baseIndex(const std::string& n) {
    if (n == "base_x_joint") return 0;
    if (n == "base_y_joint") return 1;
    if (n == "base_yaw_joint") return 2;
    return -1;
}
bool gripper(const std::string& n) {
    return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), n) !=
           kGripperJointNames.end();
}
double limited(double v, double bound) {
    return std::clamp(v, -bound, bound);
}
int64_t trajectoryPointNanoseconds(const trajectory_msgs::msg::JointTrajectoryPoint& point) {
    return static_cast<int64_t>(point.time_from_start.sec)*1000000000LL+
           static_cast<int64_t>(point.time_from_start.nanosec);
}
// Remove redundant halfspaces once at configuration. This changes neither
// the domain nor the objective. Verify the reduced polytope's vertices against
// ALL original halfspaces before accepting it; otherwise retain the full set.
void reduceBrakingFacets(std::vector<JointBrakingModel::Facet>& facets,
        double qmin,double qmax,double vmax,double amax) {
    const bool bounded=qmax-qmin<1e5;
    const int dimension=bounded ? 3 : 2;
    const Eigen::Vector3d origin(bounded ? 0.5*(qmin+qmax) : 0,0,0);
    const Eigen::Vector3d scale(bounded ? 0.5*(qmax-qmin) : 1,vmax,amax);
    std::vector<Eigen::Vector3d> planes;
    for (const auto& f:facets) for (int sign:{-1,1}) {
        const double radius=sign>0 ? f.upper-f.coefficients.dot(origin)
                                  : f.coefficients.dot(origin)-f.lower;
        if (!(radius>1e-12)) return;
        const Eigen::Vector3d c=sign*f.coefficients.cwiseProduct(scale)/radius;
        bool duplicate=false;
        for (const auto& old:planes) duplicate|=(old-c).norm()<1e-10;
        if (!duplicate) planes.push_back(c);
    }
    const auto vertices=[dimension](const std::vector<Eigen::Vector3d>& rows) {
        std::vector<Eigen::Vector3d> result;
        for (size_t i=0;i<rows.size();++i) for (size_t j=i+1;j<rows.size();++j) {
            const size_t begin=dimension==3 ? j+1 : rows.size();
            const size_t end=dimension==3 ? rows.size() : rows.size()+1;
            for (size_t k=begin;k<end;++k) {
                Eigen::Vector3d x;
                if (dimension==3) {
                    const double det=rows[i].dot(rows[j].cross(rows[k]));
                    if (std::abs(det)<1e-12) continue;
                    x=(rows[j].cross(rows[k])+rows[k].cross(rows[i])+rows[i].cross(rows[j]))/det;
                } else {
                    const double det=rows[i](1)*rows[j](2)-rows[i](2)*rows[j](1);
                    if (std::abs(det)<1e-12) continue;
                    x<<0,(rows[j](2)-rows[i](2))/det,(rows[i](1)-rows[j](1))/det;
                }
                bool feasible=true;
                for (const auto& row:rows) if (row.dot(x)>1+1e-9) {feasible=false;break;}
                if (feasible) result.push_back(x);
            }
        }
        return result;
    };
    const auto corners=vertices(planes);
    if (corners.size()<static_cast<size_t>(dimension+1)) return;
    std::vector<Eigen::Vector3d> essential;
    for (const auto& plane:planes) {
        Eigen::Vector3d anchor=Eigen::Vector3d::Zero(),direction=anchor;
        int rank=0;
        for (const auto& x:corners) {
            if (std::abs(plane.dot(x)-1)>1e-8) continue;
            if (!rank) {anchor=x;rank=1;}
            else if (rank==1 && (x-anchor).norm()>1e-8) {
                direction=x-anchor;rank=2;if (dimension==2) break;
            } else if (rank==2 && direction.cross(x-anchor).norm()>1e-10) {rank=3;break;}
        }
        if (rank>=dimension) essential.push_back(plane);
    }
    if (essential.size()<static_cast<size_t>(dimension+1)) return;
    // Vertex checks alone cannot detect an unbounded recession cone.
    // Test its possible extreme rays before accepting the reduced domain.
    const auto ray=[&essential](const Eigen::Vector3d& d) {
        if (d.norm()<1e-12) return false;
        const auto unit=d.normalized();
        for (const auto& row:essential) if (row.dot(unit)>1e-10) return false;
        return true;
    };
    for (int axis=bounded ? 0 : 1;axis<3;++axis) {
        const Eigen::Vector3d d=Eigen::Vector3d::Unit(axis);
        if (ray(d) || ray(-d)) return;
    }
    for (size_t i=0;i<essential.size();++i) {
        if (!bounded) {
            const Eigen::Vector3d d(0,-essential[i](2),essential[i](1));
            if (ray(d) || ray(-d)) return;
        } else for (size_t j=i+1;j<essential.size();++j) {
            const Eigen::Vector3d d=essential[i].cross(essential[j]);
            if (ray(d) || ray(-d)) return;
        }
    }
    const auto reduced=vertices(essential);
    if (reduced.size()<static_cast<size_t>(dimension+1)) return;
    for (const auto& x:reduced) for (const auto& row:planes)
        if (row.dot(x)>1+1e-8) return;
    std::vector<JointBrakingModel::Facet> kept;
    for (const auto& plane:essential) {
        const Eigen::Vector3d c=plane.cwiseQuotient(scale);
        const double center=c.dot(origin);
        // Pair opposite facets, but retain asymmetric position bounds.
        bool paired=false;
        for (auto& f:kept) if ((f.coefficients+c).norm()<1e-9) {
            f.lower=-1-center;paired=true;break;
        }
        if (!paired) kept.push_back({c,-1e30,1+center});
    }
    facets=std::move(kept);
}
} // namespace

WbJerkMpc::WbJerkMpc(rclcpp::Node& node, const WbParams& wb, MonotonicNow monotonic_now)
    : wb_(wb), logger_(node.get_logger().get_child("wb_jerk_mpc")),
      clock_(node.get_clock()), monotonic_now_(monotonic_now ? std::move(monotonic_now) : [] {
          return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      }), direct_smoother_(wb.direct_cmd_vel_smoothing) {
    const auto param = [&node](const char* name, double fallback) {
        return node.declare_parameter<double>(std::string("whole_body_mpc.jerk_mpc.") + name,
                                              fallback);
    };
    q_weight_ = param("position_weight", q_weight_);
    v_weight_ = param("velocity_weight", v_weight_);
    a_weight_ = 0.0; // WB tracks q/v only; a is an execution state with hard bounds
    jerk_weight_ = param("jerk_weight", jerk_weight_);
    terminal_weight_ = param("terminal_position_weight", terminal_weight_);
    jerk_limit_ = param("max_jerk", jerk_limit_);
    reference_extension_sec_ = param("reference_extension_sec", reference_extension_sec_);
    reference_old_plan_grace_sec_ = param("reference_old_plan_grace_sec", reference_old_plan_grace_sec_);
    max_feedback_age_sec_ = param("safety_max_feedback_age_sec", max_feedback_age_sec_);
    safety_assumed_delay_sec_ = param("safety_assumed_delay_sec", safety_assumed_delay_sec_);
    max_solve_age_sec_ = param("max_solve_age_sec", max_solve_age_sec_);
    solve_time_limit_sec_ = param("solve_time_limit_sec", solve_time_limit_sec_);
    max_publish_gap_sec_ = param("max_publish_gap_sec", max_publish_gap_sec_);
    if (!std::isfinite(q_weight_) || q_weight_ <= 0.0 ||
        !std::isfinite(v_weight_) || v_weight_ < 0.0 ||
        !std::isfinite(a_weight_) || a_weight_ < 0.0 ||
        !std::isfinite(jerk_weight_) || jerk_weight_ <= 0.0 ||
        !std::isfinite(terminal_weight_) || terminal_weight_ < 0.0 ||
        !std::isfinite(jerk_limit_))
        throw std::invalid_argument("invalid WB jerk weights");
    if (!(std::isfinite(jerk_limit_) && jerk_limit_ > 0.0) ||
        !(std::isfinite(max_feedback_age_sec_) && max_feedback_age_sec_ > 0.0) ||
        !(std::isfinite(safety_assumed_delay_sec_) && safety_assumed_delay_sec_ >= 0.0) ||
        !(std::isfinite(max_solve_age_sec_) && max_solve_age_sec_ > kDt) ||
        !(std::isfinite(solve_time_limit_sec_) && solve_time_limit_sec_ > 0.0 &&
          solve_time_limit_sec_ + kDt + 0.003 < max_solve_age_sec_) ||
        !(std::isfinite(max_publish_gap_sec_) && max_publish_gap_sec_ > kDt) ||
        !(std::isfinite(reference_extension_sec_) && reference_extension_sec_ >= kDt) ||
        !(std::isfinite(reference_old_plan_grace_sec_) && reference_old_plan_grace_sec_ >= 0.0))
        throw std::invalid_argument("invalid new WB safety/jerk limit");
    // A committed sequence must reach its certified terminal state before
    // falling back. A rolling reference may replace its target, never shorten
    // that safe continuation (the sequence itself lasts at most N*dt).
    reference_old_plan_grace_sec_=std::max(reference_old_plan_grace_sec_,kHorizon*kDt);
    for (const auto& item:wb_.body_joint_limit_map) {
        if (gripper(item.first)) continue;
        const auto& l=item.second;
        braking_models_.emplace(item.first,JointBrakingModel(kDt,l.q_min,l.q_max,
            l.dq_max,l.ddq_max,jerk_limit_));
    }
    if (wb_.max_accel_x>0) braking_models_.emplace("base_x_joint",JointBrakingModel(kDt,-1e6,1e6,
        wb_.vx_limit,wb_.max_accel_x,jerk_limit_));
    if (wb_.max_accel_y>0) braking_models_.emplace("base_y_joint",JointBrakingModel(kDt,-1e6,1e6,
        wb_.vy_limit,wb_.max_accel_y,jerk_limit_));
    if (wb_.max_domega>0) braking_models_.emplace("base_yaw_joint",JointBrakingModel(kDt,-1e6,1e6,
        wb_.omega_z_limit,wb_.max_domega,jerk_limit_));

}
WbJerkMpc::~WbJerkMpc() {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_stop_ = true;
        worker_pending_ = false;
    }
    worker_ready_.notify_all();
    candidate_consumed_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void WbJerkMpc::requestSolve(const FeedbackSnapshot& feedback) {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    if (worker_stop_) return;
    worker_feedback_ = feedback;
    worker_pending_ = true;
    if (!worker_.joinable()) worker_ = std::thread([this] {
        for (;;) {
            FeedbackSnapshot feedback;
            {
                std::unique_lock<std::mutex> lock(worker_mutex_);
                worker_ready_.wait(lock, [this] { return worker_stop_ || worker_pending_; });
                if (worker_stop_) return;
                feedback = std::move(worker_feedback_);
                worker_pending_ = false;
            }
            try { solve(clock_->now().seconds(), feedback); }
            catch (const std::exception& ex) {
                RCLCPP_ERROR(logger_, "[wb jerk MPC] worker exception: %s", ex.what());
            }
        }
    });
    worker_ready_.notify_one();
}

bool WbJerkMpc::submit(const WbRuntimeData& runtime, double start_sec,
                       const FeedbackSnapshot& fb) {
    if (runtime.traj.points.empty() || runtime.traj.joint_names.empty() ||
        !std::isfinite(start_sec)) return false;
    for (size_t i = 0; i < runtime.traj.joint_names.size(); ++i) {
        const auto& name = runtime.traj.joint_names[i];
        const auto index = runtime.joint_name_to_index.find(name);
        if (index == runtime.joint_name_to_index.end() || index->second != i ||
            (baseIndex(name) < 0 && wb_.body_joint_limit_map.count(name) == 0) ||
            (braking_models_.count(name)==0 && !gripper(name))) {
            RCLCPP_ERROR(logger_, "[wb jerk MPC] reject malformed joint index or missing limit: %s", name.c_str());
            return false;
        }
    }
    int64_t previous_time = std::numeric_limits<int64_t>::min();
    for (const auto& point : runtime.traj.points) {
        const int64_t t = trajectoryPointNanoseconds(point);
        if (point.time_from_start.nanosec >= 1000000000U || t <= previous_time ||
            point.positions.size() != runtime.traj.joint_names.size() ||
            !std::all_of(point.positions.begin(), point.positions.end(),
                         [](double v){ return std::isfinite(v); })) {
            RCLCPP_ERROR(logger_, "[new WB jerk MPC] invalid time or positions, reject trajectory");
            return false;
        }
        previous_time = t;
    }
    auto t = std::make_shared<Trajectory>();
    t->data = runtime;
    t->start_sec = runtime.received_steady_sec >= 0.0 && std::isfinite(runtime.received_steady_sec)
        ? runtime.received_steady_sec : monotonic_now_();
    std::lock_guard<std::mutex> lock(mutex_);
    // This is the reference-side t=0 knot only; it NEVER resets x_exec.
    // A rolling packet continues the old reference at its switch time.
    std::vector<double> anchor(runtime.traj.joint_names.size(),0.0);
    for (size_t i=0; i<anchor.size(); ++i) {
        const auto& name=runtime.traj.joint_names[i];
        if (active_ && active_->data.joint_name_to_index.count(name))
            anchor[i]=active_->reference->sample(
                active_->data.joint_name_to_index.at(name),
                std::max(0.0,t->start_sec-active_->start_sec));
        else if (baseIndex(name)==0) anchor[i]=fb.base_x;
        else if (baseIndex(name)==1) anchor[i]=fb.base_y;
        else if (baseIndex(name)==2) anchor[i]=fb.base_yaw;
        else {
            const auto measured=fb.body_state_pos.find(name);
            anchor[i]=measured!=fb.body_state_pos.end() && std::isfinite(measured->second)
                ? measured->second : runtime.traj.points.front().positions[i];
            if (active_ && execution_state_.state().size()==3*static_cast<int>(active_->joints.size())) {
                const auto executed=std::find(active_->joints.begin(),active_->joints.end(),name);
                if (executed!=active_->joints.end())
                    anchor[i]=execution_state_.state()(executed-active_->joints.begin());
            }
        }
        if (!std::isfinite(anchor[i])) anchor[i]=runtime.traj.points.front().positions[i];
    }
    t->reference=buildReference(t->data,anchor);
    const auto yaw = runtime.joint_name_to_index.find("base_yaw_joint");
    if (yaw != runtime.joint_name_to_index.end()) {
        double yaw_anchor = fb.base_yaw;
        if (active_ && execution_state_.state().size() == 3 * static_cast<int>(active_->joints.size())) {
            const auto old_yaw = std::find(active_->joints.begin(), active_->joints.end(), "base_yaw_joint");
            if (old_yaw != active_->joints.end())
                yaw_anchor = execution_state_.state()(std::distance(active_->joints.begin(), old_yaw));
        }
        if (std::isfinite(yaw_anchor)) {
            const double first_yaw = t->data.traj.points.front().positions[yaw->second];
            const double shift = yaw_anchor + normalizeAngle(first_yaw - yaw_anchor) - first_yaw;
            if (std::abs(shift) > 3.141592653589793) {
                for (auto& point : t->data.traj.points) point.positions[yaw->second] += shift;
                t->reference = buildReference(t->data,anchor);
            }
        }
    }
    for (size_t i = 0; i < runtime.traj.joint_names.size(); ++i) {
        const auto& name = runtime.traj.joint_names[i];
        if (!gripper(name)) {
            t->joints.push_back(name);
            t->input_indices.push_back(i);
        }
    }
    t->id = ++next_id_;
    // Normalize optional joints once per incoming reference, BEFORE checking
    // topology. Otherwise every rolling packet can erase the executed state.
    auto filtered=std::move(t);
    const auto original_joints=std::move(filtered->joints);
    const auto original_indices=std::move(filtered->input_indices);
    for (size_t i=0;i<original_joints.size();++i) {
        const auto& name=original_joints[i];
        const auto it = fb.body_state_pos.find(name);
        if (baseIndex(name) < 0 && mayDropMissingUpperBodyFeedback(name) &&
            (it == fb.body_state_pos.end() || !std::isfinite(it->second))) continue;
        filtered->joints.push_back(name);
        filtered->input_indices.push_back(original_indices[i]);
    }
    if (active_) {
        // Missing controlled joints in a rolling packet are held at the
        // last *executed command*, without removing QP variables. A
        // completely new DOF still requires a new FSM execution epoch.
        const auto& old_joints=active_->joints;
        bool has_unknown=false;
        for (const auto& name : filtered->joints)
            if (std::find(old_joints.begin(),old_joints.end(),name)==old_joints.end())
                has_unknown=true;
        if ((!has_unknown || runtime.stop_requested) && old_joints != filtered->joints) {
            auto complete=std::make_shared<Trajectory>(*filtered);
            for (std::size_t i=0; i<old_joints.size(); ++i) {
                const auto& name=old_joints[i];
                auto found=std::find(complete->data.traj.joint_names.begin(),
                    complete->data.traj.joint_names.end(),name);
                if (found != complete->data.traj.joint_names.end()) continue;
                const std::size_t index=complete->data.traj.joint_names.size();
                complete->data.traj.joint_names.push_back(name);
                complete->data.joint_name_to_index[name]=index;
                for (auto& point : complete->data.traj.points) {
                    const double hold_q = execution_state_.state().size()==3*static_cast<int>(old_joints.size())
                        ? execution_state_.state()(static_cast<int>(i))
                        : fb.body_state_pos.count(name) ? fb.body_state_pos.at(name) : 0.0;
                    point.positions.push_back(hold_q);
                    if (!point.velocities.empty()) point.velocities.push_back(0.0);
                    if (!point.accelerations.empty()) point.accelerations.push_back(0.0);
                }
            }
            complete->joints=old_joints;
            complete->input_indices.clear();
            for (const auto& name : old_joints)
                complete->input_indices.push_back(complete->data.joint_name_to_index.at(name));
            std::vector<double> complete_anchor(complete->data.traj.joint_names.size());
            for (size_t k=0;k<anchor.size();++k) complete_anchor[k]=anchor[k];
            for (size_t k=anchor.size();k<complete_anchor.size();++k)
                complete_anchor[k]=complete->data.traj.points.front().positions[k];
            complete->reference=buildReference(complete->data,complete_anchor);
            filtered=std::move(complete);
        }
    }
    if (active_ && active_->joints != filtered->joints) {
        // A new reference is NOT authorized to reconfigure the servo DOFs.
        // An explicit FSM exit/entry is required for a different topology.
        RCLCPP_ERROR(logger_, "[new WB jerk MPC] reject reference topology "
            "change during active execution: old=%zu new=%zu ref=%lu",
            active_->joints.size(), filtered->joints.size(),
            static_cast<unsigned long>(filtered->id));
        return false;
    } else {
        if (!active_) {
            execution_state_.clear();
            plan_.reset();
            candidate_.reset();
            ++generation_;
            executed_history_.clear();
            direct_smoother_.reset();
            RCLCPP_INFO(logger_, "[new WB jerk MPC] execution episode started "
                "generation=%lu joints=%zu",
                static_cast<unsigned long>(generation_),filtered->joints.size());
        }
        reference_switch_step_=execution_state_.step();
        active_=std::move(filtered);
        if (active_->id==1 || active_->id%50==0 || active_->reference->duration()>1.0)
            RCLCPP_INFO(logger_, "[new WB jerk MPC] REF replace rev=%lu "
                    "points=%zu duration=%.3f s active_step=%lu",
            static_cast<unsigned long>(active_->id),
            active_->reference->points(),active_->reference->duration(),
            static_cast<unsigned long>(execution_state_.step()));
    }
    if (runtime.stop_requested) {
        // No new tracking result may be adopted. Retain the committed suffix
        // leading to its certified braking terminal, then use analytic brake.
        candidate_.reset();
    }
    stopping_ = runtime.stop_requested;
    if (stopping_) candidate_consumed_.notify_all();
    updateMode(monotonic_now_());
    ++traj_count_;
    return true;
}

void WbJerkMpc::reset() {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_pending_ = false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    active_.reset();
    plan_.reset();
    candidate_.reset();
    candidate_consumed_.notify_all();
    execution_state_.clear();
    ++generation_; // in-flight QP results from this episode cannot be accepted
    safety_blocked_ = false;
    mode_ = Mode::HOLD;
    hold_position_.resize(0);
    stopping_ = false;
    executed_history_.clear();
    last_read_steady_sec_ = 0.0;
    execution_time_steady_sec_ = 0.0;
    last_ros_observed_steady_sec_ = 0.0;
    direct_smoother_.reset();
}

// The reference adapter is independent of the solver and the servo state.
std::shared_ptr<const TrajectoryReference> WbJerkMpc::buildReference(
        const WbRuntimeData& data, const std::vector<double>& anchor) const {
    const auto& points=data.traj.points;
    const int dim=static_cast<int>(data.traj.joint_names.size());
    if (anchor.size()!=static_cast<size_t>(dim) || points.empty())
        throw std::invalid_argument("invalid WB initial reference anchor");
    // Force-style immediate execution: the first upstream point is +1/30 s,
    // not t=0. Ignore provided time_from_start completely.
    constexpr double kInputDt=1.0/30.0;
    std::vector<double> times(points.size()+1);
    Eigen::MatrixXd positions(dim,static_cast<int>(points.size()+1));
    times[0]=0.0;
    for (int i=0;i<dim;++i) positions(i,0)=anchor[i];
    for (size_t k=0;k<points.size();++k) {
        times[k+1]=static_cast<double>(k+1)*kInputDt;
        for (int i=0;i<dim;++i)
            positions(i,static_cast<int>(k+1))=points[k].positions[static_cast<size_t>(i)];
    }
    std::vector<double> vmax;
    std::vector<bool> linear;
    vmax.reserve(dim);linear.reserve(dim);
    for (const auto& name:data.traj.joint_names) {
        linear.push_back(gripper(name));
        const int b=baseIndex(name);
        const auto lim=wb_.body_joint_limit_map.find(name);
        vmax.push_back(b==0 ? wb_.vx_limit : b==1 ? wb_.vy_limit :
                       b==2 ? wb_.omega_z_limit :
                       lim!=wb_.body_joint_limit_map.end() ? lim->second.dq_max : 0.0);
    }
    return std::make_shared<TrajectoryReference>(std::move(times),
        std::move(positions),std::move(vmax),reference_extension_sec_,std::move(linear));
}

double WbJerkMpc::sample(const Trajectory& t, size_t idx, double elapsed) const {
    return t.reference->sample(idx, elapsed);
}

void WbJerkMpc::configure(const Trajectory& t) {
    const int n = static_cast<int>(t.joints.size());
    if (n == 0) {solver_.reset(); solver_joints_.clear(); return;}
    if (solver_ && solver_joints_ == t.joints) return;
    JointJerkMpcConfig c;
    c.horizon=kHorizon;
    c.dt=kDt;
    c.position_weight=q_weight_;
    c.velocity_weight=v_weight_;
    c.acceleration_weight=a_weight_;
    c.terminal_position_weight=terminal_weight_;
    c.jerk_weight=jerk_weight_;
    c.solve_time_limit_sec=solve_time_limit_sec_;
    c.state_lower.resize(3*n);
    c.state_upper.resize(3*n);
    c.jerk_lower=Eigen::VectorXd::Constant(n,-jerk_limit_);
    c.jerk_upper=Eigen::VectorXd::Constant(n,jerk_limit_);
    for (int i=0; i<n; ++i) {
        const auto& name=t.joints[i];
        const int base=baseIndex(name);
        const auto lim=wb_.body_joint_limit_map.find(name);
        if (base<0 && lim==wb_.body_joint_limit_map.end())
            throw std::runtime_error("missing WB joint limit for "+name);
        const double vmax=base==0 ? wb_.vx_limit : base==1 ? wb_.vy_limit :
                          base==2 ? wb_.omega_z_limit : lim->second.dq_max;
        const double amax=base==0 ? wb_.max_accel_x : base==1 ? wb_.max_accel_y :
                          base==2 ? wb_.max_domega : lim->second.ddq_max;
        c.state_lower(i)=base>=0 ? -1e6 : lim->second.q_min;
        c.state_upper(i)=base>=0 ?  1e6 : lim->second.q_max;
        c.state_lower(n+i)=-vmax; c.state_upper(n+i)=vmax;
        c.state_lower(2*n+i)=-amax; c.state_upper(2*n+i)=amax;
        c.braking_models.push_back(braking_models_.at(name));
    }
    auto candidate=std::make_unique<JointJerkMpc>();
    candidate->configure(c);
    solver_=std::move(candidate);
    solver_joints_=t.joints;
    RCLCPP_INFO(logger_, "[new WB jerk MPC] configured n=%d N=%d dt=%.3f "
                 "QP_vars=%d joints=[%s...%s]", n, kHorizon, kDt,
                 n*kHorizon,t.joints.front().c_str(),t.joints.back().c_str());
}

void WbJerkMpc::solve(double /*now*/, const FeedbackSnapshot& /*fb*/) {
    std::lock_guard<std::mutex> solving(solve_mutex_);
    std::shared_ptr<Trajectory> trajectory;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        trajectory=active_;
        if (!trajectory || safety_blocked_ || stopping_) return;
    }
    // Matrix assembly and the first OSQP factorization precede the execution
    // snapshot. Their one-time cost must not consume a reserved apply step.
    try { configure(*trajectory); }
    catch (const std::exception& ex) {
        RCLCPP_ERROR(logger_, "[new WB jerk MPC] setup failed: %s", ex.what());
        return;
    }
    Eigen::VectorXd x0;
    uint64_t initial_step = 0, source_step = 0, generation = 0;
    double snapshot_steady = 0.0, reference_time = 0.0;
    std::chrono::steady_clock::time_point pipeline_started;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        // Two independent 100/50-Hz threads: a candidate may be ready just
        // before the next read(). Wait with the mutex released until it is
        // consumed, preventing deterministic every-other-tick solve skips.
        // No plan queue; the 50-Hz publisher never waits for OSQP.
        if (candidate_) {
            ++candidate_deferred_solves_;
            candidate_consumed_.wait_for(lock, std::chrono::milliseconds(20),
                [this] { return !candidate_ || !active_ || stopping_ || safety_blocked_; });
        }
        snapshot_steady = monotonic_now_();
        updateMode(snapshot_steady);
        trajectory = active_;
        if (!trajectory || safety_blocked_ || stopping_ || candidate_) return;
        if (solver_joints_ != trajectory->joints) return; // reset/re-entry during setup
        const int n = static_cast<int>(trajectory->joints.size());
        if (mode_==Mode::HOLD) return;
        if (execution_state_.state().size() != 3*n) {
            ++solve_precondition_skips_;
            return;
        }
        // Solve for the earliest physically reachable publication step.
        // With enough time before the next 50-Hz publish, start from the
        // ACTUAL commanded state. Otherwise roll out the already committed
        // plan to a reachable publication tick. No extra execution queue,
        // rebase, or arbitrary state-mismatch tolerance.
        const Eigen::VectorXd& current = execution_state_.state();
        pipeline_started = std::chrono::steady_clock::now();
        const double steady_now = snapshot_steady;
        const double elapsed = steady_now-last_read_steady_sec_;
        const double expected_solve=std::clamp(
            std::max({pipeline_estimate_ms_,last_solve_ms_,solve_time_limit_sec_*1000.0})*0.001,
            0.004,max_solve_age_sec_-kDt);
        const double until_publish=last_read_steady_sec_>0.0 && elapsed>=0.0
            ? std::max(0.0,kDt-elapsed) : 0.0;
        const int max_prediction_steps=std::clamp(static_cast<int>(std::floor(
            (max_solve_age_sec_-until_publish-0.003)/kDt)),0,kHorizon);
        const int predicted_steps=std::clamp(static_cast<int>(std::ceil(
            std::max(0.0,expected_solve+0.003-until_publish)/kDt)),0,max_prediction_steps);
        source_step=execution_state_.step();
        initial_step=source_step+predicted_steps;
        x0=current;
        // Forecast only already committed execution: one plan, one candidate,
        // no rebasing or new queues. Slow solves can reserve a later reachable
        // publication tick; adoption still requires the exact executed state.
        for (int k=0;k<predicted_steps;++k)
            x0=MpcExecutorState::integrated(x0,
                scheduledJerk(x0,source_step+k,*trajectory),kDt);
        reference_time = execution_time_steady_sec_+predicted_steps*kDt;
        generation = generation_;
    }
    if (trajectory->joints.empty()) return;
    // One identical QP reference window for a single 100-second packet or
    // continuous 50-Hz rolling packets. New input does not alter x_exec.
    const int n=static_cast<int>(trajectory->joints.size());
    const double elapsed=reference_time-trajectory->start_sec;
    // Sample the fixed 10-point-equivalent (~333 ms) source coverage at
    // N=15 control instants. Reference positions/velocities are a single
    // immutable piecewise PCHIP curve; no per-tick spline refitting.
    Eigen::MatrixXd ref=Eigen::MatrixXd::Zero(3*n,kHorizon);
    Eigen::MatrixXd uref=Eigen::MatrixXd::Zero(n,kHorizon);
    for (int i=0;i<n;++i) {
        const auto source=trajectory->input_indices[i];
        for (int k=0;k<kHorizon;++k) {
            const auto point=trajectory->reference->kinematics(source,elapsed+(k+1)*kDt);
            ref(i,k)=point.q;
            ref(n+i,k)=point.v;
        }
    }
    if (!ref.allFinite()) return;
    Eigen::MatrixXd xopt, uopt;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++solve_attempts_;
    }
    auto started = std::chrono::steady_clock::now();
    JointJerkMpc::SolveResult status{false, -1};
    try {
#ifdef WB_NATIVE_VALIDATION
        if (wb_native_before_qp) wb_native_before_qp(); // test-only delay; real solver still runs
#endif
        started=std::chrono::steady_clock::now();
        status = solver_->solve(x0, ref, uref, xopt, uopt);
    } catch (const std::exception& ex) {
        RCLCPP_ERROR(logger_, "[new WB jerk MPC] QP exception: %s", ex.what());
        return; // publisher retains its safe continuous braking fallback
    }
    const double solve_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now()-started).count();
    const double pipeline_ms=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-pipeline_started).count();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_solve_ms_ = solve_ms;
        last_solver_status_ = status.solver_status;
        qp_refinement_retries_ += status.refinement_retries;
        solve_total_ms_ += solve_ms;
        solve_max_ms_ = std::max(solve_max_ms_, solve_ms);
        last_pipeline_ms_=pipeline_ms;
        pipeline_max_ms_=std::max(pipeline_max_ms_,pipeline_ms);
        pipeline_estimate_ms_=std::max(pipeline_ms,.85*pipeline_estimate_ms_);
    }
    if (solve_ms > 20.0) {
        static thread_local uint64_t slow_count=0;
        if (++slow_count == 1 || slow_count % 50 == 0)
            RCLCPP_WARN(logger_, "[new WB jerk MPC] slow solve %.1f ms (count=%lu)",
                        solve_ms, static_cast<unsigned long>(slow_count));
    }
    if (!status.successful ||
        uopt.rows() != n || uopt.cols() != kHorizon || !uopt.allFinite() ||
        xopt.rows() != 3*n || xopt.cols() != kHorizon || !xopt.allFinite()) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (++consecutive_failures_ == 1 || consecutive_failures_ % 50 == 0)
            RCLCPP_WARN(logger_, "[new WB jerk MPC] solve failed status=%d, count=%d",
                status.solver_status, consecutive_failures_);
        return; // publishing continues the remaining previously certified sequence
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        consecutive_failures_=0;
        ++solve_success_;
    }
    auto candidate = std::make_shared<Plan>();
    candidate->jerk = std::move(uopt);
    candidate->apply_state = std::move(x0);
    candidate->initial_step = initial_step;
    candidate->source_step = source_step;
    candidate->generation = generation;
    candidate->source_reference = trajectory->id;
    candidate->source_steady_sec=snapshot_steady;
    std::lock_guard<std::mutex> lock(mutex_);
    // A single candidate slot. No overlay of a newer optimization on a
    // candidate awaiting consumption by the publisher.
    const bool valid = active_ && !safety_blocked_ && !stopping_ &&
        generation_ == generation && active_->joints == trajectory->joints &&
        execution_state_.step() <= initial_step && !candidate_ &&
        monotonic_now_()-snapshot_steady<=max_solve_age_sec_+1e-9;
    if (valid) {
        candidate_ = std::move(candidate);
    } else {
        ++plan_rejects_;
        rejected_plans_ = plan_rejects_;
        last_reject_reason_ = !active_ ? "inactive" :
            stopping_ ? "stop" : safety_blocked_ ? "fault" :
            generation_ != generation ? "generation" :
            active_->joints != trajectory->joints ? "topology" :
            candidate_ ? "candidate_reserved" :
            monotonic_now_()-snapshot_steady>max_solve_age_sec_+1e-9 ? "pipeline_age" : "missed_apply_step";
        if (execution_state_.step() > initial_step) ++candidate_expired_;
        if (plan_rejects_ == 1 || plan_rejects_%25 == 0)
            RCLCPP_WARN(logger_, "[new WB jerk MPC] reject candidate #%lu "
                        "reason=%s apply=%lu current=%lu solve_ms=%.2f",
                        static_cast<unsigned long>(plan_rejects_), last_reject_reason_.c_str(),
                        static_cast<unsigned long>(initial_step),
                        static_cast<unsigned long>(execution_state_.step()), solve_ms);
    }

}

// This is the sole fallback law: numerical prediction and execution use the
// same jointwise jerk-limited brake, so a reserved next-tick plan is guaranteed
// to start from the state on which its QP was actually solved.
void WbJerkMpc::updateMode(double /*now*/) {
    // Normal end-of-reference is a stationary q_ref/v_ref=0 target, NOT a
    // HOLD/BRAKE transition. Only an explicit controller stop revokes QP.
    const Mode next=stopping_ ? Mode::HOLD : Mode::PLAN;
    if (!active_ || mode_==next) return;
    mode_=next;
    // An explicit STOP/RESUME is an execution-policy transition, unlike a
    // normal trajectory tail. Revoke in-flight candidates but retain an
    // already committed braking-safe QP suffix and its exact execution state.
    candidate_.reset();candidate_consumed_.notify_all();
    hold_position_.resize(0); // especially important for STOP -> PLAN -> STOP
    ++generation_;
    if (plan_) {
        auto continuation=std::make_shared<Plan>(*plan_);
        continuation->generation=generation_;
        plan_=std::move(continuation);
    }
}

Eigen::VectorXd WbJerkMpc::brakeJerk(const Eigen::VectorXd& state,
        const std::vector<std::string>& joints) const {
    const int n=static_cast<int>(joints.size());
    Eigen::VectorXd jerk(n);
    for (int i=0;i<n;++i) {
        bool feasible=false;
        jerk(i)=braking_models_.at(joints[i]).jerk(
            Eigen::Vector3d(state(i),state(n+i),state(2*n+i)),feasible);
    }
    return jerk;
}

bool WbJerkMpc::canBrake(const Eigen::VectorXd& state,
        const std::vector<std::string>& joints) const {
    const int n=static_cast<int>(joints.size());
    if (state.size()!=3*n || !state.allFinite()) return false;
    // A stopped command needs no continuation toward an old moving target.
    // The independent fallback guard still checks material position errors.
    if (n==0 || state.tail(2*n).cwiseAbs().maxCoeff()<1e-10) return true;
    for (int i=0;i<n;++i) {
        const Eigen::Vector3d x(state(i),state(n+i),state(2*n+i));
        for (const auto& facet:braking_models_.at(joints[i]).facets()) {
            const double value=facet.coefficients.dot(x);
            if (value<facet.lower-1e-10 || value>facet.upper+1e-10) return false;
        }
    }
    return true;
}

Eigen::VectorXd WbJerkMpc::scheduledJerk(
        const Eigen::VectorXd& state, uint64_t step,
        const Trajectory& trajectory) const {
    const int n = static_cast<int>(trajectory.joints.size());
    if (mode_==Mode::HOLD && hold_position_.size()==n) return Eigen::VectorXd::Zero(n);
    if (mode_==Mode::HOLD && canBrake(state,trajectory.joints))
        return brakeJerk(state,trajectory.joints);
    const bool valid = plan_ && plan_->generation == generation_ &&
        step >= plan_->initial_step &&
        step-plan_->initial_step < static_cast<uint64_t>(plan_->jerk.cols()) &&
        plan_->jerk.rows() == n &&
        (mode_==Mode::HOLD || plan_->source_reference == trajectory.id ||
         (step >= plan_->initial_step &&
          (step-plan_->initial_step)*kDt <= reference_old_plan_grace_sec_));
    if (valid) {
        const auto jerk = plan_->jerk.col(static_cast<int>(step-plan_->initial_step));
        if (jerk.allFinite()) return jerk;
    }
    return brakeJerk(state, trajectory.joints);
}

bool WbJerkMpc::read(sensor_msgs::msg::JointState& cmd,
                     force_control::BodyCmdAux& aux,
                     geometry_msgs::msg::Twist& base_vel,
                     bool& has_base, bool& base_direct, double now,
                     const FeedbackSnapshot& fb) {
    std::lock_guard<std::mutex> lock(mutex_);
    has_base = false;
    base_direct = false;
    if (!active_) {
        if (++inactive_reads_ == 1 || inactive_reads_%50 == 0)
            RCLCPP_WARN(logger_, "[new WB jerk MPC] WB_ACTIVE but no new MPC active "
                        "trajectory; no WB command (count=%lu)",
                        (unsigned long)inactive_reads_);
        return false;
    }
    const double steady_now=monotonic_now_();
    observeRosClock(now,steady_now);
    updateMode(steady_now);
    const int n = static_cast<int>(active_->joints.size());

    const double gap = last_read_steady_sec_ > 0 ? steady_now-last_read_steady_sec_ : 0.0;
    last_read_steady_sec_ = steady_now;
    ++publish_ticks_;
    if (gap > max_publish_gap_sec_) {
        RCLCPP_WARN(logger_, "[new WB jerk MPC] publish deadline miss gap=%.1f ms "
                    "(expected=20 ms); discard stale plan and reconcile fresh feedback",
                    gap*1000.0);
        ++publish_gap_recoveries_;
        execution_state_.clear();hold_position_.resize(0);++generation_;
        executed_history_.clear();
        plan_.reset();candidate_.reset();candidate_consumed_.notify_all();
    }
    // Preserve the existing A/B/C feedback-availability safety contract.
    // Finite body_state tracking error is diagnostic only, not an MPC correction.
    // For that group, NaN delegates to the downstream motor safety layer.
    auto publishInvalid = [&]() {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (const auto& name : active_->joints) {
            if (baseIndex(name) >= 0) continue;
            cmd.name.push_back(name);
            cmd.position.push_back(nan);
            cmd.velocity.push_back(nan);
        }
        if (std::any_of(active_->joints.begin(), active_->joints.end(),
                        [](const auto& name){ return baseIndex(name) >= 0; })) {
            has_base = true; base_direct = true;
            base_vel = geometry_msgs::msg::Twist();
        }
    };
    // A joint missing from the limit configuration must never reach a
    // dereferenced find()->second in the 50-Hz execution path.
    for (const auto& name : active_->joints) {
        if (baseIndex(name) < 0 && wb_.body_joint_limit_map.count(name) == 0) {
            safety_blocked_ = true;
            reportFault("missing_limit", name, 0, 0, 0);
            publishInvalid();
            return true;
        }
    }
    bool valid_feedback = true;
    for (const auto& name : active_->joints) {
        if (baseIndex(name) >= 0) {
            valid_feedback &= fb.has_odom && std::isfinite(fb.base_x) &&
                              std::isfinite(fb.base_y) && std::isfinite(fb.base_yaw);
            continue;
        }
        valid_feedback &= fb.has_body_state;
        const auto p = fb.body_state_pos.find(name);
        const auto v = fb.body_state_vel.find(name);
        const auto stamp = fb.body_state_received_steady_sec.find(name);
        valid_feedback &= p != fb.body_state_pos.end() && std::isfinite(p->second) &&
                          v != fb.body_state_vel.end() && std::isfinite(v->second) &&
                          stamp != fb.body_state_received_steady_sec.end() &&
                          steady_now-stamp->second <= max_feedback_age_sec_ &&
                          steady_now >= stamp->second;
    }
    if (!valid_feedback) {
        if (!safety_blocked_) {
            safety_blocked_ = true;
            if (std::any_of(active_->joints.begin(), active_->joints.end(),
                    [](const auto& name){return baseIndex(name)>=0;}) &&
                (!fb.has_odom || !std::isfinite(fb.base_x) ||
                 !std::isfinite(fb.base_y) || !std::isfinite(fb.base_yaw)))
                reportFault("missing_or_nonfinite_odom", "base", NAN, 0, 0);
            for (const auto& name : active_->joints) {
                if (baseIndex(name) >= 0) continue;
                const auto it = fb.body_state_pos.find(name);
                const auto rx = fb.body_state_received_steady_sec.find(name);
                const auto vel=fb.body_state_vel.find(name);
                if (it == fb.body_state_pos.end() || !std::isfinite(it->second) ||
                    vel==fb.body_state_vel.end() || !std::isfinite(vel->second) ||
                    rx == fb.body_state_received_steady_sec.end() ||
                    steady_now-rx->second > max_feedback_age_sec_) {
                    reportFault("missing_nan_or_stale_feedback", name,
                                it == fb.body_state_pos.end() ? NAN : it->second, 0, 0);
                    break;
                }
            }
        }
        ++fault_ticks_;
        if (execution_state_.state().size()!=0) {
            execution_state_.clear();hold_position_.resize(0);++generation_;
            executed_history_.clear();
        }
        plan_.reset();candidate_.reset();candidate_consumed_.notify_all();
        publishInvalid();
        printHeartbeat(now,steady_now,fb,"INHIBITED");
        return true;
    }
    // The publisher must not wait for the first expensive QP solve.
    if (n > 0 && execution_state_.state().size() == 0) {
        Eigen::VectorXd initial_state = Eigen::VectorXd::Zero(3*n);
        for (int i = 0; i < n; ++i) {
            const auto& name = active_->joints[i];
            const int b = baseIndex(name);
            initial_state(i) = b == 0 ? fb.base_x : b == 1 ? fb.base_y :
                           b == 2 ? fb.base_yaw : fb.body_state_pos.at(name);
            if (b >= 0 && stopping_ && !active_->data.traj.points.front().velocities.empty())
                initial_state(n+i) = active_->data.traj.points.front().velocities[active_->input_indices[i]];
            if (b < 0) {
                const auto vel = fb.body_state_vel.find(name);
                const auto lim = wb_.body_joint_limit_map.find(name);
                if (vel != fb.body_state_vel.end() && lim != wb_.body_joint_limit_map.end())
                    initial_state(n+i) = vel->second;
            }
        }
        bool usable=initial_state.allFinite();
        for (int i=0;i<n;++i) {
            const auto lim=wb_.body_joint_limit_map.find(active_->joints[i]);
            if (baseIndex(active_->joints[i])<0) {
                usable &= initial_state(i)>=lim->second.q_min-1e-3 &&
                          initial_state(i)<=lim->second.q_max+1e-3 &&
                          std::abs(initial_state(n+i))<=lim->second.dq_max+1e-3;
                initial_state(i)=std::clamp(initial_state(i),lim->second.q_min,lim->second.q_max);
            }
        }
        if (!usable) {
            if (!safety_blocked_) reportFault("initial_feedback_out_of_bounds","group",NAN,0,0);
            safety_blocked_=true;publishInvalid();return true;
        }
        if (safety_blocked_) {
            safety_blocked_=false;
            RCLCPP_INFO(logger_,"[new WB jerk MPC] valid feedback restored; reinitialize execution");
        }
        execution_state_.initialize(std::move(initial_state));
        plan_.reset();
        candidate_.reset();
        candidate_consumed_.notify_all();
        ++generation_;
        executed_history_.clear();
        rememberExecuted(now);
        RCLCPP_INFO(logger_, "[new WB jerk MPC] publisher initialized n=%d q0=%.5f v0=%.5f",
                    n, execution_state_.state()(0), execution_state_.state()(n));
    }
    if (n > 0) {
        // Position following error is an observation, not a stop condition.
        // Contact/obstruction and servo phase lag can cause large but finite
        // tracking differences; never inject them into x_exec or the QP target.
        last_error_max_ = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto& name = active_->joints[i];
            if (baseIndex(name) >= 0) continue;
            const auto rx = fb.body_state_received_steady_sec.find(name);
            const auto st = fb.body_state_sample_ros_sec.find(name);
            double sample_sec = now;
            if (st != fb.body_state_sample_ros_sec.end() && st->second > 0.0 &&
                now-st->second > -0.05 && now-st->second < 0.3) sample_sec = st->second;
            else {
                if (rx != fb.body_state_received_steady_sec.end())
                    sample_sec -= std::clamp(steady_now-rx->second,0.0,0.2);
                sample_sec -= safety_assumed_delay_sec_;
            }
            bool aligned = false;
            const double comparable_q = alignedCommandPosition(
                i,sample_sec,now,aligned);
            // Do not trigger a false safety fault before we have sufficient history.
            if (!aligned) continue;
            const double error = std::abs(comparable_q-fb.body_state_pos.at(name));
            last_error_max_ = std::max(last_error_max_, error);
        }
        // The maximum time-aligned error remains in HEALTH diagnostics.
        // It must never latch the entire WB for a finite contact error.

        // One candidate, one active plan; only the 50-Hz publisher can
        // adopt a candidate or advance the execution state. Late solves are
        // discarded, never rebased or indexed into an unexecuted prefix.
        if (candidate_ && execution_state_.step() >= candidate_->initial_step) {
            const bool same_step = execution_state_.step() == candidate_->initial_step;
            const bool same_epoch = candidate_->generation == generation_;
            const bool fresh=steady_now>=candidate_->source_steady_sec &&
                steady_now-candidate_->source_steady_sec<=max_solve_age_sec_+1e-9;
            const bool same_shape = candidate_->jerk.rows() == n &&
                candidate_->jerk.cols() == kHorizon &&
                candidate_->apply_state.size() == 3*n;
            const bool matched = same_shape &&
                (execution_state_.state()-candidate_->apply_state).cwiseAbs().maxCoeff() <= 1e-9;
            if (!stopping_ && same_step && same_epoch && fresh && matched) {
                plan_ = std::move(candidate_);
                ++plan_accepts_;
                if (plan_->source_reference != active_->id)
                    ++stale_reference_adoptions_;
            } else {
                ++plan_rejects_;
                rejected_plans_ = plan_rejects_;
                if (!same_step) ++candidate_expired_;
                else if (!matched) ++candidate_state_rejects_;
                last_reject_reason_ = !same_step ? "expired" :
                    !same_epoch ? "generation" :
                    !fresh ? "candidate_age" : "apply_state_mismatch";
            }
            candidate_.reset();
            candidate_consumed_.notify_all();
        }
        // Stop as soon as analytic braking is certified, including immediately
        // at rest. Only an outside-domain state needs its committed safe suffix;
        // it must not keep following an old target after entering the domain.
        if (mode_==Mode::HOLD && plan_ && canBrake(execution_state_.state(),active_->joints))
            plan_.reset();
        // A plan is valid for the same *execution episode* and joint topology;
        // rolling 50-Hz trajectory updates must NOT revoke it.
        bool use_plan = plan_ && plan_->generation == generation_ &&
            execution_state_.step() >= plan_->initial_step &&
            execution_state_.step()-plan_->initial_step < static_cast<uint64_t>(plan_->jerk.cols()) &&
            plan_->jerk.rows() == n &&
            (mode_==Mode::HOLD || plan_->source_reference == active_->id ||
             (execution_state_.step() >= plan_->initial_step &&
              (execution_state_.step()-plan_->initial_step)*kDt <= reference_old_plan_grace_sec_));
        Eigen::VectorXd jerk = Eigen::VectorXd::Zero(n);
        if (use_plan) {
            jerk = plan_->jerk.col(static_cast<int>(execution_state_.step()-plan_->initial_step));
            use_plan = jerk.allFinite();
        }
        if (!use_plan) {
            if (mode_==Mode::HOLD && hold_position_.size()==n) {
                jerk.setZero();fallback_ticks_=0;
            } else {
                ++fallback_ticks_;++fallback_total_ticks_;
                if (fallback_total_ticks_==1 || fallback_total_ticks_%100==0)
                    RCLCPP_WARN(logger_,"[new WB jerk MPC] no executable QP: bounded recovery total=%lu",
                        static_cast<unsigned long>(fallback_total_ticks_));
                jerk=brakeJerk(execution_state_.state(),active_->joints);
            }
        } else {
            fallback_ticks_ = 0;
            ++plan_ticks_;
            if (plan_->source_reference != active_->id) ++old_reference_plan_ticks_;
        }
        const Eigen::VectorXd q = execution_state_.state().head(n);
        const Eigen::VectorXd v = execution_state_.state().segment(n,n);
        const Eigen::VectorXd a = execution_state_.state().tail(n);
        const Eigen::VectorXd q_next = q + kDt*v + 0.5*kDt*kDt*a +
                                       (kDt*kDt*kDt/6.0)*jerk;
        const Eigen::VectorXd v_next = v + kDt*a + 0.5*kDt*kDt*jerk;
        const Eigen::VectorXd a_next = a + kDt*jerk;
        // Force MPC parity: OSQP_SOLVED + finite solution is executable.
        // Its q/v/a/j constraints are already in the QP. Solver tolerance and
        // asynchronous integration may generate small numerical residuals;
        // never latch 17 DOFs due to a second tight post-solve certification.
        // Braking is NOT a solved QP: retain its independent feasibility guard.
        if (!jerk.allFinite() || !q_next.allFinite() || !v_next.allFinite() ||
            !a_next.allFinite()) {
            safety_blocked_=true;
            execution_state_.clear();hold_position_.resize(0);++generation_;
            plan_.reset();
            candidate_.reset();candidate_consumed_.notify_all();
            reportFault("nonfinite_execution", "group", NAN, 0, 0);
            ++fault_ticks_;
            publishInvalid();
            printHeartbeat(now, steady_now, fb, "INHIBITED");
            return true;
        }
        if (use_plan) {
            // Diagnostic ONLY: compare the executed integration with QP bounds.
            // Do not veto OSQP_SOLVED for small numerical residuals (force MPC contract).
            double max_ratio=0.0;
            for (int i=0;i<n;++i) {
                const auto& name=active_->joints[i];
                const int b=baseIndex(name);
                const auto lim=wb_.body_joint_limit_map.find(name);
                const double vmax=b==0 ? wb_.vx_limit : b==1 ? wb_.vy_limit :
                                    b==2 ? wb_.omega_z_limit : lim->second.dq_max;
                const double amax=b==0 ? wb_.max_accel_x : b==1 ? wb_.max_accel_y :
                                    b==2 ? wb_.max_domega : lim->second.ddq_max;
                max_ratio=std::max(max_ratio,
                    std::max(0.0,std::abs(a_next(i))-amax)/std::max(amax,1e-6));
                max_ratio=std::max(max_ratio,
                    std::max(0.0,std::abs(v_next(i))-vmax)/std::max(vmax,1e-6));
                max_ratio=std::max(max_ratio,
                    std::max(0.0,std::abs(jerk(i))-jerk_limit_)/jerk_limit_);
                if (b<0) {
                    const double exceed=std::max({0.0,lim->second.q_min-q_next(i),
                                                   q_next(i)-lim->second.q_max});
                    max_ratio=std::max(max_ratio,exceed/
                        std::max(1e-6,lim->second.q_max-lim->second.q_min));
                }
            }
            if (max_ratio>1e-5) ++qp_numeric_residual_ticks_;
            qp_max_bound_residual_ratio_=std::max(qp_max_bound_residual_ratio_,max_ratio);
        }
        if (!use_plan) {
            bool feasible=true;
            for (int i=0; i<n; ++i) {
                const auto& name=active_->joints[i];
                const int b=baseIndex(name);
                const auto lim=wb_.body_joint_limit_map.find(name);
                const double vmax=b==0 ? wb_.vx_limit : b==1 ? wb_.vy_limit :
                                    b==2 ? wb_.omega_z_limit : lim->second.dq_max;
                const double amax=b==0 ? wb_.max_accel_x : b==1 ? wb_.max_accel_y :
                                    b==2 ? wb_.max_domega : lim->second.ddq_max;
                // BRAKE is a bounded recovery path, not a fresh OSQP solution.
                // The QP may arrive at the edge of a limit with small accepted
                // ADMM/integration residuals.  Those MUST NOT disable all 17
                // joints when the next jerk is finite, bounded and trying to
                // recover.  Only a *material* violation remains a hard fault.
                // Distinguish the failing constraint in the diagnostic instead
                // of always reporting a_next (which hid the real cause onsite).
                constexpr double kBrakeRelativeNumericSlack = 0.005;
                const double j_slack=1e-2;
                const double v_slack=std::max(1e-3,kBrakeRelativeNumericSlack*vmax);
                const double a_slack=std::max(1e-3,kBrakeRelativeNumericSlack*amax);
                const double q_slack=1e-3; // mechanical end stops stay tight
                if (std::abs(jerk(i)) > jerk_limit_+j_slack) {
                    feasible=false;
                    reportFault("infeasible_brake_jerk",name,jerk(i),-jerk_limit_,jerk_limit_);
                } else if (std::abs(v_next(i)) > vmax+v_slack) {
                    feasible=false;
                    reportFault("infeasible_brake_velocity",name,v_next(i),-vmax,vmax);
                } else if (std::abs(a_next(i)) > amax+a_slack) {
                    feasible=false;
                    reportFault("infeasible_brake_acceleration",name,a_next(i),-amax,amax);
                } else if (b<0 && (q_next(i)<lim->second.q_min-q_slack ||
                                   q_next(i)>lim->second.q_max+q_slack)) {
                    feasible=false;
                    reportFault("infeasible_brake_position",name,q_next(i),
                                lim->second.q_min,lim->second.q_max);
                }
                if (!feasible) break;
            }
            if (!feasible) {
                safety_blocked_=true;
                execution_state_.clear();hold_position_.resize(0);++generation_;
                plan_.reset();
                candidate_.reset();candidate_consumed_.notify_all();
                ++fault_ticks_;
                publishInvalid();
                printHeartbeat(now, steady_now, fb, "INHIBITED");
                return true;
            }
        }
        execution_state_.advance(jerk,kDt);
        execution_time_steady_sec_=steady_now;
        if (mode_==Mode::HOLD && hold_position_.size()==0 &&
            execution_state_.state().tail(2*n).cwiseAbs().maxCoeff()<1e-10) {
            hold_position_=execution_state_.state().head(n);
            Eigen::VectorXd held=Eigen::VectorXd::Zero(3*n);held.head(n)=hold_position_;
            execution_state_.initialize(std::move(held));
            plan_.reset();candidate_.reset();candidate_consumed_.notify_all();++generation_;
            RCLCPP_INFO(logger_,"[new WB jerk MPC] HOLD anchor established ref=%lu",active_->id);
        }
        rememberExecuted(now);
        printHeartbeat(steady_now,steady_now,fb,use_plan ? "QP" : hold_position_.size()==n ? "HOLD" : "BRAKE",&jerk);
        for (int i = 0; i < n; ++i) {
            const auto& name = active_->joints[i];
            const int b = baseIndex(name);
            if (b >= 0) {
                has_base = true;
                if (b == 0) base_vel.linear.x = v_next(i);
                if (b == 1) base_vel.linear.y = v_next(i);
                if (b == 2) base_vel.angular.z = v_next(i);
                continue;
            }
            cmd.name.push_back(name);
            cmd.position.push_back(q_next(i));
            cmd.velocity.push_back(v_next(i));
            aux.acceleration.name.push_back(name);
            aux.acceleration.acceleration.push_back(a_next(i));
        }
    }
    // Grippers are not QP variables; use the final position mapping / MIT velocity stage.
    const auto& all_names = active_->data.traj.joint_names;
    for (size_t idx = 0; idx < all_names.size(); ++idx) {
        if (!gripper(all_names[idx])) continue;
        cmd.name.push_back(all_names[idx]);
        cmd.position.push_back(sample(*active_,idx,std::clamp(steady_now-active_->start_sec,0.0,active_->reference->duration())));
        cmd.velocity.push_back(0.0);
    }
    if (!has_base && active_->data.rm_ctrl_cmd_vel) {
        base_vel = direct_smoother_.update(mode_==Mode::PLAN
            ? *active_->data.rm_ctrl_cmd_vel : geometry_msgs::msg::Twist(),steady_now);
        DirectCmdVelSmoother::applyDeadband(
            base_vel, wb_.cmd_vel_linear_deadband, wb_.cmd_vel_angular_deadband);
        has_base = true;
        base_direct = true;
    }
    return !cmd.name.empty() || has_base;
}

void WbJerkMpc::reportFault(const char* cause, const std::string& joint,
                            double value, double lower, double upper) {
    RCLCPP_ERROR(logger_, "[new WB jerk MPC] SAFETY fault=%s joint=%s value=%.8f "
                 "allowed=[%.8f,%.8f] step=%lu generation=%lu",
                 cause, joint.c_str(), value, lower, upper,
                 static_cast<unsigned long>(execution_state_.step()),
                 static_cast<unsigned long>(generation_));
}

void WbJerkMpc::observeRosClock(double ros_sec,double steady_sec) {
    if (last_ros_observed_steady_sec_>0 &&
        std::abs((ros_sec-last_ros_sec_)-(steady_sec-last_ros_observed_steady_sec_))>.10) {
        ++ros_clock_jumps_;executed_history_.clear();
        RCLCPP_WARN(logger_,"[wb jerk MPC] ROS clock discontinuity; reset timestamp alignment only (count=%lu)",
            static_cast<unsigned long>(ros_clock_jumps_));
    }
    last_ros_sec_=ros_sec;last_ros_observed_steady_sec_=steady_sec;
}

void WbJerkMpc::rememberExecuted(double now_ros_sec) {
    const int n = execution_state_.state().size()/3;
    if (!n) return;
    executed_history_.push_back({now_ros_sec, execution_state_.state().head(n)});
    while (executed_history_.size() > 40) executed_history_.pop_front();
}

double WbJerkMpc::alignedCommandPosition(int i, double sample_ros_sec,
                                         double now_ros_sec, bool& aligned) const {
    aligned = false;
    if (executed_history_.size() < 2 || sample_ros_sec > now_ros_sec+0.02) return 0.0;
    if (sample_ros_sec < executed_history_.front().ros_sec) return 0.0;
    for (size_t k = 1; k < executed_history_.size(); ++k) {
        const auto& a = executed_history_[k-1];
        const auto& b = executed_history_[k];
        if (sample_ros_sec <= b.ros_sec) {
            const double dt = b.ros_sec-a.ros_sec;
            if (dt <= 0) return 0.0;
            aligned = true;
            const double alpha = std::clamp((sample_ros_sec-a.ros_sec)/dt, 0.0, 1.0);
            return a.q(i) + alpha*(b.q(i)-a.q(i));
        }
    }
    // The state sample may be newer than the last published reference;
    // use the last known q only over one controller tick.
    if (sample_ros_sec-executed_history_.back().ros_sec <= kDt) {
        aligned = true;
        return executed_history_.back().q(i);
    }
    return 0.0;
}

void WbJerkMpc::printHeartbeat(double now_sec, double steady_sec,
                               const FeedbackSnapshot& fb, const char* mode,
                               const Eigen::VectorXd* jerk) {
    if (steady_sec-last_report_steady_sec_ < 1.0) return;
    last_report_steady_sec_ = steady_sec;
    const int n = execution_state_.state().size()/3;
    RCLCPP_INFO(logger_, "[new WB jerk MPC] HEALTH mode=%s execution=%s inhibited=%d joints=%zu "
                "traj_rx=%lu solve=%lu ok=%lu adopted=%lu rejected=%lu "
                "plan_tick=%lu read=%lu "
                "slot_busy=%lu candidate_expired=%lu state_reject=%lu "
                "fallback=%lu fault_tick=%lu "
                "ref_rev=%lu plan_rev=%lu ref_pts=%zu old_plan_ticks=%lu "
                "stale_adopt=%lu "
                "qp_residual_ticks=%lu qp_refinement_retries=%lu qp_max_bound_ratio=%.7f "
                "solve_ms_last=%.2f avg=%.2f max=%.2f pipeline_ms_last=%.2f max=%.2f "
                "ros_jumps=%lu publish_gap_recovery=%lu solver_status=%d aligned_err_max=%.4f reject=%s",
                mode_==Mode::PLAN ? "PLAN" : "HOLD", mode,
                safety_blocked_, active_ ? active_->joints.size() : 0,
                (unsigned long)traj_count_, (unsigned long)solve_attempts_,
                (unsigned long)solve_success_, (unsigned long)plan_accepts_,
                (unsigned long)plan_rejects_, (unsigned long)plan_ticks_,
                (unsigned long)publish_ticks_,
                (unsigned long)candidate_deferred_solves_,
                (unsigned long)candidate_expired_,
                (unsigned long)candidate_state_rejects_,
                (unsigned long)fallback_total_ticks_,
                (unsigned long)fault_ticks_,
                (unsigned long)(active_ ? active_->id : 0),
                (unsigned long)(plan_ ? plan_->source_reference : 0),
                active_ ? active_->reference->points() : 0,
                (unsigned long)old_reference_plan_ticks_,
                (unsigned long)stale_reference_adoptions_,
                (unsigned long)qp_numeric_residual_ticks_,
                (unsigned long)qp_refinement_retries_,
                qp_max_bound_residual_ratio_,last_solve_ms_,
                solve_attempts_ ? solve_total_ms_/solve_attempts_ : 0.0,
                solve_max_ms_,last_pipeline_ms_,pipeline_max_ms_,
                static_cast<unsigned long>(ros_clock_jumps_),static_cast<unsigned long>(publish_gap_recoveries_),
                last_solver_status_,last_error_max_,last_reject_reason_.c_str());
    if (!active_ || n == 0) return;
    for (const char* joint : {"Larm2_Joint", "Rarm2_Joint"}) {
        const auto it = std::find(active_->joints.begin(), active_->joints.end(), joint);
        if (it == active_->joints.end()) continue;
        const int i = static_cast<int>(it-active_->joints.begin());
        const auto meas = fb.body_state_pos.find(joint);
        const double elapsed = now_sec-active_->start_sec;
        const double target=mode_==Mode::HOLD && hold_position_.size()==n
            ? hold_position_(i) : sample(*active_,active_->input_indices[i],std::max(0.0,elapsed));
        RCLCPP_INFO(logger_, "[new WB jerk MPC] JOINT %s ref=%.6f cmd=%.6f state=%.6f "
                    "v=%.5f a=%.4f jerk=%.3f raw_cmd_ref_err=%.5f",
                    joint, target, execution_state_.state()(i),
                    meas == fb.body_state_pos.end() ? NAN : meas->second,
                    execution_state_.state()(n+i), execution_state_.state()(2*n+i),
                    jerk && jerk->size() == n ? (*jerk)(i) : 0.0,
                    execution_state_.state()(i)-target);
    }
}



#include <algorithm>
#include <mpc_base/mpc_solver.h>

// Immutable Hessian/constraint matrices with live gradient/bounds. Fixed rho
// adaptation avoids OSQP's setup-time heuristic carrying a poor warm start
// across rolling references. This backend never mutates mpc_base.
class WbQpBackend {
public:
    void configure(const mpc_base::OsqpSolver::Settings& settings,double time_limit=.015){settings_=settings;time_limit_sec_=time_limit;requestReset();}
    bool setDimensions(int variables,int constraints){variables_=variables;rows_=constraints;return variables>0&&constraints>0;}
    bool setProblemData(const Eigen::SparseMatrix<double>&H,const Eigen::VectorXd&g,
                        const Eigen::SparseMatrix<double>&A,const Eigen::VectorXd&lower,const Eigen::VectorXd&upper){
        if(H.rows()!=variables_||A.cols()!=variables_||A.rows()!=rows_||g.size()!=variables_||lower.size()!=rows_||upper.size()!=rows_)return false;
        if(!raw_){H_=H;A_=A;}g_=g;lower_=lower;upper_=upper;return true;
    }
    void requestReset(){raw_.reset();has_finite_iterate_=false;}
    OsqpEigen::Status lastStatus()const{return status_;}
    bool hasFiniteIterate()const{return raw_&&has_finite_iterate_;}
    void setSeed(const Eigen::VectorXd&primal,const Eigen::VectorXd&dual){seed_=primal;dual_seed_=dual;}
    Eigen::VectorXd dual()const{return raw_->getDualSolution();}
    bool initialize(){
        if(!raw_){
            raw_=std::make_unique<OsqpEigen::Solver>();auto* settings=raw_->settings().get();
            settings->setVerbosity(settings_.verbosity);settings->setWarmStart(settings_.warm_start);
            settings->setMaxIteration(settings_.max_iteration);settings->setAbsoluteTolerance(settings_.abs_tolerance);settings->setRelativeTolerance(settings_.rel_tolerance);
            settings->setRho(.01);settings->setAdaptiveRho(true);settings->setAdaptiveRhoInterval(25);settings->setCheckTermination(10);
#ifdef OSQP_EIGEN_OSQP_IS_V1
            settings->getSettings()->time_limit=time_limit_sec_;
#else
            settings->setTimeLimit(time_limit_sec_);
#endif
            raw_->data()->setNumberOfVariables(variables_);raw_->data()->setNumberOfConstraints(rows_);
            if(!raw_->data()->setHessianMatrix(H_)||!raw_->data()->setGradient(g_)||!raw_->data()->setLinearConstraintsMatrix(A_)||!raw_->data()->setLowerBound(lower_)||!raw_->data()->setUpperBound(upper_)||!raw_->initSolver()){requestReset();return false;}
        }
        return true;
    }
    bool solve(Eigen::VectorXd&solution){
        status_=OsqpEigen::Status::Unsolved;
        if(!initialize())return false;
        if(!raw_->updateGradient(g_)||!raw_->updateBounds(lower_,upper_)){requestReset();return false;}
        if(seed_.size()==variables_&&dual_seed_.size()==rows_)raw_->setWarmStart(seed_,dual_seed_);
        seed_.resize(0);dual_seed_.resize(0); // otherwise stale seeds overwrite OSQP progress every tick
        if(raw_->solveProblem()!=OsqpEigen::ErrorExitFlag::NoError){requestReset();return false;}
        status_=raw_->getStatus();
        has_finite_iterate_=raw_->getSolution().allFinite()&&raw_->getDualSolution().allFinite();

        if(status_!=OsqpEigen::Status::Solved)return false;
        solution=raw_->getSolution();return solution.size()==variables_&&solution.allFinite();
    }
private:
    mpc_base::OsqpSolver::Settings settings_;
    double time_limit_sec_=.015;
    bool has_finite_iterate_=false;
    int variables_=0,rows_=0;
    OsqpEigen::Status status_=OsqpEigen::Status::Unsolved;
    Eigen::SparseMatrix<double>H_,A_;
    Eigen::VectorXd g_,lower_,upper_,seed_,dual_seed_;
    std::unique_ptr<OsqpEigen::Solver>raw_;
};

JointJerkMpc::JointJerkMpc() = default;
JointJerkMpc::~JointJerkMpc() = default;

JointBrakingModel::JointBrakingModel(double h, double qmin, double qmax,
        double vmax, double amax, double jmax) : dt_(h), jerk_limit_(jmax), acceleration_limit_(amax),
        position_lower_(qmin), position_upper_(qmax), velocity_limit_(vmax) {
    if (!(h>0 && qmin<qmax && vmax>0 && amax>0 && jmax>0) ||
        !std::isfinite(h+qmin+qmax+vmax+amax+jmax))
        throw std::invalid_argument("invalid braking limits");
    // Distinct positive discrete poles avoid an oscillatory stop. Tune only
    // the backup law, not the MPC objective. Its full trajectory is certified.
    const double gain=std::min(0.8*jmax/vmax,2.0*std::pow(amax/vmax,2));
    const double gap=std::min(0.65,2.0*h*std::sqrt(gain));
    // Keep both positive poles on comparable time scales. The previous
    // quarter-gap slow pole reserved excessive stopping travel, especially
    // for elbow/wrist joints. The same infinite-trajectory certificate below
    // still enforces physical q/v/a/j bounds for this faster backup.
    const double r1=1.0-gap, r2=1.0-gap/2.0;
    const double kv=(1-r1)*(1-r2)/(h*h);
    const double ka=(3-r1-r2-r1*r2)/(2*h);
    feedback_ << 0,-kv,-ka;
    Eigen::Matrix3d A=Eigen::Matrix3d::Identity();
    A(0,1)=h; A(0,2)=h*h/2; A(1,2)=h;
    const Eigen::Vector3d B(h*h*h/6,h*h/2,h);
    const Eigen::Matrix3d closed=A+B*feedback_;
    const Eigen::Matrix2d D=closed.bottomRightCorner<2,2>();
    Eigen::Matrix2d R;
    R << 1,1,(r1-D(0,0))/D(0,1),(r2-D(0,0))/D(0,1);
    const Eigen::Vector2d displacement=(Eigen::Matrix2d::Identity()-D).transpose()
        .fullPivLu().solve(closed.block<1,2>(0,1).transpose());
    Eigen::RowVector3d endpoint; endpoint << 1,displacement.transpose();
    const bool bounded_position=qmax-qmin<1e5;
    const auto add=[this](const Eigen::RowVector3d& c,double lo,double hi) {
        facets_.push_back({c.transpose(),lo,hi});
    };
    constexpr int rollout_steps=8;
    // Narrow joints need a finer position certificate; broad joints retain
    // the original compact domain. Both certify the entire infinite backup.
    // Compare travel with the physical stopping-distance scale V^2/A.
    const bool narrow_position=qmax-qmin<=2.5*vmax*vmax/amax;
    const int position_rollout_steps=narrow_position
        ? std::max(rollout_steps,static_cast<int>(std::ceil(.40/h))) : rollout_steps;
    constexpr double inner=0.999; // reserve for accepted QP numerical residuals
    Eigen::Matrix3d power=Eigen::Matrix3d::Identity();
    for (int k=0;k<rollout_steps;++k) {
        add(power.row(1),-inner*vmax,inner*vmax);
        add(power.row(2),-inner*amax,inner*amax);
        add(feedback_*power,-inner*jmax,inner*jmax);
        power=closed*power;
    }
    // At the end of the finite rollout, absolute modal amplitudes bound
    // every remaining tick. They decrease under the two positive poles.
    // Together with the earlier facets this is an invariant inner domain.
    const Eigen::Matrix<double,2,3> modes=R.inverse()*power.bottomRows<2>();
    for (int sign : {-1,1}) {
        add(modes.row(0)+sign*modes.row(1),-inner*vmax,inner*vmax);
        add(R(1,0)*modes.row(0)+sign*R(1,1)*modes.row(1),-inner*amax,inner*amax);
        const Eigen::RowVector2d gain_modes=feedback_.tail<2>()*R;
        add(gain_modes(0)*modes.row(0)+sign*gain_modes(1)*modes.row(1),
            -inner*jmax,inner*jmax);
    }
    if (bounded_position) {
        const Eigen::RowVector2d distance_modes=displacement.transpose()*R;
        Eigen::Matrix3d position_power=Eigen::Matrix3d::Identity();
        int position_steps=0;
        // A very short modal certificate can create an immovable corner at
        // q_min/q_max. Extend only the position rollout until inward jerk has
        // room at every tail facet. Velocity/a/j already have an infinite tail
        // certificate at rollout_steps, so the complete domain stays invariant.
        for (;;) {
            const auto position_modes=(R.inverse()*position_power.bottomRows<2>()).eval();
            double inward_margin=std::numeric_limits<double>::infinity();
            for (int s1:{-1,1}) for (int s2:{-1,1}) {
                const Eigen::RowVector3d row=endpoint+s1*distance_modes(0)*position_modes.row(0)+
                                                     s2*distance_modes(1)*position_modes.row(1);
                inward_margin=std::min(inward_margin,(row*B)(0));
            }
            if (position_steps>=position_rollout_steps && inward_margin>0.05*(endpoint*B)(0)) {
                for (int s1:{-1,1}) for (int s2:{-1,1})
                    add(endpoint+s1*distance_modes(0)*position_modes.row(0)+
                                 s2*distance_modes(1)*position_modes.row(1),qmin,qmax);
                break;
            }
            if (position_steps++>=256) throw std::invalid_argument("braking response too slow for joint limits");
            add(position_power.row(0),qmin,qmax);
            position_power=closed*position_power;
        }
    }
    reduceBrakingFacets(facets_,qmin,qmax,vmax,amax);

}

bool JointBrakingModel::certifiesPosition(double lower,double upper) const noexcept {
    return position_upper_-position_lower_<1e5 && position_lower_>=lower && position_upper_<=upper;
}
bool JointBrakingModel::certifiesDerivatives(double velocity,double acceleration) const noexcept {
    return velocity_limit_<=velocity && acceleration_limit_<=acceleration;
}

double JointBrakingModel::jerk(const Eigen::Vector3d& x,bool& feasible) const {
    const double h=dt_;
    Eigen::Vector3d baseline(x(0)+h*x(1)+0.5*h*h*x(2),x(1)+h*x(2),x(2));
    const Eigen::Vector3d B(h*h*h/6,0.5*h*h,h);
    double lo=-jerk_limit_,hi=jerk_limit_;
    for (const auto& facet:facets_) {
        const double b=facet.coefficients.dot(baseline),c=facet.coefficients.dot(B);
        if (std::abs(c)<1e-14) {
            if (b<facet.lower-1e-10 || b>facet.upper+1e-10) {lo=1;hi=-1;break;}
        } else {
            const double p=(facet.lower-b)/c,q=(facet.upper-b)/c;
            lo=std::max(lo,std::min(p,q));hi=std::min(hi,std::max(p,q));
        }
    }
    feasible=x.allFinite() && lo<=hi+1e-8;
    // Finish in exactly two ticks whenever that sequence fits the same
    // domain. Otherwise request proportional deceleration and project only
    // this analytic fallback jerk into the invariant next-state interval.
    const double first=-x(1)/(h*h)-1.5*x(2)/h;
    const double second=x(1)/(h*h)+0.5*x(2)/h;
    if (feasible && first>=lo && first<=hi && std::abs(second)<=jerk_limit_) {
        Eigen::Vector3d next=baseline+B*first;
        Eigen::Vector3d stop(next(0)+h*next(1)+0.5*h*h*next(2)+h*h*h/6*second,
            next(1)+h*next(2)+0.5*h*h*second,next(2)+h*second);
        bool safe=true;
        for (const auto& f:facets_) {
            const double value=f.coefficients.dot(stop);
            safe &= value>=f.lower-1e-10 && value<=f.upper+1e-10;
        }
        if (safe) return first;
    }
    const double desired=(limited(-4*x(1),acceleration_limit_)-x(2))/h;
    if (feasible) return std::clamp(desired,lo,std::max(lo,hi));
    // An externally initialized/outside-domain state can still make progress
    // toward the domain. The publisher independently checks physical limits.
    return limited(desired,jerk_limit_);
}

void JointJerkMpc::configure(const JointJerkMpcConfig& c) {
    const int n=static_cast<int>(c.jerk_lower.size()),nx=3*n,N=c.horizon;
    if(n<=0||N<=0||c.dt<=0||c.jerk_upper.size()!=n||c.state_lower.size()!=nx||c.state_upper.size()!=nx||
       !std::isfinite(c.solve_time_limit_sec)||c.solve_time_limit_sec<=0)
        throw std::invalid_argument("invalid joint jerk QP dimensions");
    const double h=c.dt;
    dimensions_=n;horizon_=N;model_dt_=h;solve_time_limit_sec_=c.solve_time_limit_sec;
    state_scale_.resize(nx);jerk_scale_.resize(n);
    Eigen::MatrixXd A=Eigen::MatrixXd::Identity(nx,nx),B=Eigen::MatrixXd::Zero(nx,n);
    for(int i=0;i<n;++i){
        A(i,n+i)=h;A(i,2*n+i)=.5*h*h;A(n+i,2*n+i)=h;
        B(i,i)=h*h*h/6;B(n+i,i)=.5*h*h;B(2*n+i,i)=h;
        const bool bounded=c.state_upper(i)-c.state_lower(i)<1e5;
        state_scale_(i)=bounded?std::max({1.0,std::abs(c.state_lower(i)),std::abs(c.state_upper(i))}):1.0;
        state_scale_(n+i)=c.state_upper(n+i);state_scale_(2*n+i)=c.state_upper(2*n+i);
        jerk_scale_(i)=std::min({-c.jerk_lower(i),c.jerk_upper(i),c.state_upper(2*n+i)/h});
    }
    A=state_scale_.cwiseInverse().asDiagonal()*A*state_scale_.asDiagonal();
    B=state_scale_.cwiseInverse().asDiagonal()*B*jerk_scale_.asDiagonal();
    model_A_=A;model_B_=B;
    Eigen::VectorXd Q=Eigen::VectorXd::Zero(nx),Qt=Q,R=Eigen::VectorXd::Constant(n,std::max(1e-10,c.jerk_weight)).cwiseProduct(jerk_scale_.array().square().matrix());
    for(int i=0;i<n;++i){
        Q(i)=c.position_weight*state_scale_(i)*state_scale_(i);
        Q(n+i)=c.velocity_weight*state_scale_(n+i)*state_scale_(n+i);
        Q(2*n+i)=c.acceleration_weight*state_scale_(2*n+i)*state_scale_(2*n+i);
        Qt(i)=c.terminal_position_weight*state_scale_(i)*state_scale_(i);Qt(n+i)=Q(n+i);Qt(2*n+i)=Q(2*n+i);
    }
    const double cost_scale=std::max({1.0,Q.maxCoeff(),Qt.maxCoeff(),R.maxCoeff()});Q/=cost_scale;Qt/=cost_scale;R/=cost_scale;
    const int states=nx*N,controls=n*N;
    q_weights_.resize(states);r_weights_.resize(controls);
    prediction_F_.resize(states,nx);prediction_G_=Eigen::MatrixXd::Zero(states,controls);
    Eigen::MatrixXd F=Eigen::MatrixXd::Identity(nx,nx),G=Eigen::MatrixXd::Zero(nx,controls);
    for(int k=0;k<N;++k){
        F=(A*F).eval();G=(A*G).eval();G.block(0,k*n,nx,n)=B;
        prediction_F_.middleRows(k*nx,nx)=F;prediction_G_.middleRows(k*nx,nx)=G;
        q_weights_.segment(k*nx,nx)=k==N-1?Qt:Q;r_weights_.segment(k*n,n)=R;
    }
    // An invertible change of variables uses the next normalized acceleration
    // instead of jerk. U_jerk = K*U_accel + L*x0; the objective and every
    // physical constraint are unchanged. This avoids cumulative acceleration
    // columns and improves conditioning when a rolling reference is abrupt.
    jerk_transform_=Eigen::MatrixXd::Zero(controls,controls);
    jerk_offset_=Eigen::MatrixXd::Zero(controls,nx);
    for(int k=0;k<N;++k)for(int i=0;i<n;++i){
        const double ratio=state_scale_(2*n+i)/(h*jerk_scale_(i));
        jerk_transform_(k*n+i,k*n+i)=ratio;
        if(k>0)jerk_transform_(k*n+i,(k-1)*n+i)=-ratio;
        else jerk_offset_(i,2*n+i)=-ratio;
    }
    prediction_F_+=(prediction_G_*jerk_offset_).eval();
    prediction_G_=(prediction_G_*jerk_transform_).eval();
    for(int row=0;row<states;++row)for(int col=0;col<controls;++col)
        if(std::abs(prediction_G_(row,col))<1e-14)prediction_G_(row,col)=0;
    const Eigen::SparseMatrix<double> sparse_G=prediction_G_.sparseView();
    const Eigen::SparseMatrix<double> sparse_K=jerk_transform_.sparseView();
    Eigen::SparseMatrix<double> weighted_G=sparse_G;
    for(int k=0;k<weighted_G.outerSize();++k)
        for(Eigen::SparseMatrix<double>::InnerIterator it(weighted_G,k);it;++it)it.valueRef()*=q_weights_(it.row());
    hessian_=2.0*(sparse_G.transpose()*weighted_G);
    Eigen::SparseMatrix<double> weighted_K=sparse_K;
    for(int k=0;k<weighted_K.outerSize();++k)
        for(Eigen::SparseMatrix<double>::InnerIterator it(weighted_K,k);it;++it)it.valueRef()*=r_weights_(it.row());
    hessian_+=2.0*(sparse_K.transpose()*weighted_K);
    hessian_.makeCompressed();
    std::vector<Eigen::Triplet<double>> facet_entries;
    std::vector<double> facet_lower,facet_upper;
    warm_braking_models_.clear();facet_counts_.clear();
    for(int i=0;i<n;++i){
        const JointBrakingModel model=c.braking_models.empty()?JointBrakingModel(h,c.state_lower(i),c.state_upper(i),c.state_upper(n+i),c.state_upper(2*n+i),std::min(-c.jerk_lower(i),c.jerk_upper(i))):c.braking_models.at(i);
        warm_braking_models_.push_back(model);facet_counts_.push_back(model.facets().size());
        // A terminal invariant set supplies a safe infinite continuation.
        // Imposing the same conservative backup domain at EVERY state was
        // unnecessarily blocking physically feasible intermediate motion.
        const int k=N-1;
        for(const auto& f:model.facets()){
            Eigen::Vector3d coeff=f.coefficients.cwiseProduct(Eigen::Vector3d(state_scale_(i),state_scale_(n+i),state_scale_(2*n+i)));
            const double scale=std::max({1e-4,f.lower>-1e20?std::abs(f.lower):0.0,f.upper<1e20?std::abs(f.upper):0.0,coeff.cwiseAbs().maxCoeff()});
            // The braking domain already has a 0.1% physical reserve. A
            // further uniform erosion of coupled facets is not invariant and
            // can create contradictory bounds at otherwise feasible states.
            double buffer=1e-7;
            if(std::abs(f.coefficients(0))>1e-14){
                const Eigen::Vector3d input(h*h*h/6,.5*h*h,h);
                const double authority=std::min(jerk_scale_(i),c.state_upper(2*n+i)/h);
                buffer=std::min(buffer,.5*std::abs(f.coefficients.dot(input))*authority/scale);
            }
            const int row=facet_lower.size();facet_lower.push_back(f.lower>-1e20?f.lower/scale+buffer:-1e30);facet_upper.push_back(f.upper<1e20?f.upper/scale-buffer:1e30);
            for(int j=0;j<3;++j)if(std::abs(coeff(j))>1e-14)facet_entries.emplace_back(row,k*nx+j*n+i,coeff(j)/scale);
        }
    }
    Eigen::SparseMatrix<double> extra(facet_lower.size(),states);extra.setFromTriplets(facet_entries.begin(),facet_entries.end());
    const Eigen::SparseMatrix<double> condensed_extra=extra*sparse_G;
    extra_offset_=extra*prediction_F_;
    const int rows=states+controls+static_cast<int>(facet_lower.size());
    std::vector<Eigen::Triplet<double>> entries;
    for(int k=0;k<sparse_G.outerSize();++k)
        for(Eigen::SparseMatrix<double>::InnerIterator it(sparse_G,k);it;++it)entries.emplace_back(it.row(),it.col(),it.value());
    for(int k=0;k<sparse_K.outerSize();++k)
        for(Eigen::SparseMatrix<double>::InnerIterator it(sparse_K,k);it;++it)entries.emplace_back(states+it.row(),it.col(),it.value());
    for(int k=0;k<condensed_extra.outerSize();++k)
        for(Eigen::SparseMatrix<double>::InnerIterator it(condensed_extra,k);it;++it)entries.emplace_back(states+controls+it.row(),it.col(),it.value());
    constraints_.resize(rows,controls);constraints_.setFromTriplets(entries.begin(),entries.end());
    lower_.resize(rows);upper_.resize(rows);
    for(int k=0;k<N;++k){
        lower_.segment(k*nx,nx)=c.state_lower.cwiseQuotient(state_scale_);upper_.segment(k*nx,nx)=c.state_upper.cwiseQuotient(state_scale_);
        // Physical bounds hold throughout the prediction. Only the terminal
        // rows already certified by the braking domain can be redundant.
        if(k==N-1)for(int i=0;i<n;++i){
            const auto& domain=warm_braking_models_[i];
            if(domain.certifiesPosition(c.state_lower(i),c.state_upper(i))){lower_(k*nx+i)=-1e30;upper_(k*nx+i)=1e30;}
            if(domain.certifiesDerivatives(std::min(-c.state_lower(n+i),c.state_upper(n+i)),
                                           std::min(-c.state_lower(2*n+i),c.state_upper(2*n+i)))){
                lower_(k*nx+n+i)=lower_(k*nx+2*n+i)=-1e30;
                upper_(k*nx+n+i)=upper_(k*nx+2*n+i)=1e30;
            }
        }
        lower_.segment(states+k*n,n)=.999*c.jerk_lower.cwiseQuotient(jerk_scale_);upper_.segment(states+k*n,n)=.999*c.jerk_upper.cwiseQuotient(jerk_scale_);
    }
    lower_.tail(facet_lower.size())=Eigen::Map<Eigen::VectorXd>(facet_lower.data(),facet_lower.size());
    upper_.tail(facet_upper.size())=Eigen::Map<Eigen::VectorXd>(facet_upper.data(),facet_upper.size());
    auto candidate=std::make_unique<WbQpBackend>();
    mpc_base::OsqpSolver::Settings settings;settings.max_iteration=10000;settings.abs_tolerance=1e-4;settings.rel_tolerance=1e-4;settings.warm_start=true;settings.verbosity=false;
    candidate->configure(settings,solve_time_limit_sec_);candidate->setDimensions(controls,rows);
    if(!candidate->setProblemData(hessian_,Eigen::VectorXd::Zero(controls),constraints_,lower_,upper_)||
       !candidate->initialize())throw std::runtime_error("WB QP factorization failed");
    solver_=std::move(candidate);
    previous_states_.resize(0,0);previous_inputs_.resize(0,0);previous_reference_.resize(0,0);previous_dual_.resize(0);
}

void JointJerkMpc::setIterationLimit(int iterations,double absolute,double relative){
    if(!solver_||iterations<=0||absolute<=0||relative<=0)throw std::invalid_argument("invalid QP settings");
    mpc_base::OsqpSolver::Settings settings;settings.max_iteration=iterations;settings.abs_tolerance=absolute;settings.rel_tolerance=relative;solver_->configure(settings,solve_time_limit_sec_);
}

JointJerkMpc::SolveResult JointJerkMpc::solve(const Eigen::VectorXd& x0,
        const Eigen::MatrixXd& ref,const Eigen::MatrixXd& uref,Eigen::MatrixXd& xout,Eigen::MatrixXd& uout) {
    if(!solver_)throw std::logic_error("joint jerk MPC not configured");
    const int n=dimensions_,nx=3*n,N=horizon_,states=nx*N,controls=n*N;
    if(x0.size()!=nx||ref.rows()!=nx||ref.cols()!=N||uref.rows()!=n||uref.cols()!=N)
        return {false,static_cast<int>(mpc_base::MpcStatus::kDimensionMismatch),0};
    const Eigen::VectorXd scaled_state=x0.cwiseQuotient(state_scale_);
    const Eigen::MatrixXd scaled_reference=state_scale_.cwiseInverse().asDiagonal()*ref,scaled_jerk=jerk_scale_.cwiseInverse().asDiagonal()*uref;
    const Eigen::VectorXd free_states=prediction_F_*scaled_state;
    const Eigen::VectorXd free_jerks=jerk_offset_*scaled_state;
    const Eigen::VectorXd error=free_states-Eigen::Map<const Eigen::VectorXd>(scaled_reference.data(),states);
    const Eigen::VectorXd gradient=2*(prediction_G_.transpose()*q_weights_.cwiseProduct(error)+jerk_transform_.transpose()*r_weights_.cwiseProduct(free_jerks-Eigen::Map<const Eigen::VectorXd>(scaled_jerk.data(),controls)));
    Eigen::VectorXd lower=lower_,upper=upper_;
    lower.head(states)-=free_states;upper.head(states)-=free_states;
    lower.segment(states,controls)-=free_jerks;upper.segment(states,controls)-=free_jerks;
    const Eigen::VectorXd offset=extra_offset_*scaled_state;
    lower.tail(offset.size())-=offset;upper.tail(offset.size())-=offset;
    // Shift a successfully predicted sequence by the actually executed steps.
    // This seeds the optimization; it never splices or rewrites x_exec.
    int shift=-1;
    if(previous_states_.rows()==nx)for(int k=0;k<N;++k)
        if((previous_states_.col(k)-x0).cwiseAbs().maxCoeff()<1e-7){shift=k+1;break;}
    Eigen::MatrixXd seed_inputs(n,N);Eigen::VectorXd seed_state=x0;
    for(int k=0;k<N;++k){
        Eigen::VectorXd u(n);
        if(shift>=0&&k+shift<N)u=previous_inputs_.col(k+shift);
        else for(int i=0;i<n;++i){bool feasible;u(i)=warm_braking_models_[i].jerk(Eigen::Vector3d(seed_state(i),seed_state(n+i),seed_state(2*n+i)),feasible);}
        seed_state=MpcExecutorState::integrated(seed_state,u,model_dt_);
        seed_inputs.col(k)=seed_state.tail(n).cwiseQuotient(state_scale_.tail(n));
    }
    Eigen::VectorXd dual_seed=Eigen::VectorXd::Zero(lower_.size());
    bool similar=shift>=0&&previous_dual_.size()==dual_seed.size();
    if(similar)for(int k=0;k+shift<N;++k)
        similar&=(state_scale_.cwiseInverse().asDiagonal()*(previous_reference_.col(k+shift)-ref.col(k))).cwiseAbs().maxCoeff()<.05;
    if(similar){
        for(int k=0;k+shift<N;++k){
            dual_seed.segment(k*nx,nx)=previous_dual_.segment((k+shift)*nx,nx);
            dual_seed.segment(states+k*n,n)=previous_dual_.segment(states+(k+shift)*n,n);
        }
        // Terminal facets refer to a NEW terminal time after shifting, so
        // their previous duals do not correspond to the shifted problem.
    }
    // A finite iterate from a deadline-limited first solve is an optimizer
    // warm start, never a command. Preserve it across ticks until convergence;
    // repeatedly replacing it with the same cold brake seed caused startup
    // starvation. A shifted successful suffix remains the preferred seed.
    if((shift>=0 && solver_->lastStatus()==OsqpEigen::Status::Solved) || !solver_->hasFiniteIterate())
        solver_->setSeed(Eigen::Map<const Eigen::VectorXd>(seed_inputs.data(),controls),dual_seed);
    Eigen::VectorXd solution;constexpr int retries=0;
    // One attempt within the publisher's reserved execution budget. A second
    // full time-limit attempt used to produce successful but unusably late
    // plans (up to 160 ms versus a 120-ms candidate lifetime).
    const bool solved=solver_->setProblemData(hessian_,gradient,constraints_,lower,upper)&&solver_->solve(solution);
    mpc_base::MpcStatus status=mpc_base::MpcStatus::kSuccess;
    if(!solved){
        switch(solver_->lastStatus()){
        case OsqpEigen::Status::PrimalInfeasible:case OsqpEigen::Status::PrimalInfeasibleInaccurate:
        case OsqpEigen::Status::DualInfeasible:case OsqpEigen::Status::DualInfeasibleInaccurate:status=mpc_base::MpcStatus::kInfeasible;break;
        case OsqpEigen::Status::MaxIterReached:status=mpc_base::MpcStatus::kMaxIterations;break;
        default:status=mpc_base::MpcStatus::kSolverError;
        }
        if(solver_->lastStatus()!=OsqpEigen::Status::MaxIterReached&&
           solver_->lastStatus()!=OsqpEigen::Status::SolvedInaccurate&&
           solver_->lastStatus()!=OsqpEigen::Status::TimeLimitReached)solver_->requestReset();
        return {false,static_cast<int>(status),retries};
    }
    const Eigen::VectorXd states_opt=free_states+prediction_G_*solution;
    xout=state_scale_.asDiagonal()*Eigen::Map<const Eigen::MatrixXd>(states_opt.data(),nx,N);
    const Eigen::VectorXd jerk_solution=free_jerks+jerk_transform_*solution;
    uout=jerk_scale_.asDiagonal()*Eigen::Map<const Eigen::MatrixXd>(jerk_solution.data(),n,N);
    previous_states_=xout;previous_inputs_=uout;previous_reference_=ref;previous_dual_=solver_->dual();
    return {true,static_cast<int>(status),retries};
}

void MpcExecutorState::initialize(Eigen::VectorXd initial_state) {
    if (initial_state.size()==0 || initial_state.size()%3 || !initial_state.allFinite())
        throw std::invalid_argument("invalid MPC initial execution state");
    state_=std::move(initial_state);
    step_=0;
}
void MpcExecutorState::clear() noexcept {
    state_.resize(0);
    step_=0;
}
Eigen::VectorXd MpcExecutorState::integrated(
        const Eigen::VectorXd& x, const Eigen::VectorXd& jerk, double h) {
    const int n=static_cast<int>(jerk.size());
    if (n<=0 || x.size()!=3*n || !x.allFinite() ||
        !jerk.allFinite() || !std::isfinite(h) || h<=0)
        throw std::invalid_argument("invalid MPC integration step");
    Eigen::VectorXd next=x;
    next.head(n) += h*x.segment(n,n)+0.5*h*h*x.tail(n)+(h*h*h/6.0)*jerk;
    next.segment(n,n) += h*x.tail(n)+0.5*h*h*jerk;
    next.tail(n) += h*jerk;
    return next;
}
void MpcExecutorState::advance(const Eigen::VectorXd& jerk, double h) {
    state_=integrated(state_,jerk,h);
    ++step_;
}


#include <algorithm>

TrajectoryReference::TrajectoryReference(std::vector<double> times,
        Eigen::MatrixXd positions, std::vector<double> velocity_limits,
        double extension_sec, std::vector<bool> linear_joints)
    : times_(std::move(times)),positions_(std::move(positions)),
      linear_joints_(std::move(linear_joints)),
      velocity_limits_(std::move(velocity_limits)),extension_sec_(extension_sec) {
    if (times_.empty() || positions_.cols()!=static_cast<int>(times_.size()) ||
        positions_.rows()!=static_cast<int>(velocity_limits_.size()) ||
        !positions_.allFinite() || !std::isfinite(extension_sec_) || extension_sec_<=0)
        throw std::invalid_argument("invalid reference shape");
    double previous=-std::numeric_limits<double>::infinity();
    for (double time:times_) {
        if (!std::isfinite(time) || time<=previous)
            throw std::invalid_argument("nonmonotonic reference times");
        previous=time;
    }
    if (linear_joints_.empty()) linear_joints_.assign(positions_.rows(),false);
    if (linear_joints_.size()!=static_cast<size_t>(positions_.rows()))
        throw std::invalid_argument("invalid interpolation flags");
    const int count=static_cast<int>(times_.size());
    node_slopes_=Eigen::MatrixXd::Zero(positions_.rows(),count);
    if (count<2) return;
    // Fritsch-Butland harmonic slope formula: interpolate every trusted
    // upstream position without introducing overshoot in monotone intervals.
    for (int joint=0;joint<positions_.rows();++joint) {
        if (linear_joints_[joint]) continue;
        std::vector<double> h(count-1),d(count-1);
        for (int k=0;k<count-1;++k) {
            h[k]=times_[k+1]-times_[k];
            d[k]=(positions_(joint,k+1)-positions_(joint,k))/h[k];
        }
        if (count==2) {
            node_slopes_(joint,0)=d[0];
            // The last point is followed by a stationary target.
            node_slopes_(joint,1)=0.0;
            continue;
        }
        const auto endpoint=[](double h0,double h1,double d0,double d1){
            const double trial=((2*h0+h1)*d0-h0*d1)/(h0+h1);
            if (trial*d0<=0) return 0.0;
            if (d0*d1<0 && std::abs(trial)>3*std::abs(d0)) return 3*d0;
            return trial;
        };
        node_slopes_(joint,0)=endpoint(h[0],h[1],d[0],d[1]);
        for (int k=1;k<count-1;++k) {
            if (d[k-1]*d[k]<=0) continue;
            const double w1=2*h[k]+h[k-1],w2=h[k]+2*h[k-1];
            node_slopes_(joint,k)=(w1+w2)/(w1/d[k-1]+w2/d[k]);
        }
        // Match the static tail at the endpoint (C1 extension).
        node_slopes_(joint,count-1)=0.0;
    }
}

double TrajectoryReference::sample(std::size_t i,double t) const {
    return kinematics(i,t).q;
}

TrajectoryReference::Sample TrajectoryReference::kinematics(std::size_t i,double t) const {
    if (i>=static_cast<size_t>(positions_.rows()) || !std::isfinite(t))
        throw std::out_of_range("invalid reference sample");
    const int row=static_cast<int>(i);
    if (times_.size()==1 || t>=times_.back())
        return {positions_(row,static_cast<int>(times_.size()-1)),0,0,0};
    if (t<times_.front()) return {positions_(row,0),0,0,0};
    const auto next=std::upper_bound(times_.begin(),times_.end(),t);
    const size_t k=std::min(static_cast<size_t>(next-times_.begin()-1),times_.size()-2);
    const double h=times_[k+1]-times_[k];
    const double z=std::clamp((t-times_[k])/h,0.0,1.0);
    const double q0=positions_(row,static_cast<int>(k));
    const double q1=positions_(row,static_cast<int>(k+1));
    const double slope=(q1-q0)/h;
    if (linear_joints_[i]) return {q0+(q1-q0)*z,slope,0,0};
    const double m0=node_slopes_(row,static_cast<int>(k));
    const double m1=node_slopes_(row,static_cast<int>(k+1));
    const double c2=3*slope-2*m0-m1;
    const double c3=m0+m1-2*slope;
    const double q=q0+h*(m0*z+c2*z*z+c3*z*z*z);
    const double v=m0+2*c2*z+3*c3*z*z;
    const double a=(2*c2+6*c3*z)/h;
    const double jerk=6*c3/(h*h);
    return {q,v,a,jerk};
}

Eigen::MatrixXd ReferenceSampler::positions(const TrajectoryReference& reference,
        const std::vector<std::size_t>& indices,double elapsed_sec,int horizon,
        double dt,const Eigen::VectorXd& correction,const Eigen::VectorXd& current_position) {
    const int dim=static_cast<int>(indices.size());
    if (horizon<=0 || dt<=0 || correction.size()!=dim ||
        current_position.size()!=dim || !current_position.allFinite())
        throw std::invalid_argument("invalid reference window");
    Eigen::MatrixXd window=Eigen::MatrixXd::Zero(3*dim,horizon);
    for (int k=0;k<horizon;++k) for (int i=0;i<dim;++i) {
        const auto p=reference.kinematics(indices[i],elapsed_sec+(k+1)*dt);
        window(i,k)=p.q;window(dim+i,k)=p.v;
    }
    return window;
}
