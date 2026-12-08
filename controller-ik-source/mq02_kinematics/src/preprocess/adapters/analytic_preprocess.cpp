#include "preprocess/adapters/analytic_preprocess.h"
#include "solver/analytic_ik/analytic_types.h"
#include "common/config/analytic_ik_config.h"
#include "log_manager.h"
#include "common/analytic_feedback_geometry.h"
namespace ik {
namespace {

bool poseHasNaN(const DecodedPose& pose)
{
    return std::isnan(pose.position.x) ||
           std::isnan(pose.position.y) ||
           std::isnan(pose.position.z) ||
           std::isnan(pose.orientation.x) ||
           std::isnan(pose.orientation.y) ||
           std::isnan(pose.orientation.z) ||
           std::isnan(pose.orientation.w);
}

bool poseOrientationHasNaN(const DecodedPose& pose)
{
    return std::isnan(pose.orientation.x) ||
           std::isnan(pose.orientation.y) ||
           std::isnan(pose.orientation.z) ||
           std::isnan(pose.orientation.w);
}

bool validTeacherHandPose(const DecodedPose& pose)
{
    const auto& p = pose.position;
    const auto& q = pose.orientation;
    const double scale = std::hypot(std::hypot(q.x, q.y), std::hypot(q.z, q.w));
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
           std::isfinite(scale) && scale > 0.0;
}

Eigen::Matrix4f makeNaNMatrix()
{
    return Eigen::Matrix4f::Constant(std::numeric_limits<float>::quiet_NaN());
}

Eigen::Matrix4f makeMatrix4f(const std::array<float, 16>& values)
{
    Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t col = 0; col < 4; ++col) {
            matrix(row, col) = values[row * 4 + col];
        }
    }
    return matrix;
}

}  // namespace

void AnalyticPreprocess::configure()
{
    store().registerStream("primary");
    store().registerStream("model");
    for (const auto& id : {"analytic/body", "primary/gripper", "model/gripper"}) store().registerFeedback(id);
    store().registerSolver(requirements("analytic", {"analytic/body", "primary/gripper", "model/gripper"}));
}

bool AnalyticPreprocess::gripperPending(std::size_t source) const
{
    return store().feedbackView(gripperChannel(source)).sequence > events_[source].consumed_gripper;
}

bool AnalyticPreprocess::waitForTargetPoseUntil(std::chrono::steady_clock::time_point deadline)
{
    auto lock = store().lockInputs();
    return target_pose_condition_.wait_until(lock, deadline, [this] {
        if (!target_pose_reception_enabled_) return false;
        for (std::size_t source = 0; source < events_.size(); ++source) {
            const auto target = store().lastTarget(sourceName(source));
            if (target && store().pending(sourceName(source)) &&
                target->sequence != events_[source].attempted_pose) return true;
        }
        // Missing windows/feedback retry on the normal loop deadline; only a
        // new pose bypasses that wait, so an incomplete window cannot busy-spin.
        return false;
    });
}

bool AnalyticPreprocess::selectTarget(TargetPoseSnapshot& snapshot, Preprocess::PreparedFrame& selected,
                                     Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now)
{
    auto lock = store().lockInputs();
    for (std::size_t n = 0; n < events_.size(); ++n) {
        const auto source = (next_source_ + n) % events_.size();
        auto& events = events_[source];
        if (!store().pending(sourceName(source))) {
            // A ready gripper from the next source gets its own output turn;
            // a deferred one must not block the other source's pose.
            if (gripperPending(source) && !events.gripper_pose_window.deferGripper(
                    std::chrono::steady_clock::now())) return false;
            continue;
        }
        events.attempted_pose = store().lastTarget(sourceName(source))->sequence;
        auto window = store().takePrepared(sourceName(source), "analytic", ros_now, steady_now);
        if (window.status != Preprocess::Status::Ready) continue;
        selected = std::move(window.frame);
        const auto& target = *frameValue<PoseRecord>(selected.targets[selected.anchor_offset].data);
        snapshot.from_model = source == 1;
        snapshot.source_stamp = target.source_stamp;
        snapshot.resync_required = events.stream_history.takeResyncRequest();
        snapshot.arm_history_interrupted = return_gate_events_enabled_
            ? events.arm_history.take() : std::array<bool, 2>{{false, false}};
        snapshot.received_at = target.received_at;
        snapshot.target_poses = target.poses;
        snapshot.arm_pose_valid = {{target.pose_valid[0], target.pose_valid[1]}};
        snapshot.raw_hand_positions = target.raw_hand_positions;
        snapshot.waist_orientation_valid = target.pose_valid[2];
        snapshot.waist_height_valid = target.waist_height_valid;
        snapshot.waist_height = target.waist_height;
        const auto& gripper = selected.feedback[1 + source];
        if (!gripper.history.empty()) snapshot.target_gripper = *frameValue<Eigen::Vector2f>(gripper.history.front().data);
        events.consumed_gripper = gripper.sequence;
        next_source_ = (source + 1) % events_.size();
        return true;
    }
    return false;
}

bool AnalyticPreprocess::takeTargetPose(TargetPoseSnapshot& snapshot)
{
    Preprocess::PreparedFrame selected;
    return selectTarget(snapshot, selected, 0, 0);
}

void AnalyticPreprocess::discardTargetPose()
{
    auto lock = store().lockInputs();
    for (std::size_t source = 0; source < events_.size(); ++source) {
        store().discard(sourceName(source));
        auto& events = events_[source];
        events.gripper_pose_window.clear();
        events.stream_history.clear();
        events.jump = {};
        if (return_gate_events_enabled_) events.arm_history.clear();
    }
}

bool AnalyticPreprocess::setTargetPoseReceptionEnabled(bool enabled)
{
    auto lock = store().lockInputs();
    if (target_pose_reception_enabled_ == enabled) return false;
    target_pose_reception_enabled_ = enabled;
    if (enabled) target_pose_reception_started_at_ = std::chrono::steady_clock::now();
    for (std::size_t source = 0; source < events_.size(); ++source) {
        store().discard(sourceName(source));
        events_[source].stream_history.clear();
        events_[source].jump = {};
        if (return_gate_events_enabled_) events_[source].arm_history.clear();
    }
    return true;
}

void AnalyticPreprocess::configureTargetPoseResync(double timeout_sec)
{
    if (!std::isfinite(timeout_sec) || timeout_sec <= 0.0) {
        throw std::invalid_argument("target_pose_resync_timeout_sec must be finite and positive");
    }
    auto lock = store().lockInputs();
    target_pose_resync_timeout_sec_ = timeout_sec;
}

bool AnalyticPreprocess::bodyFromView(const Preprocess::FeedbackView& view,
                                     BodyStateSnapshot& snapshot, bool require_latest_valid)
{
    if (!view.latest_complete || (require_latest_valid && !view.latest_message_valid)) return false;
    snapshot = *frameValue<BodyStateSnapshot>(view.latest_complete->data);
    snapshot.latest_message_valid = view.latest_message_valid;
    return true;
}

bool AnalyticPreprocess::getBodyStateSnapshot(BodyStateSnapshot& snapshot, bool require_latest_valid)
{
    return bodyFromView(store().feedbackView("analytic/body"), snapshot, require_latest_valid);
}

bool AnalyticPreprocess::takeTargetGripper(Eigen::Vector2f& value)
{
    bool from_model = false;
    return takeTargetGripper(value, from_model);
}

bool AnalyticPreprocess::takeTargetGripper(Eigen::Vector2f& value, bool& from_model)
{
    auto lock = store().lockInputs();
    for (std::size_t n = 0; n < events_.size(); ++n) {
        const auto source = (next_source_ + n) % events_.size();
        auto& events = events_[source];
        if (!gripperPending(source) || events.gripper_pose_window.deferGripper(
                std::chrono::steady_clock::now())) continue;
        const auto view = store().feedbackView(gripperChannel(source));
        value = *frameValue<Eigen::Vector2f>(view.history.front().data);
        from_model = source == 1;
        events.consumed_gripper = view.sequence;
        next_source_ = (source + 1) % events_.size();
        return true;
    }
    return false;
}

bool AnalyticPreprocess::getInitialBodyState(Eigen::VectorXf& waist_joint_state,
                                           Eigen::VectorXf& left_joint_state,
                                           Eigen::VectorXf& right_joint_state)
{
    BodyStateSnapshot snapshot;
    if (!getBodyStateSnapshot(snapshot, false)) return false;
    waist_joint_state = snapshot.qpos.segment(START_IDX_WAIST, SIZE_WAIST);
    left_joint_state = snapshot.qpos.segment(START_IDX_LEFT_ARM, SIZE_LEFT_ARM);
    right_joint_state = snapshot.qpos.segment(START_IDX_RIGHT_ARM, SIZE_RIGHT_ARM);
    return true;
}

bool AnalyticPreprocess::getCurrentBodyState(Eigen::VectorXf& waist_joint_state,
                                           Eigen::VectorXf& left_joint_state,
                                           Eigen::VectorXf& right_joint_state)
{
    return getInitialBodyState(waist_joint_state, left_joint_state, right_joint_state);
}

Eigen::Matrix4f AnalyticPreprocess::poseToMatrix4f(const DecodedPose& pose)
{
    // 提取四元数 (geometry_msgs::Pose 中 orientation 顺序是 x, y, z, w)
    Eigen::Quaternionf q(
        static_cast<float>(pose.orientation.w),
        static_cast<float>(pose.orientation.x),
        static_cast<float>(pose.orientation.y),
        static_cast<float>(pose.orientation.z)
    );
    q.normalize();

    // 构建4x4齐次变换矩阵
    Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
    matrix.block<3, 3>(0, 0) = q.toRotationMatrix();
    matrix(0, 3) = static_cast<float>(pose.position.x);
    matrix(1, 3) = static_cast<float>(pose.position.y);
    matrix(2, 3) = static_cast<float>(pose.position.z);

    return matrix;
}

void AnalyticPreprocess::loadTargetPoseTransforms(const std::array<std::string, 3>& configYamlPaths)
{
    const std::array<Eigen::Matrix4f, 3> fallback = {
        makeMatrix4f({
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, -1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, -0.067f,
            0.0f, 0.0f, 0.0f, 1.0f
        }),
        makeMatrix4f({
            0.0f, 0.0f, -1.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, -0.067f,
            0.0f, 0.0f, 0.0f, 1.0f
        }),
        makeMatrix4f({
            0.0f, 1.0f, 0.0f, 0.0f,
            -1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        })
    };

    for (std::size_t i = 0; i < target_pose_link8_T_ee_.size(); ++i) {
        target_pose_link8_T_ee_[i] = loadTargetPoseTransform(configYamlPaths[i], fallback[i]);
    }
}

void AnalyticPreprocess::loadTargetPoseTransforms(const YAML::Node& config)
{
    const std::array<Eigen::Matrix4f, 3> fallback = {
        makeMatrix4f({
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, -1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, -0.067f,
            0.0f, 0.0f, 0.0f, 1.0f
        }),
        makeMatrix4f({
            0.0f, 0.0f, -1.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, -0.067f,
            0.0f, 0.0f, 0.0f, 1.0f
        }),
        makeMatrix4f({
            0.0f, 1.0f, 0.0f, 0.0f,
            -1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        })
    };
    const std::array<const char*, 3> sectionNames = {"left_arm", "right_arm", "waist_shoulder"};
    for (std::size_t i = 0; i < target_pose_link8_T_ee_.size(); ++i) {
        target_pose_link8_T_ee_[i] = loadTargetPoseTransform(
            config[sectionNames[i]], fallback[i], sectionNames[i]);
    }
}

Eigen::Matrix4f AnalyticPreprocess::loadTargetPoseTransform(
    const std::string& yamlFilePath,
    const Eigen::Matrix4f& fallback) const
{
    try {
        return loadTargetPoseTransform(YAML::LoadFile(yamlFilePath), fallback, yamlFilePath.c_str());
    } catch (const YAML::Exception& e) {
        LOG_WARN("Failed to load target_pose_link8_T_ee from %s, using fallback. error: %s",
                 yamlFilePath.c_str(), e.what());
    }

    return fallback;
}

Eigen::Matrix4f AnalyticPreprocess::loadTargetPoseTransform(
    const YAML::Node& config,
    const Eigen::Matrix4f& fallback,
    const char* sectionName) const
{
    try {
        const YAML::Node matrixNode = config["target_pose_link8_T_ee"];
        if (!matrixNode || !matrixNode.IsSequence() || matrixNode.size() != 4) {
            LOG_WARN("target_pose_link8_T_ee missing or invalid in %s, using fallback", sectionName);
            return fallback;
        }

        Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
        for (std::size_t row = 0; row < 4; ++row) {
            const YAML::Node rowNode = matrixNode[row];
            if (!rowNode.IsSequence() || rowNode.size() != 4) {
                LOG_WARN("target_pose_link8_T_ee row invalid in %s, using fallback", sectionName);
                return fallback;
            }
            for (std::size_t col = 0; col < 4; ++col) {
                matrix(row, col) = rowNode[col].as<float>();
            }
        }
        return matrix;
    } catch (const YAML::Exception& e) {
        LOG_WARN("Failed to load target_pose_link8_T_ee from %s, using fallback. error: %s",
                 sectionName, e.what());
    }

    return fallback;
}

void AnalyticPreprocess::configureTargetPoseJumpFilter(double position_m, double orientation_rad, bool arm_base)
{
    if (!std::isfinite(position_m) || position_m <= 0 || !std::isfinite(orientation_rad) ||
        orientation_rad <= 0 || orientation_rad > std::acos(-1.0))
        throw std::invalid_argument("Invalid target_pose jump thresholds");
    if (!waist_io_.feedback_geometry)
        throw std::invalid_argument("target_pose jump filter requires feedback geometry");
    for (int side=0; side<2; ++side) {
        const auto& t=target_pose_link8_T_ee_[side];
        if (!t.allFinite() || std::abs(t.determinant()) < 1e-8f)
            throw std::invalid_argument("target_pose jump filter requires invertible calibration");
    }
    auto lock=store().lockInputs();
    jump_position_m_=position_m; jump_orientation_rad_=orientation_rad; jump_arm_base_=arm_base;
    jump_filter_enabled_=true;
    for (auto& e:events_) e.jump={};
}

bool AnalyticPreprocess::feedbackRawArmTargets(const std::array<bool,2>& needed,
    std::array<Eigen::Matrix4d,2>& raw, std::chrono::steady_clock::time_point now)
{
    BodyStateSnapshot feedback;
    if (!getBodyStateSnapshot(feedback, true)) return false;
    if (feedback.received_at>now || now-feedback.received_at>std::chrono::milliseconds(100) ||
        feedback.qpos.size()!=17 || !feedback.qpos.allFinite()) return false;
    const auto& g=*waist_io_.feedback_geometry;
    const Eigen::Matrix4d waist=feedbackWaistPose(g.waist,feedback.qpos.head<3>().cast<double>());
    for (int side=0;side<2;++side) {
        if (!needed[side]) continue;
        const Eigen::Matrix4d local=feedbackArmPose(g.arms[side],feedback.qpos.segment<7>(3+7*side).cast<double>());
        Eigen::Matrix4d input;
        if (jump_arm_base_) input=g.arm_base_to_shoulder[side].inverse()*local;
        else input=waist*g.waist.shoulders[side]*local;
        input(2,3)-=target_pose_z_offset_;
        raw[side]=input*target_pose_link8_T_ee_[side].cast<double>().inverse();
        if (!raw[side].allFinite()) return false;
    }
    return true;
}

bool AnalyticPreprocess::validateArmTargetJumps(const AnalyticPoseEvent& event, JumpHistory& h,
    std::array<std::optional<Eigen::Matrix4d>,2>& raw)
{
    auto& events=events_[event.from_model?1:0];
    if (h.last_arrival && (event.received_at<=*h.last_arrival ||
        std::chrono::duration<double>(event.received_at-*h.last_arrival).count()>target_pose_resync_timeout_sec_)) {
        h.accepted={};
        store().discard(sourceName(event.from_model?1:0));
        events.stream_history.requestResync();
    }
    h.last_arrival=event.received_at;
    // Rejected targets count as arrivals, never as trusted targets. A sustained
    // bad stream must not manufacture an interruption and re-anchor itself.
    events.stream_history.receivedPose(event.received_at,target_pose_resync_timeout_sec_);
    auto reject=[&](const char* reason,int side,bool measured,double ep,double eo) {
        if (!h.last_warning || event.received_at-*h.last_warning>=std::chrono::seconds(1)) {
            LOG_WARN("[TARGET_POSE_REJECT] source=%s hand=%s reason=%s reference=%s position_m=%.6f limit_m=%.6f orientation_rad=%.6f limit_rad=%.6f",
                event.from_model?"model":"primary",side?"right":"left",reason,measured?"feedback_EE":"accepted_target",
                ep,jump_position_m_,eo,jump_orientation_rad_);
            h.last_warning=event.received_at;
        }
        return false;
    };
    std::array<bool,2> needed{};
    std::array<Eigen::Matrix4d,2> reference;
    for (int side=0;side<2;++side) {
        const auto& p=event.poses[side];
        const double values[]={p.position.x,p.position.y,p.position.z,p.orientation.w,p.orientation.x,p.orientation.y,p.orientation.z};
        for (double v:values) if (std::isinf(v)) return reject("malformed_pose",side,false,NAN,NAN);
        if (poseHasNaN(p)) continue; // Existing disabled-hand convention.
        Eigen::Quaterniond q(p.orientation.w,p.orientation.x,p.orientation.y,p.orientation.z);
        const double norm=q.coeffs().stableNorm();
        if (!std::isfinite(norm) || norm<1e-12) return reject("malformed_pose",side,false,NAN,NAN);
        // Keep the existing float conversion for admitted targets. Reject
        // quaternions whose float normalization would overflow/underflow.
        const float float_norm = q.cast<float>().norm();
        if (!std::isfinite(float_norm) || float_norm < 1e-12f)
            return reject("malformed_pose",side,false,NAN,NAN);
        q.coeffs()/=norm;
        Eigen::Matrix4d t=Eigen::Matrix4d::Identity();
        t.block<3,3>(0,0)=q.toRotationMatrix(); t.block<3,1>(0,3)<<p.position.x,p.position.y,p.position.z;
        if (!t.cast<float>().allFinite() || !poseToMatrix4f(p).allFinite())
            return reject("malformed_pose",side,false,NAN,NAN);
        raw[side]=t; needed[side]=!h.accepted[side];
    }
    if ((needed[0]||needed[1]) && !feedbackRawArmTargets(needed, reference,
            event.guard_time.value_or(std::chrono::steady_clock::now())))
        return reject("fresh_feedback_unavailable",needed[0]?0:1,true,NAN,NAN);
    for (int side=0;side<2;++side) {
        if (!raw[side]) continue;
        if (!needed[side]) reference[side]=*h.accepted[side];
        const double ep=(raw[side]->block<3,1>(0,3)-reference[side].block<3,1>(0,3)).norm();
        const Eigen::Quaterniond a(raw[side]->block<3,3>(0,0)),b(reference[side].block<3,3>(0,0));
        const double eo=2*std::acos(std::clamp(std::abs(a.normalized().dot(b.normalized())),0.0,1.0));
        if (!std::isfinite(ep)||!std::isfinite(eo)||ep>jump_position_m_||eo>jump_orientation_rad_)
            return reject("jump",side,needed[side],ep,eo);
    }
    return true;
}

void AnalyticPreprocess::ingestPose(const AnalyticPoseEvent& event)
{
    const auto* msg = &event;
    const bool from_model = event.from_model;
    const auto received_at = event.received_at;
    try
    {
        const bool complete_layout = msg->poses.size() == 3;
        if (!complete_layout && !teacher_mode_)
        {
            LOG_WARN("PoseArray 应包含3个Pose (left, right, chest)，实际收到 %zu 个",
                     msg->poses.size());
            return;
        }

        // 线程安全地存储变换矩阵
        {
            auto lock = store().lockInputs();
            // A callback already in flight before reopening must not cross the
            // reset boundary merely because it acquired this lock afterwards.
            if (!target_pose_reception_enabled_ ||
                received_at < target_pose_reception_started_at_) return;
            PoseRecord target;
            auto& events = events_[from_model ? 1 : 0];
            std::array<std::optional<Eigen::Matrix4d>,2> admitted_raw;
            if (complete_layout && jump_filter_enabled_ &&
                !validateArmTargetJumps(event, events.jump, admitted_raw)) return;
            target.pose_valid = {{false, false, false}};
            if (!complete_layout) target.poses.fill(makeNaNMatrix());
            for (auto& position : target.raw_hand_positions) {
                position.setConstant(std::numeric_limits<float>::quiet_NaN());
            }

            // Waist1 升降高度/yaw 按 waist type 分支读取
            if (!complete_layout || !waist_io_.lift) {
                // 物流版：Waist1(yaw)/Waist2(pitch)/Waist3(roll) 均从 orientation 提取，
                // 不从 position.z 读取
                target.waist_height_valid = false;
                target.waist_height = std::numeric_limits<float>::quiet_NaN();
            } else {
                // 酒店版：从 position.z 读升降高度
                const double waist_height = msg->poses[2].position.z;
                target.waist_height_valid = !std::isnan(waist_height);
                target.waist_height = target.waist_height_valid
                    ? static_cast<float>(waist_height)
                    : std::numeric_limits<float>::quiet_NaN();
                if (!target.waist_height_valid) {
                    LOG_WARN("target_pose[2].position.z is NaN, Waist1_Joint command will be NaN");
                }
            }

            for (size_t i = 0; complete_layout && i < 3; ++i)
            {
                if (i == 2) {
                    if (poseOrientationHasNaN(msg->poses[i])) {
                        target.poses[i] = makeNaNMatrix();
                        continue;
                    }

                    DecodedPose waist_pose = msg->poses[i];
                    // 腰部 position 只承载升降高度；旋转 IK 不读取平移，置零避免 x/y/z 干扰有效性判断。
                    waist_pose.position.x = 0.0;
                    waist_pose.position.y = 0.0;
                    waist_pose.position.z = 0.0;
                    target.poses[i] = poseToMatrix4f(waist_pose) * target_pose_link8_T_ee_[i];
                    target.poses[i](2,3) += target_pose_z_offset_;
                    target.pose_valid[i] = true;
                    continue;
                }

                if (poseHasNaN(msg->poses[i]) ||
                    (teacher_mode_ && !validTeacherHandPose(msg->poses[i]))) {
                    target.poses[i] = makeNaNMatrix();
                    continue;
                }

                const auto raw_pose = poseToMatrix4f(msg->poses[i]);
                target.raw_hand_positions[i] = raw_pose.block<3, 1>(0, 3);
                target.poses[i] = raw_pose * target_pose_link8_T_ee_[i];
                target.poses[i](2,3) += target_pose_z_offset_;
                target.pose_valid[i] = true;

            }
            target.source_stamp = msg->stamp;
            target.received_at = received_at;
            if (return_gate_events_enabled_) {
                events.arm_history.receivedPose(
                    {{target.pose_valid[0], target.pose_valid[1]}}, received_at,
                    return_gate_gap_timeout_sec_);
            }
            if (!jump_filter_enabled_) events.stream_history.receivedPose(received_at, target_pose_resync_timeout_sec_);

            Preprocess::TargetFrame frame;
            frame.stamp_ns = int64_t(event.stamp.sec) * 1000000000LL + event.stamp.nanosec;
            frame.received_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(received_at.time_since_epoch()).count();
            frame.data = frameValue(std::move(target));
            store().appendFrame(sourceName(from_model ? 1 : 0), std::move(frame));
            if (jump_filter_enabled_) events.jump.accepted=std::move(admitted_raw);
            events.gripper_pose_window.receivedPose(std::chrono::steady_clock::now());
        }
        target_pose_condition_.notify_one();
    }
    catch (const std::exception& e)
    {
        LOG_ERROR("处理 target_pose 消息失败: %s", e.what());
    }
}
void AnalyticPreprocess::ingestGripper(const AnalyticJointEvent& event)
{
    const auto* msg = &event;
    const bool from_model = event.from_model;
    try
    {
        if (msg->name.size() != msg->position.size())
        {
            LOG_WARN("target_gripper name/position size mismatch: name=%zu position=%zu",
                     msg->name.size(), msg->position.size());
            return;
        }

        bool recognized = false;
        bool left_skipped = false;
        bool right_skipped = false;
        float stored_left_gripper = 0.0f;
        float stored_right_gripper = 0.0f;
        {
            auto lock = store().lockInputs();
            const auto channel = gripperChannel(from_model ? 1 : 0);
            Eigen::Vector2f gripper = latest<Eigen::Vector2f>(channel).value_or(Eigen::Vector2f::Ones());
            for (size_t i = 0; i < msg->name.size(); ++i) {
                if (msg->name[i] == whole_body::kLeftGripperJointName) {
                    recognized = true;
                    left_skipped = std::isnan(msg->position[i]);
                    if (!left_skipped) {
                        gripper(0) = static_cast<float>(msg->position[i]);
                    }
                } else if (msg->name[i] == whole_body::kRightGripperJointName) {
                    recognized = true;
                    right_skipped = std::isnan(msg->position[i]);
                    if (!right_skipped) {
                        gripper(1) = static_cast<float>(msg->position[i]);
                    }
                }
            }
            if (!recognized) {
                LOG_WARN("target_gripper does not contain %s or %s",
                         whole_body::kLeftGripperJointName,
                         whole_body::kRightGripperJointName);
                return;
            }
            append(channel, gripper, true,
                std::chrono::duration_cast<std::chrono::nanoseconds>(event.received_at.time_since_epoch()).count());
            stored_left_gripper = gripper(0);
            stored_right_gripper = gripper(1);
        }

        LOG_DEBUG("接收到 target_gripper: [%.3f, %.3f]%s%s",
                    stored_left_gripper,
                    stored_right_gripper,
                    left_skipped ? " (left NaN ignored)" : "",
                    right_skipped ? " (right NaN ignored)" : "");
    }
    catch (const std::exception& e)
    {
        LOG_ERROR("处理 target_gripper 消息失败: %s", e.what());
    }
}
void AnalyticPreprocess::ingestBody(const AnalyticJointEvent& event)
{
    const auto* msg = &event;
    // 非完整/非有限的新消息不能继续为 reset 提供“有效反馈”。普通 IK
    // 仍可读取上一帧完整状态，reset 则必须等待下一帧有效反馈。
    // Commit validity and data together: main must not observe the temporary
    // invalid state of a complete frame while the receiver parses its 17 slots.
    auto lock = store().lockInputs();
    Eigen::VectorXf next_body_state = Eigen::VectorXf::Constant(
        SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM,
        std::numeric_limits<float>::quiet_NaN());

    const auto& joint_index_map = whole_body::bodyStateJointNameToQposIndex();
    for (std::size_t i = 0; i < std::min(msg->name.size(), msg->position.size()); ++i) {
        const auto it = joint_index_map.find(msg->name[i]);
        if (it == joint_index_map.end()) {
            continue;
        }

        const Eigen::Index joint_index = it->second;
        if (joint_index < 0 || joint_index >= next_body_state.size()) {
            continue;
        }

        next_body_state(joint_index) = static_cast<float>(msg->position[i]);
    }

    const bool valid = msg->name.size() == msg->position.size() && next_body_state.allFinite();
    BodyStateSnapshot sample;
    sample.qpos = next_body_state;
    sample.sequence = body_state_sequence_ + (valid ? 1 : 0);
    sample.latest_message_valid = valid;
    sample.received_at = event.received_at;
    append("analytic/body", sample, valid,
        std::chrono::duration_cast<std::chrono::nanoseconds>(event.received_at.time_since_epoch()).count());
    if (valid) ++body_state_sequence_;
}
void AnalyticPreprocess::configureReturnGateEvents(const YAML::Node& solver_params)
{
    if (!solver_params) return;
    const auto params = solver_params["solver_params"] ? solver_params["solver_params"] : solver_params;
    const auto waist = params["waist_ik"];
    if (!waist) return;
    const auto gate = waist["return_gate"];
    return_gate_events_enabled_ = gate && gate["enabled"].as<bool>(false);
    return_gate_gap_timeout_sec_ = waist["direction_history_timeout_sec"].as<double>(0.2);
    if (!std::isfinite(return_gate_gap_timeout_sec_) || return_gate_gap_timeout_sec_ <= 0.0) {
        throw std::invalid_argument("direction_history_timeout_sec must be finite and positive");
    }
}


AnalyticPreprocess::AnalyticPreprocess(const WaistIoDescription& waist, float z_offset, bool teacher_mode)
    : waist_io_(waist), teacher_mode_(teacher_mode), target_pose_z_offset_(z_offset) {
    for (auto& transform : target_pose_link8_T_ee_) transform = Eigen::Matrix4f::Identity();
}
void AnalyticPreprocess::push(const DecodedInput& event) {
    if (const auto* pose = dynamic_cast<const AnalyticPoseEvent*>(&event)) ingestPose(*pose);
    else if (const auto* joints = dynamic_cast<const AnalyticJointEvent*>(&event)) {
        if (joints->kind == AnalyticJointEvent::Kind::Body) ingestBody(*joints);
        else ingestGripper(*joints);
    } else throw std::invalid_argument("unsupported analytic input event");
}
std::vector<AnalyticPreprocess::BodyStateSnapshot> AnalyticPreprocess::feedbackHistory() const {
    auto lock = store().lockInputs();
    std::vector<BodyStateSnapshot> result;
    for (const auto& sample : store().feedbackHistory("analytic/body"))
        result.push_back(*frameValue<BodyStateSnapshot>(sample.data));
    return result;
}
PreparedInput AnalyticPreprocess::prepare(Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now) {
    auto lock = store().lockInputs();
    PreparedInput prepared;
    auto context = std::make_shared<AnalyticPublication>();
    auto input = std::make_shared<AnalyticInput>();
    // Nothing received after this boundary can alter the frozen output context.
    auto& snapshot = context->target;
    if (!selectTarget(snapshot, prepared.frame.input, ros_now, steady_now)) {
        if (!takeTargetGripper(snapshot.target_gripper, snapshot.from_model)) return prepared;
        prepared.kind = PreparedInput::Kind::OutputOnly;
        prepared.publication = context;
        return prepared;
    }
    bodyFromView(prepared.frame.input.feedback.front(), context->feedback, false);
    input->targets = {snapshot.target_poses[0], snapshot.target_poses[1]};
    input->enabled = snapshot.arm_pose_valid;
    input->raw_hand_positions = snapshot.raw_hand_positions;
    input->interrupted = snapshot.arm_history_interrupted;
    const auto ns = [](auto t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); };
    input->feedback = {context->feedback.qpos, ns(context->feedback.received_at), context->feedback.latest_message_valid};
    input->waist_orientation = snapshot.target_poses[2];
    input->waist_orientation_valid = snapshot.waist_orientation_valid;
    if (snapshot.waist_height_valid) input->waist_height = snapshot.waist_height;
    input->received_steady_ns = ns(snapshot.received_at);
    input->resync_required = snapshot.resync_required;
    prepared.frame.input.ticket.source = snapshot.from_model ? "model" : "primary";
    if (snapshot.source_stamp) prepared.frame.input.source_stamp_ns =
        int64_t(snapshot.source_stamp->sec) * 1000000000LL + snapshot.source_stamp->nanosec;
    prepared.frame.payload = input;
    prepared.publication = context;
    prepared.kind = PreparedInput::Kind::Solve;
    return prepared;
}
}
