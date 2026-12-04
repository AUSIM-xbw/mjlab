#pragma once
#include "preprocess/adapters/analytic_preprocess.h"
#include "common/config/skeleton_runtime_config.h"
#include <std_msgs/msg/header.hpp>
namespace analytic_ik_service {
struct RetargetFrame {
    std_msgs::msg::Header header;
    HumanMotionCaptureData motion;
    std::chrono::steady_clock::time_point received;
};
}
namespace ik {
struct SkeletonEvent : DecodedInput {
    analytic_ik_service::RetargetFrame frame;
    std::string error;
};
struct SkeletonOdomEvent : DecodedInput {
    bool chassis = false;
    human2robot::BasePose pose;
    std::chrono::steady_clock::time_point received;
};
struct SkeletonPublication : PublicationInput {
    std::optional<analytic_ik_service::RetargetFrame> target;
    Eigen::Vector2f gripper = Eigen::Vector2f::Ones();
    bool gripper_event = false;
    std::optional<SkeletonOdomEvent> chassis_odom;
};
class SkeletonPreprocess final : public InputAdapter {
public:
    SkeletonPreprocess(analytic_ik_service::RetargetRuntimeConfig config,
        std::shared_ptr<AnalyticPreprocess> analytic = nullptr)
        : config_(std::move(config)), analytic_(std::move(analytic)) {}
    void push(const DecodedInput&) override;
    PreparedInput prepare(Preprocess::TimeNs ros_now, Preprocess::TimeNs steady_now) override;
    bool latestOdom(bool chassis, human2robot::BasePose&, double& age) const;
private:
    const analytic_ik_service::RetargetRuntimeConfig config_;
    std::shared_ptr<AnalyticPreprocess> analytic_;
    void configure() override;
    int64_t last_stamp_ = 0;

};
}
