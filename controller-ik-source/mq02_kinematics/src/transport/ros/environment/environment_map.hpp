#pragma once

#include "embodied_robot_model/esdf_map.hpp"

#include <Eigen/Dense>

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace embodied_robot_ros {

Eigen::MatrixXd LoadPCDXYZ(const std::string& path);
Eigen::MatrixXd VoxelDownsampleXYZ(
    const Eigen::MatrixXd& cloud,
    double resolution);

class EnvironmentMap {
public:
    explicit EnvironmentMap(
        const embodied_robot_model::ESDFMapOptions& options =
            embodied_robot_model::ESDFMapOptions{});
    ~EnvironmentMap();

    EnvironmentMap(const EnvironmentMap&) = delete;
    EnvironmentMap& operator=(const EnvironmentMap&) = delete;

    void Initialize(Eigen::MatrixXd static_cloud = Eigen::MatrixXd(0, 3));
    void InitializeFromPCD(const std::string& path);
    void SubmitDynamicCloud(Eigen::MatrixXd dynamic_cloud);

    std::shared_ptr<const embodied_robot_model::ESDFMap> GetSnapshot() const;

private:
    void Run();
    void Stop();
    void RethrowWorkerErrorLocked() const;

    embodied_robot_model::ESDFMapOptions options_;
    Eigen::MatrixXd static_cloud_{0, 3};
    Eigen::MatrixXd pending_dynamic_cloud_{0, 3};
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::thread worker_;
    std::shared_ptr<const embodied_robot_model::ESDFMap> snapshot_;
    std::exception_ptr worker_error_;
    std::uint64_t requested_version_ = 0;
    bool initialized_ = false;
    bool rebuild_requested_ = false;
    bool stop_requested_ = false;
};

}  // namespace embodied_robot_ros
