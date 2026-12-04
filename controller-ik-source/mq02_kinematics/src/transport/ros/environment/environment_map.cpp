#include "transport/ros/environment/environment_map.hpp"

#include <pcl/PCLPointCloud2.h>
#include <pcl/common/io.h>
#include <pcl/conversions.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <atomic>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace embodied_robot_ros {

namespace {

void ValidateCloud(
    const Eigen::MatrixXd& cloud,
    const bool allow_empty,
    const std::string& description)
{
    if (cloud.cols() != 3) {
        throw std::invalid_argument(description + " must have exactly 3 columns");
    }
    if (!allow_empty && cloud.rows() == 0) {
        throw std::invalid_argument(description + " must not be empty");
    }
    if (!cloud.allFinite()) {
        throw std::invalid_argument(description + " must contain only finite points");
    }
}

const pcl::PCLPointField& RequireXYZField(
    const pcl::PCLPointCloud2& cloud,
    const std::string& name)
{
    const int index = pcl::getFieldIndex(cloud, name);
    if (index < 0) {
        throw std::invalid_argument("PCD file is missing coordinate field: " + name);
    }
    const auto& field = cloud.fields[static_cast<std::size_t>(index)];
    const bool supported_type =
        field.datatype == pcl::PCLPointField::FLOAT32 ||
        field.datatype == pcl::PCLPointField::FLOAT64;
    if (field.count != 1U || !supported_type) {
        throw std::invalid_argument(
            "PCD coordinate field must be a scalar float: " + name);
    }
    return field;
}

Eigen::MatrixXd CombineClouds(
    const Eigen::MatrixXd& static_cloud,
    const Eigen::MatrixXd& dynamic_cloud)
{
    Eigen::MatrixXd combined(static_cloud.rows() + dynamic_cloud.rows(), 3);
    if (static_cloud.rows() > 0) {
        combined.topRows(static_cloud.rows()) = static_cloud;
    }
    if (dynamic_cloud.rows() > 0) {
        combined.bottomRows(dynamic_cloud.rows()) = dynamic_cloud;
    }
    return combined;
}

struct VoxelAccumulator {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    std::size_t count = 0;
};

std::int64_t VoxelCoordinate(
    const double coordinate,
    const double resolution)
{
    const double scaled = std::floor(coordinate / resolution);
    if (scaled < static_cast<double>(std::numeric_limits<std::int64_t>::min()) ||
        scaled > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("Point cloud exceeds voxel index range");
    }
    return static_cast<std::int64_t>(scaled);
}

}  // namespace

Eigen::MatrixXd LoadPCDXYZ(const std::string& path)
{
    if (path.empty()) {
        throw std::invalid_argument("static_pcd_map_path must be non-empty");
    }
    const std::filesystem::path pcd_path(path);
    if (!std::filesystem::exists(pcd_path)) {
        throw std::invalid_argument("Static PCD file does not exist: " + path);
    }
    if (!std::filesystem::is_regular_file(pcd_path)) {
        throw std::invalid_argument("Static PCD path is not a regular file: " + path);
    }

    pcl::PCLPointCloud2 raw_cloud;
    if (pcl::io::loadPCDFile(path, raw_cloud) < 0) {
        throw std::runtime_error("Failed to load static PCD file: " + path);
    }
    static_cast<void>(RequireXYZField(raw_cloud, "x"));
    static_cast<void>(RequireXYZField(raw_cloud, "y"));
    static_cast<void>(RequireXYZField(raw_cloud, "z"));

    pcl::PointCloud<pcl::PointXYZ> xyz_cloud;
    pcl::fromPCLPointCloud2(raw_cloud, xyz_cloud);
    Eigen::MatrixXd points(static_cast<Eigen::Index>(xyz_cloud.size()), 3);
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        const auto& point = xyz_cloud.points[static_cast<std::size_t>(row)];
        points.row(row) << point.x, point.y, point.z;
    }
    ValidateCloud(points, false, "Static PCD point cloud");
    return points;
}

Eigen::MatrixXd VoxelDownsampleXYZ(
    const Eigen::MatrixXd& cloud,
    const double resolution)
{
    ValidateCloud(cloud, true, "Point cloud");
    if (!std::isfinite(resolution) || resolution <= 0.0) {
        throw std::invalid_argument(
            "Point cloud voxel resolution must be finite and positive");
    }

    std::map<std::array<std::int64_t, 3>, VoxelAccumulator> voxels;
    for (Eigen::Index row = 0; row < cloud.rows(); ++row) {
        const Eigen::Vector3d point = cloud.row(row).transpose();
        const std::array<std::int64_t, 3> key{
            VoxelCoordinate(point.x(), resolution),
            VoxelCoordinate(point.y(), resolution),
            VoxelCoordinate(point.z(), resolution)};
        VoxelAccumulator& voxel = voxels[key];
        voxel.sum += point;
        ++voxel.count;
    }

    Eigen::MatrixXd downsampled(static_cast<Eigen::Index>(voxels.size()), 3);
    Eigen::Index row = 0;
    for (const auto& [key, voxel] : voxels) {
        static_cast<void>(key);
        downsampled.row(row++) =
            (voxel.sum / static_cast<double>(voxel.count)).transpose();
    }
    return downsampled;
}

EnvironmentMap::EnvironmentMap(
    const embodied_robot_model::ESDFMapOptions& options)
    : options_(options)
{
    static_cast<void>(embodied_robot_model::ESDFMap(options_));
}

EnvironmentMap::~EnvironmentMap()
{
    Stop();
}

void EnvironmentMap::Initialize(Eigen::MatrixXd static_cloud)
{
    ValidateCloud(static_cloud, true, "Static point cloud");
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (initialized_) {
            throw std::logic_error("EnvironmentMap is already initialized");
        }
        static_cloud_ = std::move(static_cloud);
        initialized_ = true;
        rebuild_requested_ = static_cloud_.rows() > 0;
        if (rebuild_requested_) {
            ++requested_version_;
        }
    }
    worker_ = std::thread(&EnvironmentMap::Run, this);
    condition_.notify_one();
}

void EnvironmentMap::InitializeFromPCD(const std::string& path)
{
    Initialize(LoadPCDXYZ(path));
}

void EnvironmentMap::SubmitDynamicCloud(Eigen::MatrixXd dynamic_cloud)
{
    ValidateCloud(dynamic_cloud, false, "Dynamic point cloud");
    {
        std::lock_guard<std::mutex> lock(mutex_);
        RethrowWorkerErrorLocked();
        if (!initialized_) {
            throw std::logic_error("EnvironmentMap must be initialized before use");
        }
        pending_dynamic_cloud_ = std::move(dynamic_cloud);
        rebuild_requested_ = true;
        ++requested_version_;
    }
    condition_.notify_one();
}

std::shared_ptr<const embodied_robot_model::ESDFMap>
EnvironmentMap::GetSnapshot() const
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        RethrowWorkerErrorLocked();
    }
    return std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
}

void EnvironmentMap::Run()
{
    try {
        while (true) {
            Eigen::MatrixXd dynamic_cloud;
            std::uint64_t version = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(
                    lock,
                    [this]() { return stop_requested_ || rebuild_requested_; });
                if (stop_requested_) {
                    return;
                }
                dynamic_cloud = std::move(pending_dynamic_cloud_);
                pending_dynamic_cloud_.resize(0, 3);
                rebuild_requested_ = false;
                version = requested_version_;
            }

            auto map = std::make_shared<embodied_robot_model::ESDFMap>(options_);
            map->Update(CombineClouds(static_cloud_, dynamic_cloud));

            std::lock_guard<std::mutex> lock(mutex_);
            if (version == requested_version_) {
                std::shared_ptr<const embodied_robot_model::ESDFMap> snapshot =
                    std::move(map);
                std::atomic_store_explicit(
                    &snapshot_, std::move(snapshot), std::memory_order_release);
            }
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        worker_error_ = std::current_exception();
        stop_requested_ = true;
    }
}

void EnvironmentMap::Stop()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
    }
    condition_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void EnvironmentMap::RethrowWorkerErrorLocked() const
{
    if (worker_error_) {
        std::rethrow_exception(worker_error_);
    }
}

}  // namespace embodied_robot_ros
