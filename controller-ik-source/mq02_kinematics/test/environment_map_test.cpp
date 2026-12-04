#include "transport/ros/environment/environment_map.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#include <unistd.h>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Exception, typename Fn>
void requireThrows(Fn&& fn, const char* message)
{
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

// Temporary PCD fixtures are isolated per process and removed even on failure.
class TempDirectory {
public:
    TempDirectory()
    {
        char pattern[] = "/tmp/mq02-map-test-XXXXXX";
        const char* result = mkdtemp(pattern);
        if (!result) throw std::runtime_error("cannot create fixture directory");
        path_ = result;
    }
    ~TempDirectory() { std::filesystem::remove_all(path_); }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

void checkVoxelDownsample()
{
    Eigen::MatrixXd cloud(4, 3);
    cloud << -0.9, 0, 0, -0.1, 0, 0, 0.1, 0, 0, 0.9, 0, 0;
    const auto downsampled = embodied_robot_ros::VoxelDownsampleXYZ(cloud, 1.0);
    require(downsampled.rows() == 2 && downsampled.cols() == 3,
            "negative and positive voxels should remain separate");
    require(std::abs(downsampled(0, 0) + 0.5) < 1e-12 &&
            std::abs(downsampled(1, 0) - 0.5) < 1e-12,
            "voxel output should contain point centroids");
    require(embodied_robot_ros::VoxelDownsampleXYZ(Eigen::MatrixXd(0, 3), 1.0).rows() == 0,
            "empty input should remain empty");
    for (double resolution : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        requireThrows<std::invalid_argument>([&] {
            embodied_robot_ros::VoxelDownsampleXYZ(cloud, resolution);
        }, "invalid voxel resolution accepted");
    }
    requireThrows<std::invalid_argument>([] {
        embodied_robot_ros::VoxelDownsampleXYZ(Eigen::MatrixXd::Zero(1, 2), 1.0);
    }, "wrong number of point coordinates accepted");
    cloud(0, 0) = std::numeric_limits<double>::quiet_NaN();
    requireThrows<std::invalid_argument>([&] {
        embodied_robot_ros::VoxelDownsampleXYZ(cloud, 1.0);
    }, "non-finite point accepted");
    cloud(0, 0) = 1e30;
    requireThrows<std::invalid_argument>([&] {
        embodied_robot_ros::VoxelDownsampleXYZ(cloud, 1.0);
    }, "voxel index overflow accepted");
}

void checkPcdLoading()
{
    TempDirectory temp;
    const auto valid_path = temp.path() / "valid.pcd";
    {
        std::ofstream out(valid_path);
        out << "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
               "WIDTH 2\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 2\nDATA ascii\n"
               "1 2 3\n-1 0 4\n";
    }
    const auto points = embodied_robot_ros::LoadPCDXYZ(valid_path.string());
    require(points.rows() == 2 && points.cols() == 3 && points(0, 1) == 2 &&
            points(1, 0) == -1 && points(1, 2) == 4, "valid PCD data changed");
    requireThrows<std::invalid_argument>([] { embodied_robot_ros::LoadPCDXYZ(""); },
                                         "empty PCD path accepted");
    requireThrows<std::invalid_argument>([&] { embodied_robot_ros::LoadPCDXYZ(temp.path().string()); },
                                         "directory accepted as PCD");
    requireThrows<std::invalid_argument>([&] { embodied_robot_ros::LoadPCDXYZ((temp.path() / "missing").string()); },
                                         "missing PCD accepted");
    const auto missing_field = temp.path() / "missing_field.pcd";
    {
        std::ofstream out(missing_field);
        out << "VERSION .7\nFIELDS x y\nSIZE 4 4\nTYPE F F\nCOUNT 1 1\n"
               "WIDTH 1\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 1\nDATA ascii\n1 2\n";
    }
    requireThrows<std::invalid_argument>([&] { embodied_robot_ros::LoadPCDXYZ(missing_field.string()); },
                                         "PCD without z accepted");
}

void checkSnapshotUpdates()
{
    embodied_robot_ros::EnvironmentMap map;
    Eigen::MatrixXd static_cloud(1, 3);
    static_cloud << 0, 0, 0;
    Eigen::MatrixXd dynamic_cloud(1, 3);
    dynamic_cloud << 2, 0, 0;
    requireThrows<std::logic_error>([&] { map.SubmitDynamicCloud(dynamic_cloud); },
                                    "submit before initialization accepted");
    map.Initialize(static_cloud);
    requireThrows<std::logic_error>([&] { map.Initialize(static_cloud); },
                                    "double initialization accepted");
    requireThrows<std::invalid_argument>([&] { map.SubmitDynamicCloud(Eigen::MatrixXd(0, 3)); },
                                         "empty dynamic cloud accepted");
    map.SubmitDynamicCloud(dynamic_cloud);
    // Wait for a snapshot containing both clouds, with a deadline for executor scheduling.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool ready = false;
    while (std::chrono::steady_clock::now() < deadline) {
        const auto snapshot = map.GetSnapshot();
        if (snapshot && snapshot->Query(Eigen::Vector3d(2, 0, 0)).distance < 1e-9 &&
            snapshot->Query(Eigen::Vector3d(0, 0, 0)).distance < 1e-9) {
            ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(ready, "static and dynamic cloud snapshot did not become available");
}

}  // namespace

int main()
{
    try {
        checkVoxelDownsample();
        checkPcdLoading();
        checkSnapshotUpdates();
    } catch (const std::exception& error) {
        std::cerr << "environment_map_test: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
