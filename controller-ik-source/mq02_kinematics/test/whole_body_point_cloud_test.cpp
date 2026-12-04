#include "transport/ros/environment/whole_body_ik_point_cloud.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/clock.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_ros/buffer.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using embodied_robot_ros::PointCloudToWorldMatrix;
using Cloud = sensor_msgs::msg::PointCloud2;
using Field = sensor_msgs::msg::PointField;

void require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Field field(const std::string& name, uint32_t offset, uint8_t datatype)
{
    Field result;
    result.name = name;
    result.offset = offset;
    result.datatype = datatype;
    result.count = 1;
    return result;
}

// Encode the fixture independently of the machine's byte order.
template <typename T>
void writeScalar(Cloud& cloud, std::size_t offset, T value)
{
    std::array<uint8_t, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(T));
    const uint16_t marker = 0x0102;
    const bool host_big = *reinterpret_cast<const uint8_t*>(&marker) == 1;
    if (host_big != cloud.is_bigendian) {
        std::reverse(bytes.begin(), bytes.end());
    }
    std::copy(bytes.begin(), bytes.end(), cloud.data.begin() + offset);
}

Cloud makeCloud(bool big_endian)
{
    Cloud cloud;
    cloud.header.frame_id = "sensor";
    cloud.width = 2;
    cloud.height = 2;
    cloud.is_bigendian = big_endian;
    // Mixed field widths, point padding and row padding exercise real sensor layouts.
    cloud.fields = {field("z", 16, Field::FLOAT32),
                    field("x", 0, Field::FLOAT32),
                    field("y", 8, Field::FLOAT64)};
    cloud.point_step = 24;
    cloud.row_step = 56;
    cloud.data.resize(cloud.row_step * cloud.height, 0xA5);
    for (std::size_t i = 0; i < 4; ++i) {
        const std::size_t offset = (i / 2) * cloud.row_step + (i % 2) * cloud.point_step;
        writeScalar<float>(cloud, offset, static_cast<float>(i + 1));
        writeScalar<double>(cloud, offset + 8, -0.5 - static_cast<double>(i));
        writeScalar<float>(cloud, offset + 16, static_cast<float>(10 + i));
    }
    return cloud;
}

void requirePoint(const Eigen::MatrixXd& matrix, Eigen::Index row,
                  double x, double y, double z)
{
    require(matrix.cols() == 3 && matrix.rows() > row, "unexpected matrix shape");
    require(std::abs(matrix(row, 0) - x) < 1e-6 &&
            std::abs(matrix(row, 1) - y) < 1e-6 &&
            std::abs(matrix(row, 2) - z) < 1e-6, "incorrect point coordinates");
}

template <typename F>
void requireInvalid(F&& operation, const std::string& message)
{
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void checkParsing(tf2_ros::Buffer& buffer)
{
    for (bool big_endian : {false, true}) {
        auto cloud = makeCloud(big_endian);
        const auto matrix = embodied_robot_ros::PointCloudToWorldMatrix(cloud, "sensor", buffer);
        require(matrix.rows() == 4, "expected all four points");
        for (int i = 0; i < 4; ++i) {
            requirePoint(matrix, i, i + 1, -0.5 - i, 10 + i);
        }
        writeScalar<float>(cloud, 24, std::numeric_limits<float>::quiet_NaN());
        writeScalar<double>(cloud, cloud.row_step + 8, std::numeric_limits<double>::infinity());
        const auto filtered = embodied_robot_ros::PointCloudToWorldMatrix(cloud, "sensor", buffer);
        require(filtered.rows() == 2, "non-finite points must be discarded");
        requirePoint(filtered, 0, 1, -0.5, 10);
        requirePoint(filtered, 1, 4, -3.5, 13);
    }
    auto empty = makeCloud(false);
    empty.width = 0;
    empty.data.clear();
    const auto matrix = embodied_robot_ros::PointCloudToWorldMatrix(empty, "sensor", buffer);
    require(matrix.rows() == 0 && matrix.cols() == 3, "empty cloud shape");
    empty.header.frame_id.clear();
    require(embodied_robot_ros::PointCloudToWorldMatrix(empty, "", buffer).rows() == 0,
            "empty source frame should bypass TF");
}

void checkTransform(tf2_ros::Buffer& buffer)
{
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = "world";
    transform.child_frame_id = "sensor";
    transform.transform.translation.x = 10;
    transform.transform.translation.y = 20;
    transform.transform.translation.z = 30;
    // Rotation by 90 degrees around world Z: (x,y,z) -> (-y,x,z).
    transform.transform.rotation.z = std::sqrt(0.5);
    transform.transform.rotation.w = std::sqrt(0.5);
    require(buffer.setTransform(transform, "test", true), "failed to install TF fixture");
    const auto matrix = embodied_robot_ros::PointCloudToWorldMatrix(makeCloud(false), "world", buffer);
    requirePoint(matrix, 0, 10.5, 21, 40);
    requirePoint(matrix, 3, 13.5, 24, 43);
}

void checkErrors(tf2_ros::Buffer& buffer)
{
    auto check = [&](const Cloud& cloud, const std::string& world, const std::string& message) {
        requireInvalid([&] { embodied_robot_ros::PointCloudToWorldMatrix(cloud, world, buffer); }, message);
    };
    auto cloud = makeCloud(false);
    cloud.fields.pop_back();
    check(cloud, "sensor", "missing field accepted");
    cloud = makeCloud(false);
    cloud.fields[0].datatype = Field::UINT8;
    check(cloud, "sensor", "unsupported datatype accepted");
    cloud = makeCloud(false);
    cloud.point_step = 0;
    check(cloud, "sensor", "zero point step accepted");
    cloud = makeCloud(false);
    cloud.fields[0].offset = cloud.point_step - 1;
    check(cloud, "sensor", "out-of-bounds field accepted");
    cloud = makeCloud(false);
    cloud.data.resize(cloud.row_step + cloud.point_step + 19);
    check(cloud, "sensor", "truncated point data accepted");
    cloud = makeCloud(false);
    check(cloud, "", "empty world frame accepted");
    check(cloud, "missing_frame", "unknown TF frame accepted");
}

template <typename Operation>
void requireInvalid(Operation operation)
{
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid point-cloud rejection");
}

template <typename Scalar>
Cloud makeCloud(bool opposite_endian = false)
{
    constexpr std::size_t kAxisCount = 3;
    const std::uint16_t endian_marker = 1;
    const bool host_big_endian = reinterpret_cast<const std::uint8_t*>(&endian_marker)[0] == 0;
    Cloud cloud;
    cloud.header.frame_id = "map";
    cloud.width = 2;
    cloud.height = 1;
    cloud.point_step = kAxisCount * sizeof(Scalar);
    cloud.row_step = cloud.width * cloud.point_step;
    cloud.is_bigendian = host_big_endian != opposite_endian;
    cloud.data.resize(cloud.row_step);
    for (std::size_t axis = 0; axis < kAxisCount; ++axis) {
        sensor_msgs::msg::PointField field;
        field.name = std::array<const char*, kAxisCount>{"x", "y", "z"}[axis];
        field.offset = axis * sizeof(Scalar);
        field.count = 1;
        field.datatype = sizeof(Scalar) == sizeof(float)
            ? sensor_msgs::msg::PointField::FLOAT32 : sensor_msgs::msg::PointField::FLOAT64;
        cloud.fields.push_back(field);
        for (std::size_t point = 0; point < cloud.width; ++point) {
            const Scalar value = point == 0 ? static_cast<Scalar>(axis + 1)
                : std::numeric_limits<Scalar>::quiet_NaN();
            std::array<std::uint8_t, sizeof(Scalar)> bytes{};
            std::memcpy(bytes.data(), &value, sizeof(value));
            if (opposite_endian) std::reverse(bytes.begin(), bytes.end());
            std::copy(bytes.begin(), bytes.end(), cloud.data.begin() + point * cloud.point_step + field.offset);
        }
    }
    return cloud;
}

void checkPrecisionAndFrames(tf2_ros::Buffer& buffer)
{
    const Eigen::RowVector3d expected(1, 2, 3);
    for (const auto& cloud : {makeCloud<float>(), makeCloud<float>(true),
                              makeCloud<double>(), makeCloud<double>(true)}) {
        const auto points = PointCloudToWorldMatrix(cloud, "map", buffer);
        require(points.rows() == 1 && points.cols() == 3 && points.row(0).isApprox(expected),
                "Both scalar precisions and byte orders retain finite XYZ only");
    }
    auto cloud = makeCloud<float>();
    cloud.header.frame_id.clear();
    require(PointCloudToWorldMatrix(cloud, "map", buffer).rows() == 1, "Unframed input retains coordinates");
    cloud.header.frame_id = "sensor";
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "", buffer); });
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = "map";
    transform.child_frame_id = "sensor";
    transform.transform.translation.x = 4.0;
    transform.transform.rotation.w = 1.0;
    require(buffer.setTransform(transform, "coverage36", true), "Static transform accepted");
    const auto moved = PointCloudToWorldMatrix(cloud, "map", buffer);
    require(moved.row(0).isApprox(Eigen::RowVector3d(5, 2, 3)), "World transform follows parent/child convention");
}

void checkMalformedClouds(tf2_ros::Buffer& buffer)
{
    auto cloud = makeCloud<float>();
    cloud.fields.pop_back();
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    cloud = makeCloud<float>();
    cloud.point_step = 0;
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    cloud = makeCloud<float>();
    cloud.fields[0].datatype = sensor_msgs::msg::PointField::INT32;
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    cloud = makeCloud<float>();
    cloud.fields[0].offset = cloud.point_step;
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    cloud = makeCloud<float>();
    cloud.data.resize(1);
    requireInvalid([&] { PointCloudToWorldMatrix(cloud, "map", buffer); });
    cloud = makeCloud<float>();
    cloud.width = 0;
    cloud.data.clear();
    require(PointCloudToWorldMatrix(cloud, "map", buffer).rows() == 0, "Empty cloud retains three-column layout");
}
}  // namespace

int main()
{
    try {
        tf2_ros::Buffer buffer(std::make_shared<rclcpp::Clock>(RCL_ROS_TIME));
        checkParsing(buffer);
        checkTransform(buffer);
        checkErrors(buffer);
        tf2_ros::Buffer platform_buffer(std::make_shared<rclcpp::Clock>(RCL_ROS_TIME));
        checkPrecisionAndFrames(platform_buffer);
        checkMalformedClouds(platform_buffer);
    } catch (const std::exception& error) {
        std::cerr << "whole_body_point_cloud_test: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
