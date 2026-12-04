#include "transport/ros/environment/whole_body_ik_point_cloud.hpp"

#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <rclcpp/time.hpp>
#include <stdexcept>
#include <vector>

namespace embodied_robot_ros {

namespace {

bool IsFinite(const double value)
{
    return std::isfinite(value);
}

bool IsFinite(const Eigen::Vector3d& value)
{
    return IsFinite(value.x()) && IsFinite(value.y()) && IsFinite(value.z());
}

const sensor_msgs::msg::PointField& FindPointField(
    const sensor_msgs::msg::PointCloud2& cloud,
    const std::string& name)
{
    const auto it =
        std::find_if(
            cloud.fields.begin(),
            cloud.fields.end(),
            [&name](const sensor_msgs::msg::PointField& field) {
                return field.name == name;
            });
    if (it == cloud.fields.end()) {
        throw std::invalid_argument("PointCloud2 missing field: " + name);
    }
    return *it;
}

std::size_t PointFieldSize(const sensor_msgs::msg::PointField& field)
{
    switch (field.datatype) {
    case sensor_msgs::msg::PointField::FLOAT32:
        return sizeof(float);
    case sensor_msgs::msg::PointField::FLOAT64:
        return sizeof(double);
    default:
        throw std::invalid_argument(
            "PointCloud2 xyz fields must be FLOAT32 or FLOAT64");
    }
}

bool HostIsBigEndian()
{
    const uint16_t value = 0x0102U;
    return reinterpret_cast<const uint8_t*>(&value)[0] == 0x01U;
}

template <typename Scalar>
Scalar ReadScalar(const uint8_t* data, const bool swap_endian)
{
    std::array<uint8_t, sizeof(Scalar)> bytes{};
    std::memcpy(bytes.data(), data, sizeof(Scalar));
    if (swap_endian) {
        std::reverse(bytes.begin(), bytes.end());
    }

    Scalar value{};
    std::memcpy(&value, bytes.data(), sizeof(Scalar));
    return value;
}

double ReadPointFieldValue(
    const sensor_msgs::msg::PointField& field,
    const uint8_t* point_data,
    const bool swap_endian)
{
    const uint8_t* field_data = point_data + field.offset;
    switch (field.datatype) {
    case sensor_msgs::msg::PointField::FLOAT32:
        return static_cast<double>(ReadScalar<float>(field_data, swap_endian));
    case sensor_msgs::msg::PointField::FLOAT64:
        return ReadScalar<double>(field_data, swap_endian);
    default:
        throw std::invalid_argument(
            "PointCloud2 xyz fields must be FLOAT32 or FLOAT64");
    }
}

void ValidatePointFieldBounds(
    const sensor_msgs::msg::PointField& field,
    const std::size_t point_step)
{
    const std::size_t field_end =
        static_cast<std::size_t>(field.offset) + PointFieldSize(field);
    if (field_end > point_step) {
        throw std::invalid_argument("PointCloud2 xyz field exceeds point_step");
    }
}

Eigen::MatrixXd PointCloudToMatrix(const sensor_msgs::msg::PointCloud2& cloud)
{
    const auto& x_field = FindPointField(cloud, "x");
    const auto& y_field = FindPointField(cloud, "y");
    const auto& z_field = FindPointField(cloud, "z");
    const std::size_t point_step = static_cast<std::size_t>(cloud.point_step);
    const std::size_t row_step = static_cast<std::size_t>(cloud.row_step);
    if (point_step == 0U) {
        throw std::invalid_argument("PointCloud2 point_step must be non-zero");
    }

    ValidatePointFieldBounds(x_field, point_step);
    ValidatePointFieldBounds(y_field, point_step);
    ValidatePointFieldBounds(z_field, point_step);

    const std::size_t point_count =
        static_cast<std::size_t>(cloud.width) *
        static_cast<std::size_t>(cloud.height);
    std::vector<Eigen::Vector3d> valid_points;
    valid_points.reserve(point_count);

    const bool swap_endian = cloud.is_bigendian != HostIsBigEndian();
    const std::size_t max_field_end =
        std::max(
            {static_cast<std::size_t>(x_field.offset) + PointFieldSize(x_field),
             static_cast<std::size_t>(y_field.offset) + PointFieldSize(y_field),
             static_cast<std::size_t>(z_field.offset) + PointFieldSize(z_field)});

    for (std::size_t row = 0; row < cloud.height; ++row) {
        for (std::size_t column = 0; column < cloud.width; ++column) {
            const std::size_t offset = row * row_step + column * point_step;
            if (offset + max_field_end > cloud.data.size()) {
                throw std::invalid_argument("PointCloud2 data buffer is too small");
            }

            const uint8_t* point_data = cloud.data.data() + offset;
            const Eigen::Vector3d point{
                ReadPointFieldValue(x_field, point_data, swap_endian),
                ReadPointFieldValue(y_field, point_data, swap_endian),
                ReadPointFieldValue(z_field, point_data, swap_endian)};
            if (IsFinite(point)) {
                valid_points.push_back(point);
            }
        }
    }

    Eigen::MatrixXd matrix(valid_points.size(), 3);
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        matrix.row(i) = valid_points[static_cast<std::size_t>(i)].transpose();
    }
    return matrix;
}

}  // namespace

Eigen::MatrixXd PointCloudToWorldMatrix(
    const sensor_msgs::msg::PointCloud2& cloud,
    const std::string& world_frame_id,
    const tf2_ros::Buffer& tf_buffer)
{
    Eigen::MatrixXd point_cloud = PointCloudToMatrix(cloud);
    const std::string& source_frame_id = cloud.header.frame_id;
    if (source_frame_id.empty() || source_frame_id == world_frame_id) {
        return point_cloud;
    }
    if (world_frame_id.empty()) {
        throw std::invalid_argument("world_frame_id must be non-empty");
    }

    const tf2::BufferCore& buffer_core = tf_buffer;
    if (!buffer_core._frameExists(world_frame_id) ||
        !buffer_core._frameExists(source_frame_id)) {
        throw std::invalid_argument(
            "TF frame is not available for point cloud transform: " +
            source_frame_id + " -> " + world_frame_id);
    }

    const auto transform =
        buffer_core.lookupTransform(
            world_frame_id,
            source_frame_id,
            tf2_ros::fromRclcpp(rclcpp::Time(cloud.header.stamp)));
    const Eigen::Isometry3d transform_to_world = tf2::transformToEigen(transform);
    for (Eigen::Index row = 0; row < point_cloud.rows(); ++row) {
        const Eigen::Vector3d point = point_cloud.row(row).transpose();
        point_cloud.row(row) = (transform_to_world * point).transpose();
    }
    return point_cloud;
}

}  // namespace embodied_robot_ros
