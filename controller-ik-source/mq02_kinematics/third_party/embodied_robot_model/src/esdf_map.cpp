#include "embodied_robot_model/esdf_map.hpp"

#include <limits>
#include <stdexcept>

namespace embodied_robot_model {

ESDFMap::ESDFMap(const ESDFMapOptions& options)
    : options_(options)
    , point_cloud_(0, 3)
{
}

void ESDFMap::Update(const Eigen::MatrixXd& point_cloud)
{
    if (point_cloud.cols() != 3) {
        throw std::invalid_argument("ESDFMap point cloud must have exactly 3 columns");
    }

    point_cloud_ = point_cloud;
}

ESDFQuery ESDFMap::Query(const Eigen::Vector3d& point) const
{
    ESDFQuery query;

    if (point_cloud_.rows() == 0) {
        query.observed = false;
        query.distance = options_.default_distance;
        query.gradient.setZero();
        return query;
    }

    Eigen::Index nearest_index = 0;
    double nearest_squared_distance = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < point_cloud_.rows(); ++row) {
        const double squared_distance =
            (point - point_cloud_.row(row).transpose()).squaredNorm();
        if (squared_distance < nearest_squared_distance) {
            nearest_squared_distance = squared_distance;
            nearest_index = row;
        }
    }

    const Eigen::Vector3d nearest_point = point_cloud_.row(nearest_index).transpose();
    const Eigen::Vector3d offset = point - nearest_point;

    query.observed = true;
    query.distance = offset.norm();
    if (query.distance > 0.0) {
        query.gradient = offset / query.distance;
    } else {
        query.gradient.setZero();
    }
    return query;
}

}  // namespace embodied_robot_model
