#pragma once

#include <Eigen/Dense>

namespace embodied_robot_model {

struct ESDFMapOptions {
    double resolution = 0.05;
    double default_distance = 0.0;
};

struct ESDFQuery {
    bool observed = false;
    double distance = 0.0;
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
};

class ESDFMap {
public:
    explicit ESDFMap(const ESDFMapOptions& options);

    void Update(const Eigen::MatrixXd& point_cloud);
    ESDFQuery Query(const Eigen::Vector3d& point) const;

private:
    ESDFMapOptions options_;
    Eigen::MatrixXd point_cloud_;
};

}  // namespace embodied_robot_model
