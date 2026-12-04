#include "embodied_robot_model/collision_avoidance_task.hpp"

#include "embodied_robot_model/utility.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace embodied_robot_model {

namespace {

constexpr double kSvdTolerance = 1.0e-9;
constexpr double kJacobianTolerance = 1.0e-12;

Eigen::Matrix3d SkewSymmetric(const Eigen::Vector3d& vector)
{
    Eigen::Matrix3d result;
    result << 0.0, -vector.z(), vector.y(),
              vector.z(), 0.0, -vector.x(),
              -vector.y(), vector.x(), 0.0;
    return result;
}

Eigen::MatrixXd TrimToJointColumns(const Eigen::MatrixXd& jacobian, bool enable_chassis)
{
    if (enable_chassis) {
        Eigen::MatrixXd constrained_jacobian = jacobian;
        ApplyPlanarChassisConstraint(constrained_jacobian);
        return constrained_jacobian;
    }
    if (jacobian.cols() <= 6) {
        return Eigen::MatrixXd(jacobian.rows(), 0);
    }
    return jacobian.block(0, 6, jacobian.rows(), jacobian.cols() - 6);
}

struct SphereGeometry {
    double radius = 0.0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d offset_world = Eigen::Vector3d::Zero();
};

struct LinkCollisionGeometry {
    std::string link_name;
    std::vector<SphereGeometry> spheres;
};

LinkCollisionGeometry BuildLinkCollisionGeometry(
    const RobotModel& robot_model,
    const std::string& link_name,
    const RobotKinematicsSnapshot& kinematics)
{
    const LinkModel& link_model = robot_model.GetLinkModel(link_name);
    const Eigen::Isometry3d link_pose =
        kinematics.GetLinkPoseInWorld(link_name);

    LinkCollisionGeometry result;
    result.link_name = link_name;
    result.spheres.reserve(link_model.collision_spheres.size());
    for (const CollisionSphere& sphere : link_model.collision_spheres) {
        const Eigen::Vector3d offset_world =
            link_pose.linear() * sphere.center_in_link;
        SphereGeometry geometry;
        geometry.radius = sphere.radius;
        geometry.center = link_pose.translation() + offset_world;
        geometry.offset_world = offset_world;
        result.spheres.push_back(std::move(geometry));
    }
    return result;
}

struct CollisionConstraint {
    Eigen::MatrixXd jacobian;
    double desired_normal_velocity = 0.0;
};

void ValidateOptions(const CollisionAvoidanceOptions& options)
{
    if (!std::isfinite(options.safety_distance) || options.safety_distance < 0.0) {
        throw std::invalid_argument("Collision safety_distance must be finite and non-negative");
    }
    if (!std::isfinite(options.gain) || options.gain < 0.0) {
        throw std::invalid_argument("Collision gain must be finite and non-negative");
    }
}

double DesiredNormalVelocity(
    const double penetration,
    const CollisionAvoidanceOptions& options)
{
    return options.gain * std::max(0.0, penetration);
}

bool AppendConstraint(
    const Eigen::MatrixXd& point_jacobian,
    const Eigen::Vector3d& normal,
    const double desired_normal_velocity,
    std::vector<CollisionConstraint>& constraints)
{
    if (point_jacobian.rows() != 3) {
        throw std::runtime_error(
            "Collision point jacobian must have exactly three rows");
    }
    if (!point_jacobian.allFinite() || !normal.allFinite() ||
        !std::isfinite(desired_normal_velocity)) {
        throw std::runtime_error("Collision avoidance task contains non-finite input");
    }
    const double normal_norm = normal.norm();
    if (normal_norm <= kJacobianTolerance) {
        return false;
    }

    Eigen::MatrixXd normal_jacobian =
        (normal / normal_norm).transpose() * point_jacobian;
    if (normal_jacobian.size() == 0 ||
        normal_jacobian.cwiseAbs().maxCoeff() <= kJacobianTolerance) {
        return false;
    }
    constraints.push_back({std::move(normal_jacobian), desired_normal_velocity});
    return true;
}

Eigen::VectorXd IsolatedConstraintVelocity(const CollisionConstraint& constraint)
{
    const Eigen::VectorXd qvel =
        DampedLeastSquaresPseudoInverse(constraint.jacobian) *
        Eigen::VectorXd::Constant(1, constraint.desired_normal_velocity);
    if (!qvel.allFinite()) {
        throw std::runtime_error("Self-collision diagnostic produced non-finite velocity");
    }
    return qvel;
}

SelfCollisionContactDiagnostic MakeSelfCollisionDiagnostic(
    const LinkCollisionGeometry& link_a,
    const std::size_t index_a,
    const LinkCollisionGeometry& link_b,
    const std::size_t index_b,
    const double distance_m,
    const double penetration_m,
    const CollisionConstraint& constraint)
{
    const SphereGeometry& sphere_a = link_a.spheres[index_a];
    const SphereGeometry& sphere_b = link_b.spheres[index_b];
    SelfCollisionContactDiagnostic diagnostic;
    diagnostic.link_a = link_a.link_name;
    diagnostic.sphere_a = index_a;
    diagnostic.center_a_world_m = sphere_a.center;
    diagnostic.radius_a_m = sphere_a.radius;
    diagnostic.link_b = link_b.link_name;
    diagnostic.sphere_b = index_b;
    diagnostic.center_b_world_m = sphere_b.center;
    diagnostic.radius_b_m = sphere_b.radius;
    diagnostic.center_distance_m = distance_m;
    diagnostic.surface_clearance_m =
        distance_m - sphere_a.radius - sphere_b.radius;
    diagnostic.penetration_m = penetration_m;
    diagnostic.desired_normal_velocity_mps =
        constraint.desired_normal_velocity;
    diagnostic.isolated_qvel = IsolatedConstraintVelocity(constraint);
    return diagnostic;
}

Eigen::Vector3d CoincidentCenterDirection(const Eigen::MatrixXd& relative_jacobian)
{
    if (relative_jacobian.size() == 0 || !relative_jacobian.allFinite()) {
        return Eigen::Vector3d::Zero();
    }

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        relative_jacobian,
        Eigen::ComputeThinU);
    if (svd.singularValues().size() == 0 ||
        svd.singularValues()(0) <= kJacobianTolerance) {
        return Eigen::Vector3d::Zero();
    }

    Eigen::Vector3d direction = svd.matrixU().col(0);
    Eigen::Index dominant_index = 0;
    direction.cwiseAbs().maxCoeff(&dominant_index);
    if (direction(dominant_index) < 0.0) {
        direction = -direction;
    }
    return direction;
}

std::vector<LinkCollisionGeometry> BuildCollisionGeometry(
    const RobotModel& robot_model,
    const RobotKinematicsSnapshot& kinematics)
{
    std::vector<LinkCollisionGeometry> link_geometry;
    for (const std::string& link_name : robot_model.GetLinkNames()) {
        if (robot_model.GetLinkModel(link_name).collision_spheres.empty()) {
            continue;
        }
        link_geometry.push_back(
            BuildLinkCollisionGeometry(robot_model, link_name, kinematics));
    }
    return link_geometry;
}

using LinkJacobianCache = std::unordered_map<std::string, Eigen::MatrixXd>;

Eigen::MatrixXd PointJacobian(
    const RobotKinematicsSnapshot& kinematics,
    const LinkCollisionGeometry& link,
    const SphereGeometry& sphere,
    const bool enable_chassis,
    LinkJacobianCache& jacobian_cache)
{
    auto [iterator, inserted] = jacobian_cache.try_emplace(link.link_name);
    if (inserted) {
        iterator->second = kinematics.GetLinkJacobian(link.link_name);
    }
    const Eigen::MatrixXd& link_jacobian = iterator->second;
    if (link_jacobian.rows() != 6) {
        throw std::runtime_error("RobotModel link jacobian must have exactly 6 rows");
    }
    const Eigen::MatrixXd point_jacobian =
        link_jacobian.topRows(3) -
        SkewSymmetric(sphere.offset_world) * link_jacobian.bottomRows(3);
    return TrimToJointColumns(point_jacobian, enable_chassis);
}

void AppendEnvironmentConstraints(
    const std::vector<LinkCollisionGeometry>& links,
    const RobotKinematicsSnapshot& kinematics,
    const ESDFMap& esdf_map,
    const bool enable_chassis,
    const CollisionAvoidanceOptions& options,
    std::vector<CollisionConstraint>& constraints,
    LinkJacobianCache& jacobian_cache)
{
    for (const LinkCollisionGeometry& link : links) {
        for (std::size_t index = 0; index < link.spheres.size(); ++index) {
            const SphereGeometry& sphere = link.spheres[index];
            const ESDFQuery query = esdf_map.Query(sphere.center);
            if (!query.observed || query.gradient.isZero(kSvdTolerance)) {
                continue;
            }

            const double penetration =
                sphere.radius + options.safety_distance - query.distance;
            if (penetration <= 0.0) {
                continue;
            }

            AppendConstraint(
                PointJacobian(
                    kinematics, link, sphere, enable_chassis, jacobian_cache),
                query.gradient,
                DesiredNormalVelocity(penetration, options),
                constraints);
        }
    }
}

void AppendSpherePairConstraints(
    const LinkCollisionGeometry& link_a,
    const LinkCollisionGeometry& link_b,
    const RobotKinematicsSnapshot& kinematics,
    const bool enable_chassis,
    const CollisionAvoidanceOptions& options,
    std::vector<CollisionConstraint>& constraints,
    std::vector<SelfCollisionContactDiagnostic>& diagnostics,
    LinkJacobianCache& jacobian_cache)
{
    for (std::size_t index_a = 0; index_a < link_a.spheres.size(); ++index_a) {
        for (std::size_t index_b = 0; index_b < link_b.spheres.size(); ++index_b) {
            const SphereGeometry& sphere_a = link_a.spheres[index_a];
            const SphereGeometry& sphere_b = link_b.spheres[index_b];
            const Eigen::Vector3d delta = sphere_a.center - sphere_b.center;
            const double contact_distance =
                sphere_a.radius + sphere_b.radius + options.safety_distance;
            const double distance = delta.norm();
            const double penetration = contact_distance - distance;
            if (penetration <= 0.0) {
                continue;
            }

            const Eigen::MatrixXd relative_jacobian =
                PointJacobian(
                    kinematics,
                    link_a,
                    sphere_a,
                    enable_chassis,
                    jacobian_cache) -
                PointJacobian(
                    kinematics,
                    link_b,
                    sphere_b,
                    enable_chassis,
                    jacobian_cache);
            const Eigen::Vector3d direction = distance > kSvdTolerance
                ? delta / distance
                : CoincidentCenterDirection(relative_jacobian);
            if (direction.isZero(kJacobianTolerance)) {
                continue;
            }
            if (!AppendConstraint(
                relative_jacobian,
                direction,
                DesiredNormalVelocity(penetration, options),
                constraints)) {
                continue;
            }
            const CollisionConstraint& constraint = constraints.back();
            diagnostics.push_back(MakeSelfCollisionDiagnostic(
                link_a,
                index_a,
                link_b,
                index_b,
                distance,
                penetration,
                constraint));
        }
    }
}

void AppendSelfCollisionConstraints(
    const RobotModel& robot_model,
    const std::vector<LinkCollisionGeometry>& links,
    const RobotKinematicsSnapshot& kinematics,
    const bool enable_chassis,
    const CollisionAvoidanceOptions& options,
    std::vector<CollisionConstraint>& constraints,
    std::vector<SelfCollisionContactDiagnostic>& diagnostics,
    LinkJacobianCache& jacobian_cache)
{
    for (std::size_t index_a = 0; index_a < links.size(); ++index_a) {
        for (std::size_t index_b = index_a + 1; index_b < links.size(); ++index_b) {
            const LinkCollisionGeometry& link_a = links[index_a];
            const LinkCollisionGeometry& link_b = links[index_b];
            if (!robot_model.IsSelfCollisionPairEnabled(
                    link_a.link_name, link_b.link_name)) {
                continue;
            }
            AppendSpherePairConstraints(
                link_a, link_b, kinematics, enable_chassis, options, constraints,
                diagnostics, jacobian_cache);
        }
    }
}

TaskProperty BuildCombinedTask(
    const std::vector<CollisionConstraint>& constraints)
{
    TaskProperty task;
    if (constraints.empty()) {
        return task;
    }

    const Eigen::Index column_count = constraints.front().jacobian.cols();
    task.jacobian.resize(
        static_cast<Eigen::Index>(constraints.size()), column_count);
    Eigen::VectorXd desired_velocity(task.jacobian.rows());
    for (std::size_t index = 0; index < constraints.size(); ++index) {
        const Eigen::Index row = static_cast<Eigen::Index>(index);
        if (constraints[index].jacobian.rows() != 1 ||
            constraints[index].jacobian.cols() != column_count) {
            throw std::runtime_error("Collision constraint dimension mismatch");
        }
        task.jacobian.row(row) = constraints[index].jacobian;
        desired_velocity(row) = constraints[index].desired_normal_velocity;
    }

    task.qvel = DampedLeastSquaresPseudoInverse(task.jacobian) * desired_velocity;
    if (!task.qvel.allFinite()) {
        throw std::runtime_error("Collision avoidance solve produced non-finite velocity");
    }
    return task;
}

}  // namespace

struct CollisionAvoidanceTask::Impl {
    explicit Impl(const RobotModel& robot_model_in, const ESDFMap* esdf_map_in)
        : robot_model(robot_model_in)
        , esdf_map(esdf_map_in)
    {
    }

    const RobotModel& robot_model;
    const ESDFMap* esdf_map;
    std::vector<SelfCollisionContactDiagnostic> last_self_collision_diagnostics;
};

CollisionAvoidanceTask::CollisionAvoidanceTask(
    const RobotModel& robot_model,
    const ESDFMap* esdf_map)
    : impl_(std::make_unique<Impl>(robot_model, esdf_map))
{
}

CollisionAvoidanceTask::~CollisionAvoidanceTask() = default;

void CollisionAvoidanceTask::SetESDFMap(const ESDFMap* esdf_map)
{
    impl_->esdf_map = esdf_map;
}

std::vector<TaskProperty> CollisionAvoidanceTask::Compute(
    const RobotState& state,
    const WholeBodyIKOptions& ik_options,
    const CollisionAvoidanceOptions& options)
{
    return Compute(impl_->robot_model.ComputeKinematics(state), ik_options, options);
}

std::vector<TaskProperty> CollisionAvoidanceTask::Compute(
    const RobotKinematicsSnapshot& kinematics,
    const WholeBodyIKOptions& ik_options,
    const CollisionAvoidanceOptions& options)
{
    ValidateOptions(options);
    impl_->last_self_collision_diagnostics.clear();
    if ((!options.enable_environment || impl_->esdf_map == nullptr) &&
        !options.enable_self_collision) {
        return {};
    }

    const std::vector<LinkCollisionGeometry> link_geometry =
        BuildCollisionGeometry(impl_->robot_model, kinematics);
    std::vector<CollisionConstraint> constraints;
    LinkJacobianCache jacobian_cache;
    if (options.enable_environment && impl_->esdf_map != nullptr) {
        AppendEnvironmentConstraints(
            link_geometry,
            kinematics,
            *impl_->esdf_map,
            ik_options.enable_chassis,
            options,
            constraints,
            jacobian_cache);
    }
    if (options.enable_self_collision) {
        AppendSelfCollisionConstraints(
            impl_->robot_model,
            link_geometry,
            kinematics,
            ik_options.enable_chassis,
            options,
            constraints,
            impl_->last_self_collision_diagnostics,
            jacobian_cache);
    }
    TaskProperty task = BuildCombinedTask(constraints);
    return task.qvel.size() > 0
        ? std::vector<TaskProperty>{std::move(task)}
        : std::vector<TaskProperty>{};
}

const std::vector<SelfCollisionContactDiagnostic>&
CollisionAvoidanceTask::GetLastSelfCollisionDiagnostics() const
{
    return impl_->last_self_collision_diagnostics;
}

}  // namespace embodied_robot_model
