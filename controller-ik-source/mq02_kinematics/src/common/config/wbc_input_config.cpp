#include "common/config/wbc_input_config.h"
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
namespace embodied_robot_deploy {
std::vector<double> ResolveJointJacobianScale(
    const std::vector<std::string>& active_joint_names,
    const std::map<std::string, double>& scale_by_name,
    const std::string& source_name)
{
    if (scale_by_name.empty()) {
        return {};
    }
    std::vector<double> scale(active_joint_names.size(), 1.0);
    for (const auto& [joint_name, value] : scale_by_name) {
        const auto it =
            std::find(active_joint_names.begin(), active_joint_names.end(), joint_name);
        if (it == active_joint_names.end()) {
            throw std::runtime_error(
                "joint_jacobian_scale." + joint_name + " for source '" + source_name +
                "' is not an active joint; known joints: " +
                std::accumulate(
                    active_joint_names.begin(), active_joint_names.end(), std::string(),
                    [](const std::string& acc, const std::string& name) {
                        return acc.empty() ? name : acc + ", " + name;
                    }));
        }
        scale[static_cast<std::size_t>(std::distance(active_joint_names.begin(), it))] =
            value;
    }
    return scale;
}

}
