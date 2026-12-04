#pragma once
#include "common/config/analytic_ik_config.h"
// These regressions specify the retained main/hotel algorithm, including its
// historical rotation-waist support. Production MZ2603 now selects express;
// keep the old numerical contract tied to its original YAML snapshot.
inline std::string hotelFixturePath(std::string path) {
    const std::string prefix = "/config/MZ2603";
    const auto at = path.find(prefix);
    if (at != std::string::npos) path.replace(at, prefix.size(), "/test/fixtures/hotel/MZ2603");
    return path;
}
inline YAML::Node loadHotelConfig(const std::string& path) {
    return loadAnalyticIkConfig(hotelFixturePath(path));
}
inline YAML::Node loadHotelYaml(const std::string& path) {
    return YAML::LoadFile(hotelFixturePath(path));
}
