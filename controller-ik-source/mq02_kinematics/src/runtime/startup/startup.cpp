#include "runtime/startup/startup.h"
#include <cstdlib>
#include <unistd.h>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
bool matrixHasNaN(const Eigen::Matrix4f& matrix)
{
    return matrix.array().isNaN().any();
}

bool fileExists(const std::string& path)
{
    return access(path.c_str(), R_OK) == 0;
}

std::string trimTrailingSlash(std::string path)
{
    while (path.size() > 1 && path.back() == '/') {
        path.pop_back();
    }
    return path;
}

// 命令行显式指定的配置目录；未指定时返回空串（不再有编译期默认型号）。
std::string resolveCfgDirFromArgs(int argc, char** argv)
{
    std::string cfg_dir;
    constexpr const char* kCfgDirPrefix = "cfg_dir:=";
    constexpr const char* kCfgDirArg = "--cfg-dir";

    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index] != nullptr ? argv[index] : "";
        if (arg == kCfgDirArg && index + 1 < argc) {
            cfg_dir = argv[++index];
            continue;
        }
        const auto pos = arg.find(kCfgDirPrefix);
        if (pos != std::string::npos) {
            cfg_dir = arg.substr(pos + std::string(kCfgDirPrefix).size());
        }
    }

    return cfg_dir.empty() ? cfg_dir : trimTrailingSlash(cfg_dir);
}

// 机型选择：环境变量 MQ02_ROBOT_MODEL，取值是 config/ 下的型号目录名
// （酒店 MZ2501_V1.0、物流 MZ2603_V1.0）。未设置时返回空串。
std::string resolveRobotModelFromEnv()
{
    const char* model = std::getenv("MQ02_ROBOT_MODEL");
    if (model == nullptr) {
        return std::string();
    }
    return trimTrailingSlash(std::string(model));
}

std::string joinTopics(const std::vector<std::string>& topics)
{
    std::string output;
    for (const auto& topic : topics) {
        if (!output.empty()) {
            output += ",";
        }
        output += topic;
    }
    return output;
}

}
