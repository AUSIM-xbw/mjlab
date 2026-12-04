#include "common/config/general_config.h"

#include <array>
#include <cstdio>
#include <string>

namespace {

bool expect(bool condition, const std::string& context)
{
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", context.c_str());
    }
    return condition;
}

// 只接受明确的配置拒绝；不能让旧 YAML catch 静默返回默认配置而通过负例。
bool rejectsConfig(const YAML::Node& node, bool rotation_waist)
{
    try {
        loadGeneralConfig(node, rotation_waist);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

YAML::Node loadModel(const char* model)
{
    return YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) + "/config/" +
        model + "/analytic_ik_service_node.yaml");
}

// 机型来源必须是 waist_type；两种 schema 的切换不能改变 model/auto 的话题路由。
bool checkModelRouting()
{
    bool ok = true;
    for (const char* model : {
             "MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2", "MZ2603_V1.0"}) {
        const auto root = loadModel(model);
        const bool rotation_waist =
            root["waist_shoulder"]["waist_type"].as<std::string>() == "rotation";
        const auto base = loadGeneralConfig(root["general_config"], rotation_waist);
        const auto automatic =
            loadGeneralConfig(root["auto_general_config"], rotation_waist);
        ok = expect(base.main_loop_rate_hz == 50.0 && automatic.main_loop_rate_hz == 50.0 &&
            !base.enable_model_input && automatic.enable_model_input == !rotation_waist &&
            !automatic.target_pose_arms_in_arm_base_link &&
            automatic.target_pose_topics == std::vector<std::string>{"/auto/target_pose"} &&
            automatic.target_gripper_topics == std::vector<std::string>{"/auto/target_gripper"} &&
            automatic.ik_joint_trajectory_cmd_topic == "/auto/ik_joint_trajectory_cmd",
            std::string(model) + " model/auto routing") && ok;
    }
    return ok;
}

// 验证加载层保留全部 gate 组合，包括 hold 模式；是否最终固定 reset 由节点测试验证。
// 每例克隆生产段，防止 YAML 节点共享导致前一组合污染后续输入。
bool checkRotationGates()
{
    const auto root = loadModel("MZ2603_V1.0");
    bool ok = true;
    for (const char* section : {"general_config", "auto_general_config"}) {
        const auto production = loadGeneralConfig(root[section], true);
        ok = expect(production.waist_control_mode == "operator_passive" &&
            production.waist1_enabled && production.waist2_enabled == (std::string(section) == "general_config") &&
            !production.waist3_enabled,
            std::string(section) + " Express branch passive defaults preserved") && ok;
        for (const char* mode : {"operator_active", "operator_passive", "hold"}) {
            for (int mask = 0; mask < 8; ++mask) {
                auto node = YAML::Clone(root[section]);
                node["waist_control_mode"] = mode;
                node["waist1_enabled"] = (mask & 1) != 0;
                node["waist2_enabled"] = (mask & 2) != 0;
                node["waist3_enabled"] = (mask & 4) != 0;
                const auto parsed = loadGeneralConfig(node, true);
                ok = expect(parsed.waist_control_mode == mode &&
                    parsed.waist_control_mode_explicit &&
                    parsed.waist1_enabled == ((mask & 1) != 0) &&
                    parsed.waist2_enabled == ((mask & 2) != 0) &&
                    parsed.waist3_enabled == ((mask & 4) != 0),
                    std::string(section) + " " + mode + " gate mask " +
                        std::to_string(mask)) && ok;
            }
        }
        auto omitted = YAML::Clone(root[section]);
        omitted.remove("waist1_enabled");
        ok = expect(loadGeneralConfig(omitted, true).waist1_enabled,
            std::string(section) + " omitted yaw gate retains enabled default") && ok;

        for (const char* invalid : {"null", "[]", "{}", "[true]",
                                    "invalid", "0", "1", "0.5"}) {
            auto node = YAML::Clone(root[section]);
            node["waist1_enabled"] = YAML::Load(invalid);
            ok = expect(rejectsConfig(node, true),
                std::string(section) + " rejects yaw gate " + invalid) && ok;
            // 旧字段解析失败也不能绕过新 gate 的严格校验。
            node["initial_from_body_state"] = YAML::Load("[]");
            ok = expect(rejectsConfig(node, true),
                std::string(section) + " malformed legacy field must not mask yaw gate") && ok;
        }
        for (const char* mode : {"disabled", "active", "passive", "hold"}) {
            auto node = YAML::Clone(root[section]);
            node["waist1_mode"] = mode;
            ok = expect(rejectsConfig(node, true),
                std::string(section) + " rejects mixed rotation/lift schema") && ok;
            node.remove("waist1_enabled");
            ok = expect(rejectsConfig(node, true),
                std::string(section) + " rejects rotation mode-only schema") && ok;
        }
    }
    return ok;
}

// 酒店三款机型继续使用四态升降控制。全局主动+逐轴被动仍非法，
// 全局 hold 接受四态并由节点覆盖；新 rotation 字段不得渗透进 lift schema。
bool checkLiftModesUnchanged()
{
    constexpr std::array<Waist1Mode, 4> MODES = {
        Waist1Mode::kDisabled, Waist1Mode::kActive,
        Waist1Mode::kPassive, Waist1Mode::kHold};
    constexpr std::array<const char*, 4> MODE_NAMES = {
        "disabled", "active", "passive", "hold"};
    bool ok = true;
    for (const char* model : {"MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2"}) {
        const auto root = loadModel(model);
        for (const char* section : {"general_config", "auto_general_config"}) {
            const std::string context = std::string(model) + " " + section;
            const auto production = loadGeneralConfig(root[section]);
            const bool automatic = std::string(section) == "auto_general_config";
            const bool passiveProfile = std::string(model) == "MZ2501_V1.2";
            ok = expect(production.waist1_mode ==
                    (automatic ? (passiveProfile ? Waist1Mode::kPassive :
                        Waist1Mode::kHold) : Waist1Mode::kActive) &&
                production.waist_control_mode ==
                    (automatic || passiveProfile ? "operator_passive" : "operator_active") &&
                production.waist2_enabled && production.waist3_enabled,
                context + " production modes must match the selected model") && ok;
            for (const char* global_mode : {"operator_active", "operator_passive", "hold"}) {
                for (std::size_t i = 0; i < MODES.size(); ++i) {
                    auto node = YAML::Clone(root[section]);
                    node["waist_control_mode"] = global_mode;
                    node["waist1_mode"] = MODE_NAMES[i];
                    if (std::string(global_mode) == "operator_active" &&
                        MODES[i] == Waist1Mode::kPassive) {
                        ok = expect(rejectsConfig(node, false),
                            context + " rejects active/passive combination") && ok;
                    } else {
                        const auto parsed = loadGeneralConfig(node);
                        ok = expect(parsed.waist1_mode == MODES[i] &&
                            parsed.waist_control_mode == global_mode,
                            context + " retains " + global_mode + "/" + MODE_NAMES[i]) && ok;
                    }
                }
            }
            auto node = YAML::Clone(root[section]);
            node["waist1_enabled"] = false;
            ok = expect(rejectsConfig(node, false),
                context + " rejects rotation yaw gate") && ok;
            node.remove("waist1_mode");
            ok = expect(rejectsConfig(node, false),
                context + " rejects gate-only lift schema") && ok;
            node.remove("waist1_enabled");
            ok = expect(loadGeneralConfig(node).waist1_mode == Waist1Mode::kActive,
                context + " absent lift mode retains active default") && ok;
            node["waist1_mode"] = "invalid";
            ok = expect(rejectsConfig(node, false),
                context + " rejects invalid lift mode") && ok;
        }
    }
    return ok;
}

bool checkMainLoopRates()
{
    bool ok = true;
    const auto custom = YAML::Load(
        "general_config: {main_loop_rate_hz: 125.0}\n"
        "auto_general_config: {main_loop_rate_hz: 50.0}\n"
        "retarget: {rate_hz: 30.0}\n");
    ok = loadGeneralConfig(custom["general_config"]).main_loop_rate_hz == 125.0 &&
        loadGeneralConfig(custom["auto_general_config"]).main_loop_rate_hz == 50.0 && ok;
    ok = loadGeneralConfig(YAML::Load("{}")).main_loop_rate_hz == 50.0 && ok;
    for (const char* invalid : {"0", "-1", ".nan", ".inf", "-.inf", "null",
                                "fast", "[]", "{}", "1e20", "1e-20"}) {
        bool rejected = false;
        try {
            // A malformed legacy field must not hide an invalid loop rate.
            loadGeneralConfig(YAML::Load(std::string("initial_at_qpos: []\nmain_loop_rate_hz: ") + invalid));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) std::fprintf(stderr, "Accepted invalid main_loop_rate_hz: %s\n", invalid);
        ok = rejected && ok;
    }
    return ok;
}

// Invalid timeout must fail before legacy-field fallback can hide it; sections
// remain independent and missing keys retain the documented 300 ms default.
bool checkPoseResyncTimeouts()
{
    bool ok = expect(loadGeneralConfig(YAML::Load("{}")).target_pose_resync_timeout_sec == 0.3,
                     "default pose resync timeout");
    const auto sections = YAML::Load(
        "general_config: {target_pose_resync_timeout_sec: 0.45}\n"
        "auto_general_config: {target_pose_resync_timeout_sec: 0.6}\n");
    ok = expect(loadGeneralConfig(sections["general_config"]).target_pose_resync_timeout_sec == 0.45 &&
                loadGeneralConfig(sections["auto_general_config"]).target_pose_resync_timeout_sec == 0.6,
                "independent section timeouts") && ok;
    for (const char* invalid : {"0", "-1", ".nan", ".inf", "-.inf", "null", "slow", "[]", "{}"}) {
        ok = expect(rejectsConfig(YAML::Load(
            std::string("initial_at_qpos: []\ntarget_pose_resync_timeout_sec: ") + invalid), false),
            std::string("reject invalid pose resync timeout: ") + invalid) && ok;
    }
    return ok;
}

}  // namespace

int main()
{
    try {
        bool ok = checkModelRouting();
        ok = checkMainLoopRates() && ok;
        ok = checkPoseResyncTimeouts() && ok;
        ok = checkRotationGates() && ok;
        ok = checkLiftModesUnchanged() && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[FAIL] unexpected configuration exception: %s\n", error.what());
        return 1;
    }
}
