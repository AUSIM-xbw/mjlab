from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from ament_index_python.packages import get_package_share_directory
import os
import yaml


def load_yaml(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f) or {}


def flatten_params(params, prefix=""):
    flat = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_params(value, name))
        else:
            flat[name] = value
    return flat


def build_node_parameters(config, mpc_yaml, use_sim_time):
    # 新格式：标准 ROS2 params-file，直接透传，保持与板端 --params-file 一致。
    if "/**" in config and "ros__parameters" in config["/**"]:
        return [
            mpc_yaml,
            {
                "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
            },
        ]

    # 旧格式：保留原有 launch 行为，兼容 controller_stage1/controller_stage2 双段结构。
    if "controller_stage1" not in config or "controller_stage2" not in config:
        raise RuntimeError(
            f"Invalid config file: {mpc_yaml} must contain either "
            "'/**.ros__parameters' or both controller_stage1 and controller_stage2"
        )

    mpc_node_params = {}
    mpc_node_params.update(flatten_params(config["controller_stage1"]))
    mpc_node_params.update(flatten_params(config["controller_stage2"]))
    mpc_node_params.update(
        {
            "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
        }
    )
    return [mpc_node_params]


def launch_setup(context, *args, **kwargs):
    pkg_dir = get_package_share_directory("mpc_controller")

    use_sim_time = LaunchConfiguration("use_sim_time")
    robot_version = LaunchConfiguration("robot_version").perform(context)
    urdf_path = LaunchConfiguration("urdf_path").perform(context)
    force_mode = LaunchConfiguration("force_mode").perform(context).lower()
    distillation_mode = LaunchConfiguration("distillation_mode").perform(context)

    # 根据 robot_version 选择配置目录下的 controller.yaml
    mpc_yaml = os.path.join(pkg_dir, "config", robot_version, "controller.yaml")
    config = load_yaml(mpc_yaml)
    node_parameters = build_node_parameters(config, mpc_yaml, use_sim_time)
    # Explicit launch overrides have higher priority than controller.yaml.
    if force_mode != "config":
        if force_mode not in ("true", "false"):
            raise RuntimeError("force_mode must be config, true or false")
        node_parameters.append({"force_mode": force_mode == "true"})
    if urdf_path:
        node_parameters.append({"urdf_path": urdf_path})
    if distillation_mode:
        node_parameters.append({"distillation.mode": distillation_mode})

    mpc_node = Node(
        package="mpc_controller",
        executable="mpc",
        name="mpc",
        output="screen",
        parameters=node_parameters,
    )

    return [mpc_node]


def generate_launch_description():
    declare_args = [
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("robot_version", default_value="MZ2603_V1.0",
                              description="机器人版本: MZ2501_V0.5/V1.0/V1.2 或 MZ2603_V1.0/V1.1"),
        DeclareLaunchArgument("force_mode", default_value="config",
                              description="Startup force mode: config, true or false"),
        DeclareLaunchArgument("urdf_path", default_value="",
                              description="Optional robot URDF override for simulation/test"),
        DeclareLaunchArgument("distillation_mode", default_value="",
                              description="Optional distillation mode override: off, teacher or policy"),
    ]

    return LaunchDescription(declare_args + [OpaqueFunction(function=launch_setup)])
