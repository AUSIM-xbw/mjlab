from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    # 声明启动参数
    declare_bag_path_arg = DeclareLaunchArgument(
        'bag_path',
        # default_value='/home/mochi/wenbin/data/',
        default_value='/home/robot/Data/robot_arm/rosbag2_20251218_robot_arm_vio/rosbag2_2025_12_18-23_49_11_0.db3',
        description='Path to the ros2bag file'
    )

    declare_play_speed_arg = DeclareLaunchArgument(
        'play_speed',
        default_value='1.0',
        description='Playback speed multiplier'
    )

    declare_bag_topic_arg = DeclareLaunchArgument(
        'bag_topic',
        default_value='/joint_state',
        description='Topic name in bag file containing trajectory data'
    )

    declare_feedback_topic_arg = DeclareLaunchArgument(
        'feedback_topic',
        default_value='/body_state',
        description='Topic name for runtime feedback state'
    )

    declare_topic_control_arg = DeclareLaunchArgument(
        'topic_control',
        default_value='/body_cmd',
        description='Topic name for motor control commands'
    )

    declare_auto_play_arg = DeclareLaunchArgument(
        'auto_play',
        default_value='true',
        description='Whether to auto play after loading bag'
    )

    # 创建节点
    trajectory_player_node = Node(
        package='comm_proxy',
        executable='bag_replay.py',  # 替换为你的可执行文件名
        name='bag_replay',
        output='screen',
        parameters=[
            {'bag_path': LaunchConfiguration('bag_path')},
            {'play_speed': LaunchConfiguration('play_speed')},
            {'bag_topic': LaunchConfiguration('bag_topic')},
            {'feedback_topic': LaunchConfiguration('feedback_topic')},
            {'topic_control': LaunchConfiguration('topic_control')},
            {'joint_names': ['Rarm1_Joint', 'Rarm2_Joint', 'Rarm3_Joint', 'Rarm4_Joint', 'Rarm5_Joint', 'Rarm6_Joint', 'Rarm7_Joint']},
            {'auto_play': LaunchConfiguration('auto_play')},
            {'init_target_joint_angles': [0.4053, 1.1587, 1.2338, 1.3101, 0.2233, -0.1283, -0.0959]},
            {'init_duration': 3.0},
        ]
    )

    # 组装启动描述
    ld = LaunchDescription()
    ld.add_action(declare_bag_path_arg)
    ld.add_action(declare_play_speed_arg)
    ld.add_action(declare_bag_topic_arg)
    ld.add_action(declare_feedback_topic_arg)
    ld.add_action(declare_topic_control_arg)
    ld.add_action(declare_auto_play_arg)
    ld.add_action(trajectory_player_node)

    return ld
