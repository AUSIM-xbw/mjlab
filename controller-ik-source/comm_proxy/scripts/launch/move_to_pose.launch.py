from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    # left_arm_node = Node(
    #     package='comm_proxy',
    #     executable='move_to_pose.py',
    #     name='left_arm_move_to_pose',
    #     output='screen',
    #     parameters=[{
    #         'target_joint_angles': [-0.4304, 0.1443, -0.01392, -1.3231, 1.6897, -0.0848, 0.0635],
    #         'motion_duration': 3.0,
    #         'kp': [320.0, 240.0, 60.0, 320.0, 60.0, 20.0, 20.0],
    #         'kd': [5.0] * 7,
    #         'speed': 0.0,
    #         'torque': 0.0,
    #         'clip_low': [-10, -10, -0.1, -3, -3, -10, -10],
    #         'clip_high': [10, 10, 0.1, 3, 3, 10, 10],
    #         'dead_zone': [0.001, 0.004, 0.001, 0.001, 0.001, 0.001, 0.001],
    #         'acc_mul': [2., 4., 2., 2., 2., 2., 2.],
    #         'joint_names': ['Larm1_Joint', 'Larm2_Joint', 'Larm3_Joint', 'Larm4_Joint', 'Larm5_Joint', 'Larm6_Joint', 'Larm7_Joint'],
    #         'topic_state': '/body_state',
    #         'topic_cmd': '/body_cmd'
    #     }]
    # )

    right_arm_node = Node(
        package='comm_proxy',
        executable='move_to_pose.py',
        name='right_arm_move_to_pose',
        output='screen',
        parameters=[{
            # 'target_joint_angles': [0.16765, -0.10433, 0.124933, 1.381132, 0.025367, 0.029563, 0.02422332],
            # 'target_joint_angles': [-0.048484,  -0.0015548, 2.56764e-05, 0.0369681, 1.78361, 1.56345, 1.3579],
            'target_joint_angles': [-0.776, -0.141, 0.185, 2.333, 3.002, 1.535, 3.052],
            'motion_duration': 3.0,
            'kp': [320.0, 240.0, 60.0, 320.0, 60.0, 20.0, 20.0],
            'kd': [5.0] * 7,
            'speed': 0.0,
            'torque': 0.0,
            'clip_low': [-10, -10, -0.1, -3, -3, -10, -10],
            'clip_high': [10, 10, 0.1, 3, 3, 10, 10],
            'dead_zone': [0.001, 0.004, 0.001, 0.001, 0.001, 0.001, 0.001],
            'acc_mul': [2., 4., 2., 2., 2., 2., 2.],
            'joint_names': ['Rarm1_Joint', 'Rarm2_Joint', 'Rarm3_Joint', 'Rarm4_Joint', 'Rarm5_Joint', 'Rarm6_Joint', 'Rarm7_Joint'],
            'topic_state': '/body_state',
            'topic_cmd': '/body_cmd'
        }]
    )

    return LaunchDescription([
        right_arm_node,
        # left_arm_node
    ])
