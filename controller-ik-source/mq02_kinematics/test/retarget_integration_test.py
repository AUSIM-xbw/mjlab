#!/usr/bin/env python3
"""Test the production PICO path on an isolated ROS domain without body feedback."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from scipy.spatial.transform import Rotation
import yaml


def matrix(position, quaternion):
    """Convert a wire pose to a homogeneous matrix."""
    value = np.eye(4)
    value[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    value[:3, 3] = position
    return value


def urdf_fk(chain, values):
    """Compose original URDF joint origin/axis transforms independently of IK."""
    result = np.eye(4)
    for joint in chain:
        origin = np.eye(4)
        origin[:3, :3] = Rotation.from_euler('xyz', joint['rpy']).as_matrix()
        origin[:3, 3] = joint['xyz']
        motion = np.eye(4)
        value = values.get(joint['name'], 0.0)
        axis = np.array(joint['axis'])
        if joint['type'] == 'revolute':
            motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
        elif joint['type'] == 'prismatic':
            motion[:3, 3] = axis * value
        if joint['type'] in ('revolute', 'prismatic'):
            lower, upper = joint['limits']
            assert lower - 1e-5 <= value <= upper + 1e-5, joint['name']
        result = result @ origin @ motion
    return result


def run(args):
    """Exercise initialization, frame consumption, diagnostics and output FK."""
    os.environ['ROS_DOMAIN_ID'] = str(120 + os.getpid() % 80)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    source = Path(args.source)
    directory = source / 'config' / args.model
    config = yaml.safe_load((directory / 'analytic_ik_service_node.yaml').read_text())
    settings = config['retarget']
    for key in ['mapping_file', 'reference_file']:
        settings[key] = str((directory / settings[key]).resolve())
    # All topics are private to this test. Deliberately retain initial_at_qpos
    # and body bootstrap settings: reference mode must bypass both.
    settings.update(input_topic='/retarget_test/raw', output_topic='/retarget_test/out',
                    diagnostics_topic='/retarget_test/diagnostics',
                    base_odom_topic='/retarget_test/base_odom')
    settings['check_timestamp'] = not args.no_check_timestamp
    settings['solver_mode'] = args.solver_mode
    settings['temporal_smoothing'] = args.solver_mode == 'chassis-waist'
    general = config['general_config']
    general.update(ik_joint_cmd_topic='/retarget_test/legacy_cmd',
                   ik_joint_trajectory_cmd_topic='/retarget_test/trajectory',
                   body_state_topic='/retarget_test/body',
                   target_pose_topic='/retarget_test/pose',
                   target_gripper_topic='/retarget_test/gripper')
    rclpy.init()
    node = rclpy.create_node('retarget_integration_probe')
    outputs, diagnostics, legacy, legacy_trajectory = [], [], [], []
    pub = node.create_publisher(PoseArray, settings['input_topic'], 1)
    odom_pub = node.create_publisher(Odometry, settings['base_odom_topic'], 1)

    def publish_base_odom():
        """Keep the stationary test base fresh without publishing joint feedback."""
        odom = Odometry()
        odom.header.stamp = node.get_clock().now().to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.orientation.w = 1.0
        odom_pub.publish(odom)

    # Shipped chassis control is disabled, so the production mapper requires
    # measured base odometry. Its first frame latches the hip-derived pose;
    # stationary odometry then retains that pose across these fixed inputs.
    # Refresh at 50 Hz to stay below the configured 250 ms freshness limit.
    odom_timer = node.create_timer(0.02, publish_base_odom)
    # 夹爪走 /target_gripper -> retarget 输出的两个夹爪槽位，与非 retarget 链路
    # 共用同一份 MQ02_Ros 解析（逐侧 NaN 保留上一有效值、默认 [1, 1]）。
    gripper_pub = node.create_publisher(JointState, general['target_gripper_topic'], 1)
    subscriptions = [
        node.create_subscription(JointTrajectory, settings['output_topic'], outputs.append, 10),
        node.create_subscription(DiagnosticArray, settings['diagnostics_topic'], diagnostics.append, 10),
        node.create_subscription(JointState, general['ik_joint_cmd_topic'], legacy.append, 10),
        # legacy 的 JointTrajectory 也必须保持静默：夹爪扩展只动 retarget 线格式，
        # 不许顺带把 legacy 发布漏斗接上。
        node.create_subscription(JointTrajectory, general['ik_joint_trajectory_cmd_topic'],
                                 legacy_trajectory.append, 10)]
    process = None
    report = {'model': args.model, 'solver_mode': args.solver_mode,
              'check_timestamp': settings['check_timestamp']}
    try:
        with tempfile.TemporaryDirectory(prefix='pico_retarget_test_') as temp:
            fixture_path = Path(temp) / 'frame.yaml'
            subprocess.run([args.fixture_generator, '--model', args.model, '--fixture', str(fixture_path)], check=True,
                           stdout=subprocess.DEVNULL)
            fixture = yaml.safe_load(fixture_path.read_text())
            (Path(temp) / 'analytic_ik_service_node.yaml').write_text(yaml.safe_dump(config))
            process = subprocess.Popen([args.executable, '--cfg-dir', temp, '--retarget'],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            def pump(seconds):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.005)
                    assert process.poll() is None, 'production node exited'

            def wait_frame(stamp, minimum_outputs, require_output=True):
                # Debug chassis/waist solves can exceed 250 ms. Wait for the
                # matching frame on both topics; receipt of an older diagnostic
                # or a gripper-only command is not completion of this solve.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    diagnosed = diagnostics and diagnostics[-1].header.stamp == stamp
                    published = (not require_output or
                                 any(output.header.stamp == stamp for output in outputs))
                    if diagnosed and published and len(outputs) >= minimum_outputs:
                        return
                    pump(0.01)
                raise AssertionError(f'frame completion timed out: outputs={len(outputs)}, '
                                     f'expected>={minimum_outputs}, diagnostics={diagnostics[-1:]}')

            deadline = time.monotonic() + 6
            while (pub.get_subscription_count() == 0 or
                   odom_pub.get_subscription_count() == 0) and time.monotonic() < deadline:
                pump(0.05)
            assert pub.get_subscription_count(), 'input subscription unavailable'
            assert odom_pub.get_subscription_count(), 'base odometry subscription unavailable'
            pump(0.2)
            message = PoseArray()
            message.header.frame_id = fixture['frame_id']
            for row in fixture['poses']:
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = map(float, row[:3])
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, row[3:])
                message.poses.append(pose)
            def disable(pose):
                pose.position.x = pose.position.y = pose.position.z = float('nan')
                pose.orientation.x = pose.orientation.y = pose.orientation.z = pose.orientation.w = float('nan')

            idle_start = copy.deepcopy(message)
            for pose in idle_start.poses:
                disable(pose)
            idle_start.header.stamp = node.get_clock().now().to_msg()
            pub.publish(idle_start)
            pump(0.15)
            assert not outputs, 'startup idle frame produced a computed result'
            assert diagnostics[-1].status[0].level == diagnostics[-1].status[0].OK, diagnostics[-1]
            assert 'solve_ms' not in {v.key for v in diagnostics[-1].status[0].values}
            message.header.stamp = node.get_clock().now().to_msg()
            pub.publish(message)
            wait_frame(message.header.stamp, 1)
            assert len(outputs) == 1, f'expected one result, got {len(outputs)}; diagnostics={diagnostics}'
            result = outputs[0]
            assert result.header.stamp == message.header.stamp
            assert result.header.frame_id == settings['output_frame']
            assert len(result.points) == 1
            point = result.points[0]
            assert point.time_from_start.sec == point.time_from_start.nanosec == 0
            assert len(result.joint_names) == len(point.positions) == 36
            assert len(set(result.joint_names)) == 36
            assert result.joint_names[:6] == ['chassis_x', 'chassis_y', 'chassis_yaw',
                                       'Waist1_Joint', 'Waist2_Joint', 'Waist3_Joint']
            # 夹爪紧跟关节块，14 个目标字段整体后移两位。
            assert result.joint_names[20:22] == ['Lgripper_Joint', 'Rgripper_Joint']
            assert result.joint_names[22:] == [f'{side}_target_{field}' for side in ['left', 'right']
                                       for field in ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']]
            assert np.isfinite(point.positions).all() and not point.velocities and not point.accelerations and not point.effort
            # 未收到任何 /target_gripper 之前，两侧夹爪保持构造默认值 1.0。
            assert point.positions[20] == 1.0 and point.positions[21] == 1.0
            assert not legacy, 'reference mode published a legacy actuator command'
            assert not legacy_trajectory, 'reference mode published a legacy trajectory command'
            assert diagnostics, 'missing solve diagnostics'
            assert diagnostics[-1].status[0].hardware_id == args.model, 'diagnostics reported the wrong model'
            solve_diagnostics = {item.key: item.value for item in diagnostics[-1].status[0].values}
            latency_ms = float(solve_diagnostics['receive_to_publish_ms'])
            assert np.isfinite(latency_ms) and latency_ms >= float(solve_diagnostics['solve_ms']) >= 0.0
            assert diagnostics[-1].header.stamp == result.header.stamp
            report['diagnostics'] = solve_diagnostics

            # Independent, unmodified URDF truth. Preserve and expose the known
            # description/analytic calibration residual instead of rewriting URDF.
            fixture_name = args.model.lower().replace('.', '_') + '_retarget_urdf.yaml'
            description = yaml.safe_load((source / 'test/fixtures' / fixture_name).read_text())
            mapping = yaml.safe_load(Path(settings['mapping_file']).read_text())
            world_mapping = np.array(next(item['matrix'] for item in mapping['coordinate_transforms']
                                          if item['robot'] == 'robot_world'))
            values = dict(zip(result.joint_names, point.positions))
            base = np.eye(4)
            base[:3, :3] = Rotation.from_euler('z', values['chassis_yaw']).as_matrix()
            base[:2, 3] = [values['chassis_x'], values['chassis_y']]
            for side, index in [('L', 28), ('R', 29)]:
                expected = world_mapping @ np.array(settings['human_world_T_pico_world']) @ matrix(
                    fixture['poses'][index][:3], fixture['poses'][index][3:]) @ np.array(
                    settings['pico_controller_T_link8'])
                prefix = 'left_target_' if side == 'L' else 'right_target_'
                quaternion = [values[prefix + field] for field in ['qx', 'qy', 'qz', 'qw']]
                assert abs(np.linalg.norm(quaternion) - 1.0) < 1e-12
                published_target = matrix([values[prefix + axis] for axis in ['x', 'y', 'z']], quaternion)
                np.testing.assert_allclose(published_target, expected, atol=1e-10, rtol=0)
                actual = base @ urdf_fk(description['chains'][side], values)
                position = float(np.linalg.norm(expected[:3, 3] - actual[:3, 3]))
                orientation = float(Rotation.from_matrix(expected[:3, :3].T @ actual[:3, :3]).magnitude())
                report[side] = {'urdf_position_error_m': position, 'urdf_orientation_error_rad': orientation}
                assert position < 0.015 and orientation < 0.01, report
            report['target_fields_verified'] = '14 robot_world arm08 fields; controller correction once, before analytic EE'
            # Timestamp bypass must still reject invalid geometry/frame IDs.
            expected_outputs = 1
            for variant in ['duplicate', 'short', 'nan', 'zero_quaternion', 'stale',
                            'future', 'zero_stamp', 'wrong_frame']:
                bad = copy.deepcopy(message)
                if variant != 'duplicate':
                    bad.header.stamp = node.get_clock().now().to_msg()
                if variant == 'short':
                    bad.poses.pop()
                elif variant == 'nan':
                    bad.poses[20].position.x = float('nan')
                elif variant == 'zero_quaternion':
                    bad.poses[18].orientation.x = bad.poses[18].orientation.y = 0.0
                    bad.poses[18].orientation.z = bad.poses[18].orientation.w = 0.0
                elif variant == 'stale':
                    bad.header.stamp.sec -= 2
                elif variant == 'future':
                    bad.header.stamp.sec += 2
                elif variant == 'zero_stamp':
                    bad.header.stamp.sec = bad.header.stamp.nanosec = 0
                elif variant == 'wrong_frame':
                    bad.header.frame_id = 'robot_world'
                pub.publish(bad)
                pump(0.12)
                accepted = args.no_check_timestamp and variant in (
                    'duplicate', 'stale', 'future', 'zero_stamp')
                expected_outputs += int(accepted)
                assert len(outputs) == expected_outputs, f'{variant}: unexpected output count'
                fields = {item.key for item in diagnostics[-1].status[0].values}
                assert ('receive_to_publish_ms' in fields) == accepted
                if accepted:
                    assert outputs[-1].header.stamp == bad.header.stamp
            pump(0.3)
            assert len(outputs) == expected_outputs, 'old target was repeated without new input'
            message.header.stamp = node.get_clock().now().to_msg()
            pub.publish(message)
            expected_outputs += 1
            wait_frame(message.header.stamp, expected_outputs)
            assert len(outputs) == expected_outputs, 'valid input did not recover after rejected frames'
            assert not legacy, 'reference mode leaked an actuator command'
            # The pitch recording has an unavailable left-ankle tracker in all
            # frames. Its NaNs must not suppress valid SMPL/controller targets.
            unavailable_tracker = copy.deepcopy(message)
            unavailable_tracker.poses[25].position.x = float('nan')
            unavailable_tracker.poses[25].orientation.w = float('nan')
            unavailable_tracker.header.stamp = node.get_clock().now().to_msg()
            pub.publish(unavailable_tracker)
            expected_outputs += 1
            wait_frame(unavailable_tracker.header.stamp, expected_outputs)
            assert len(outputs) == expected_outputs, 'optional tracker NaN suppressed a valid retarget frame'
            assert np.isfinite(outputs[-1].points[0].positions).all()
            assert not legacy, 'optional tracker path leaked an actuator command'
            report['optional_tracker_nan_accepted_without_fabricated_pose'] = True
            report['grip_transitions'] = []
            for left_enabled, right_enabled in [(True, False), (False, True), (True, True),
                                                (False, False), (False, False),
                                                (False, True), (True, False), (True, True)]:
                sample = copy.deepcopy(message)
                if not left_enabled:
                    disable(sample.poses[28])
                if not right_enabled:
                    disable(sample.poses[29])
                if not left_enabled and not right_enabled:
                    # Disconnect frames may invalidate the entire body too.
                    for pose in sample.poses:
                        disable(pose)
                before = len(outputs)
                sample.header.stamp = node.get_clock().now().to_msg()
                pub.publish(sample)
                idle = not (left_enabled or right_enabled)
                wait_frame(sample.header.stamp, before + int(not idle), not idle)
                fields = {v.key: v.value for v in diagnostics[-1].status[0].values}
                assert int(fields['left_enabled']) == left_enabled
                assert int(fields['right_enabled']) == right_enabled
                idle = not (left_enabled or right_enabled)
                if idle:
                    assert int(fields['status_code']) == 3 and diagnostics[-1].status[0].level == diagnostics[-1].status[0].OK
                    assert 'solve_ms' not in fields and 'receive_to_publish_ms' not in fields
                    # 双侧松手不再发布失效帧：它与「只更新夹爪」的单发帧同形，单话题上
                    # 无法区分。释放由停更表达，下游按超时处理。
                    assert len(outputs) == before, 'idle input must publish nothing at all'
                else:
                    assert len(outputs) == before + 1, f'single-arm frame rejected: {fields}'
                    current = outputs[-1]
                    assert current.header.stamp == sample.header.stamp
                    assert len(current.joint_names) == len(current.points[0].positions) == 36
                    entries = np.array(current.points[0].positions)
                    disabled = np.zeros(36, dtype=bool)
                    if not left_enabled:
                        disabled[6:13] = disabled[22:29] = True
                    if not right_enabled:
                        disabled[13:20] = disabled[29:36] = True
                    # 夹爪 20:22 恒有效：松开控制器不等于要把夹爪置为无效。
                    assert np.isfinite(entries[20:22]).all(), 'gripper masked by arm enablement'
                    assert np.isnan(entries[disabled]).all() and np.isfinite(entries[~disabled]).all()
                    for enabled, offset, side in [(left_enabled, 22, 'left'), (right_enabled, 29, 'right')]:
                        if enabled:
                            # Inactive-arm gating must not change the same-frame world target.
                            np.testing.assert_allclose(entries[offset:offset + 7], point.positions[offset:offset + 7],
                                                       atol=1e-10, rtol=0)
                        else:
                            assert int(fields[side + '_exact']) == 0
                report['grip_transitions'].append([left_enabled, right_enabled])
            assert not legacy, 'single-arm path published legacy actuator commands'
            assert not legacy_trajectory, 'single-arm path published legacy trajectory commands'

            # ---- 夹爪：与非 retarget 链路等价的独立事件通道 -------------------
            # 此刻 PICO 流是停的（最后一帧是上面的双侧未使能帧），所以夹爪事件必须
            # 自己发得出去。这正是「夹爪不从参考帧借道」的那条语义。
            def publish_gripper(left, right):
                gripper_message = JointState()
                gripper_message.name = ['Lgripper_Joint', 'Rgripper_Joint']
                gripper_message.position = [left, right]
                gripper_pub.publish(gripper_message)

            def close(actual, expected):
                # 夹爪在 C++ 侧是 float32，消息里是 float64：0.3f 会提升成
                # 0.30000001192092896，直接 == 比会假失败。
                return abs(float(actual) - expected) < 1e-6

            solo_base = len(outputs)
            publish_gripper(0.3, float('nan'))
            pump(0.25)
            assert len(outputs) == solo_base + 1, \
                'gripper event did not publish while the skeleton stream was idle'
            solo = outputs[-1]
            assert len(solo.joint_names) == len(solo.points[0].positions) == 36
            solo_values = np.array(solo.points[0].positions)
            assert np.isnan(solo_values[:20]).all() and np.isnan(solo_values[22:]).all(), \
                'gripper-only frame must blank the joint and target fields'
            # 右侧 NaN 保留上一有效值（构造默认 1.0），左侧取新值。
            assert close(solo_values[20], 0.3) and close(solo_values[21], 1.0), \
                'gripper-only frame carried wrong values'
            # 本地时钟域：夹爪事件没有 PICO 源时间戳，不参与源戳的单调门控。
            assert solo.header.stamp != sample.header.stamp, \
                'gripper-only frame reused the source timestamp'
            solo_fields = {v.key: v.value for v in diagnostics[-1].status[0].values}
            assert int(solo_fields['status_code']) == 4 and \
                diagnostics[-1].status[0].level == diagnostics[-1].status[0].OK, \
                'gripper-only diagnostics must be OK'
            # 它不是参考帧，没有任何使能/求解信息，报了只会让下游误读。
            assert 'left_enabled' not in solo_fields and 'right_enabled' not in solo_fields
            assert 'solve_ms' not in solo_fields and 'receive_to_publish_ms' not in solo_fields
            report['gripper_only_frame'] = True

            publish_gripper(float('nan'), 0.7)
            pump(0.25)
            assert len(outputs) == solo_base + 2, 'NaN gripper entry did not publish'
            held = np.array(outputs[-1].points[0].positions)
            assert close(held[20], 0.3) and close(held[21], 0.7), \
                'NaN entry must keep that side previous valid value'

            # 同一轮里夹爪事件与参考帧同时到达：至多发一条输出。两种编排都可能发生
            # （两个 DDS 写可能落在相邻两轮），所以断言真正的不变式——只要这轮出了
            # 参考帧，它就必须带新夹爪值，不能带旧值。
            ride_base = len(outputs)
            publish_gripper(0.9, 0.1)
            ride_frame = copy.deepcopy(message)
            ride_frame.header.stamp = node.get_clock().now().to_msg()
            pub.publish(ride_frame)
            wait_frame(ride_frame.header.stamp, ride_base + 1)
            ride_outputs = outputs[ride_base:]
            assert 1 <= len(ride_outputs) <= 2, \
                'gripper event and reference frame produced too many outputs'
            for candidate in ride_outputs:
                candidate_values = np.array(candidate.points[0].positions)
                if np.isfinite(candidate_values[:20]).any():
                    assert close(candidate_values[20], 0.9) and close(candidate_values[21], 0.1), \
                        'reference frame carried stale gripper values'
            assert any(close(np.array(o.points[0].positions)[20], 0.9) for o in ride_outputs), \
                'gripper update went missing'
            report['gripper_event_channel'] = True

            # 既没有新骨架帧也没有夹爪事件时不得发布任何东西：没有启动补发，也没有
            # 自发帧。这也覆盖了「双侧松手后不再有失效帧」的静默行为。
            settled = len(outputs)
            pump(0.3)
            assert len(outputs) == settled, 'node published without a new frame or gripper event'
            if args.bag:
                import rosbag2_py
                from rclpy.serialization import deserialize_message
                report['record_samples'] = []
                for bag in args.bag:
                    reader = rosbag2_py.SequentialReader()
                    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'),
                                rosbag2_py.ConverterOptions('', ''))
                    # status_code -> 报告里的类别名。4 是夹爪单发帧；bag 回放本身不发夹爪，
                    # 但留全映射以免将来交叠时 KeyError。
                    status_names = {0: 'failed', 1: 'approximate', 2: 'exact', 3: 'idle',
                                    4: 'gripper_only'}
                    counts = {'exact': 0, 'approximate': 0, 'failed': 0, 'idle': 0,
                              'gripper_only': 0, 'waist_clamped': 0}
                    frames = 0
                    while reader.has_next() and frames < 40:
                        topic, data, _ = reader.read_next()
                        if topic != '/pico/skeleton_raw':
                            continue
                        recorded = deserialize_message(data, PoseArray)
                        # Test reception with a current timestamp; preserve every
                        # recorded joint pose. This is not a calibration step.
                        recorded.header.stamp = node.get_clock().now().to_msg()
                        before = len(diagnostics)
                        pub.publish(recorded)
                        pump(0.06)
                        assert len(diagnostics) == before + 1, 'record frame not diagnosed exactly once'
                        fields = {v.key: v.value for v in diagnostics[-1].status[0].values}
                        counts[status_names[int(fields['status_code'])]] += 1
                        counts['waist_clamped'] += int(fields.get('waist_clamped', '0'))
                        frames += 1
                    report['record_samples'].append({'bag': bag, 'frames': frames, **counts})
            report['message_type'] = 'trajectory_msgs/msg/JointTrajectory: one point, 36 values, zero time_from_start'
            report['checks'] = ('production main, no body_state dependency, stationary base odometry, '
                                'once per frame, invalid drops, recovery, URDF FK')
            print(json.dumps(report, indent=2))
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        node.destroy_timer(odom_timer)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--executable', required=True)
    parser.add_argument('--fixture-generator', required=True)
    parser.add_argument('--model', choices=['MZ2501_V1.0', 'MZ2501_V1.2'], default='MZ2501_V1.2')
    parser.add_argument('--solver-mode', choices=['theta', 'chassis-waist'], default='theta')
    parser.add_argument('--no-check-timestamp', action='store_true')
    parser.add_argument('--bag', action='append')
    run(parser.parse_args())
