#!/usr/bin/env python3
"""Verify production entrypoint selection using isolated, idle ROS nodes.

No targets are sent: this checks startup ownership, not motion or IK quality.
The WBC-only fixtures deliberately omit all analytic configuration sections.
"""
import argparse
import copy
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import yaml


def run(args):
    os.environ['ROS_DOMAIN_ID'] = str(30 + os.getpid() % 170)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    import rclpy

    source = Path(args.source)
    base = yaml.safe_load((source / 'config/MZ2501_V1.2/analytic_ik_service_node.yaml').read_text())
    keys = ('activeJoints', 'command_limits', 'jointLimits', 'links',
            'reference_state', 'selfCollision', 'whole_body')
    wbc = {key: copy.deepcopy(base[key]) for key in keys}
    deploy = wbc['whole_body']['deploy_config']
    deploy['urdf_path'] = str(source / 'test/fixtures/wbc_mz2501_v1_2.urdf')
    deploy['ik_options']['static_pcd_path'] = ''
    deploy['ik_options']['cloud_topic'] = ''
    deploy['ik_options']['publish_iteration_inputs'] = False
    prefix = f'/pipeline_startup_{os.getpid()}'
    for key in ('mpc_trajectory', 'full_wbc_mpc_trajectory', 'body_state', 'reference_state'):
        deploy['topic_names'][key] = prefix + '/' + key
    deploy['input_source']['target_pose_topic'] = prefix + '/pose'
    deploy['input_source']['target_gripper_topic'] = prefix + '/gripper'
    rclpy.init()
    observer = rclpy.create_node(f'pipeline_startup_observer_{os.getpid()}')
    try:
        with tempfile.TemporaryDirectory(prefix='pipeline-startup-') as directory:
            path = Path(directory) / 'analytic_ik_service_node.yaml'
            cases = [('general', args.executable, False),
                     ('auto', args.auto_executable, False),
                     ('general', args.executable, True)]
            for entry, executable, parallel in cases:
                config = copy.deepcopy(base if parallel else wbc)
                config['whole_body'] = copy.deepcopy(wbc['whole_body'])
                config['pipelines'] = {'general': {'solvers': []}, 'auto': {'solvers': []}}
                config['pipelines'][entry]['solvers'] = ['jacobian_wbc']
                if parallel:
                    config['pipelines'][entry]['solvers'].insert(0, 'analytic_ik')
                    general = config['general_config']
                    general.update(node_name=f'pipeline_analytic_{os.getpid()}',
                                   initial_from_body_state=True, initial_at_qpos=False,
                                   initial_from_rosbag=False, enable_model_input=False,
                                   reset_action_name='')
                    for key in ('target_pose_topic', 'target_gripper_topic', 'body_state_topic',
                                'ik_joint_cmd_topic', 'ik_joint_trajectory_cmd_topic', 'ik_result_topic'):
                        general[key] = prefix + '/analytic/' + key
                name = f'pipeline_wbc_{entry}_{int(parallel)}_{os.getpid()}'
                config['whole_body']['node_name'] = name
                path.write_text(yaml.safe_dump(config, sort_keys=False))
                with tempfile.TemporaryFile(mode='w+') as output:
                    process = subprocess.Popen([executable, '--cfg-dir', directory],
                                               stdout=output, stderr=subprocess.STDOUT)
                    try:
                        deadline = time.monotonic() + 15.0
                        while time.monotonic() < deadline:
                            if process.poll() is not None:
                                output.seek(0)
                                raise AssertionError(f'{entry} WBC-only exited: {output.read()}')
                            if name in observer.get_node_names():
                                # Discover the body subscription as well: node-name
                                # visibility alone can precede backend initialization.
                                endpoints = observer.get_subscriptions_info_by_topic(prefix + '/body_state')
                                wbc_ready = any(endpoint.node_name == name for endpoint in endpoints)
                                analytic_ready = not parallel or any(
                                    endpoint.node_name == config['general_config']['node_name']
                                    for endpoint in observer.get_subscriptions_info_by_topic(
                                        config['general_config']['body_state_topic']))
                                if wbc_ready and analytic_ready:
                                    break
                            rclpy.spin_once(observer, timeout_sec=0.05)
                        else:
                            output.seek(0)
                            raise AssertionError(f'{entry} WBC-only startup deadline: {output.read()}')
                    finally:
                        if process.poll() is None:
                            process.send_signal(signal.SIGINT)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)

            # Disabled entrypoints must not require a model or a general section.
            path.write_text('pipelines: {general: {solvers: []}, auto: {solvers: []}}\n')
            for executable in (args.executable, args.auto_executable):
                result = subprocess.run([executable, '--cfg-dir', directory],
                                        capture_output=True, text=True, timeout=10)
                assert result.returncode == 0, result.stdout + result.stderr

            # A mixed schema must fail for the intended reason, before model loading.
            path.write_text('pipelines: {general: {solvers: [analytic_ik]}, auto: {solvers: []}}\n'
                            'general_config: {run_whole_body: false}\n')
            result = subprocess.run([args.executable, '--cfg-dir', directory],
                                    capture_output=True, text=True, timeout=10)
            assert result.returncode != 0, 'Mixed schema accepted'
            assert 'cannot be combined with pipelines' in result.stdout + result.stderr, result.stdout + result.stderr
    finally:
        observer.destroy_node()
        rclpy.shutdown()
    print('Production startup: WBC-only (both entries), parallel analytic/WBC, disabled entries and mixed-schema rejection passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--executable', required=True)
    parser.add_argument('--auto-executable', required=True)
    run(parser.parse_args())
