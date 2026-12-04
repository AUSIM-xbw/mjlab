#!/usr/bin/env python3
"""Local isolated ROS test. Never run this publisher on a production ROS domain.
Usage: ROS_DOMAIN_ID=217 ROS_LOCALHOST_ONLY=1 python3 -s shared_timeline_probe.py BINARY YAML OUTPUT_DIR
The caller must source the matching ROS/message workspace. The child is always stopped.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import yaml

assert os.environ.get('ROS_DOMAIN_ID') == '217'
assert os.environ.get('ROS_LOCALHOST_ONLY') == '1'
assert 'ROS_DISCOVERY_SERVER' not in os.environ
import rclpy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from morphi_msgs.msg import FsmState

parser = argparse.ArgumentParser()
parser.add_argument('binary')
parser.add_argument('config')
parser.add_argument('output')
parser.add_argument('--urdf', required=True)
args = parser.parse_args()
out = Path(args.output).resolve()
out.mkdir(parents=True, exist_ok=True)
config = yaml.safe_load(Path(args.config).read_text())
params = next(iter(config.values()))['ros__parameters']
params['urdf_path'] = str(Path(args.urdf).resolve())
params['batch_trajectory']['reference_trace'] = {'path': str(out/'reference.csv'), 'max_rows': 50000, 'stride': 1}
(out/'controller.yaml').write_text(yaml.safe_dump({'/**': {'ros__parameters': params}}, allow_unicode=True))
log = (out/'node.log').open('w')
child = subprocess.Popen([str(Path(args.binary).resolve()), '--ros-args', '--params-file', str(out/'controller.yaml'),
                          '-r', '__node:=shared_timeline_isolated'], stdout=log, stderr=log, start_new_session=True)
rclpy.init()
node = rclpy.create_node('shared_timeline_isolated_probe')
state_pub = node.create_publisher(JointState, '/body_state', 10)
fsm_pub = node.create_publisher(FsmState, '/fsm_state', 10)
ik_pub = node.create_publisher(JointTrajectory, '/ik_joint_trajectory_cmd', 10)
batch_pub = node.create_publisher(JointTrajectory, '/mpc_trajectory', 10)
names = [f'{s}arm{i}_Joint' for s in ['L', 'R'] for i in range(1, 8)]
body_names = names + ['Head2_Joint', 'Lgripper_Joint', 'Rgripper_Joint'] + [f'Waist{i}_Joint' for i in range(1, 4)]
q = {n: 0.0 for n in body_names}
q.update(Larm4_Joint=-.3, Rarm4_Joint=.3)
# Reproduce production: gripper feedback is unavailable while arm feedback is valid.
q.update(Lgripper_Joint=float('nan'), Rgripper_Joint=float('nan'))
rows = []
phase = -1

def receive(msg):
    values = {n: [msg.position[i], msg.velocity[i], msg.effort[i]] for i, n in enumerate(msg.name)
              if n in names + ['Head2_Joint'] and i < min(len(msg.position), len(msg.velocity), len(msg.effort))}
    rows.append({'time': time.monotonic(), 'phase': phase, 'joints': values})
    for n, v in values.items():
        if math.isfinite(v[0]):
            q[n] = v[0]

sub = node.create_subscription(JointState, '/body_cmd', receive, 100)
fsm = FsmState()
fsm.state_code = FsmState.STATE_MODEL
fsm.state = 'MODEL'

def feedback(hold_disturbance=0.0):
    state = JointState(name=body_names, position=[q[n] for n in body_names],
                       velocity=[0.0]*len(body_names), effort=[0.0]*len(body_names))
    state.position[body_names.index('Rarm4_Joint')] += hold_disturbance
    state.header.stamp = node.get_clock().now().to_msg()
    state_pub.publish(state)
    fsm.header.stamp = state.header.stamp
    fsm_pub.publish(fsm)

try:
    deadline = time.monotonic()+12
    while time.monotonic() < deadline:
        assert child.poll() is None, 'controller exited; inspect node.log'
        feedback()
        rclpy.spin_once(node, timeout_sec=.02)
        if node.get_publishers_info_by_topic('/body_cmd'):
            break
    assert node.get_publishers_info_by_topic('/body_cmd'), 'no isolated controller publisher'
    assert all(x.node_name == 'shared_timeline_isolated' for x in node.get_publishers_info_by_topic('/body_cmd'))
    # No target messages yet: startup must hold the first valid pose, send
    # finite torque, and resist feedback drift without chasing that drift.
    hold_start = time.monotonic()
    while time.monotonic()-hold_start < 1.0:
        feedback(.015 if time.monotonic()-hold_start > .5 else 0.0)
        rclpy.spin_once(node, timeout_sec=.02)
    held = [r for r in rows if r['time'] > hold_start+.25]
    assert len(held)>15, 'missing startup hold commands'
    assert all(all(n in r['joints'] and all(math.isfinite(v) for v in r['joints'][n])
                   for n in names) for r in held), 'startup torque frame is not finite'
    assert all(abs(r['joints']['Rarm4_Joint'][0]-.3)<1e-9 for r in held), 'hold follows feedback drift'
    assert any(abs(r['joints'][n][2])>1e-4 for r in held for n in names), 'no computed feedforward torque'
    (out/'startup_hold.json').write_text(json.dumps({'frames':len(held),
        'Rarm4_position':held[-1]['joints']['Rarm4_Joint'][0],
        'last_arm_q_v_effort':held[-1]['joints']},indent=2))
    start = time.monotonic()
    wall_start = node.get_clock().now().nanoseconds
    next_pub = start
    while time.monotonic()-start < 6.5:
        now = time.monotonic()
        if now >= next_pub:
            phase = min(2, int((now-start)/2))
            fsm.state_code = FsmState.STATE_TELEOP if phase == 1 else FsmState.STATE_MODEL
            fsm.state = 'TELEOP' if phase == 1 else 'MODEL'
            feedback()
            stamp = node.get_clock().now()
            for streaming, pub in [(False, batch_pub), (True, ik_pub)]:
                msg = JointTrajectory()
                msg.header.stamp = stamp.to_msg()
                msg.joint_names = names + ['Head2_Joint', 'unknown_joint', 'Lgripper_Joint', 'Rgripper_Joint']
                for step in ([0] if streaming else range(11)):
                    t = stamp.nanoseconds + step*20000000
                    elapsed = (t-wall_start)*1e-9
                    point = JointTrajectoryPoint()
                    # IK duration deliberately unrelated; only header is its source time.
                    point.time_from_start.sec = 0 if streaming else t//1000000000
                    point.time_from_start.nanosec = 0 if streaming else t%1000000000
                    point.positions = [(-.3 if n == 'Larm4_Joint' else .3 if n == 'Rarm4_Joint' else 0)
                                       + .03*math.sin(2*elapsed) + (-.02 if streaming else .02) for n in names]
                    point.positions[names.index('Rarm3_Joint')] = float('nan')
                    point.positions.extend([float('nan'), float('nan'), .5, .5])
                    msg.points.append(point)
                pub.publish(msg)
            next_pub += .02
        rclpy.spin_once(node, timeout_sec=.001)
    (out/'commands.json').write_text(json.dumps(rows, indent=2))
    summary = {}
    for p in range(3):
        valid = [r for r in rows if r['phase'] == p and r['time'] > start+2*p+.3]
        selected = [n for n in names if n != 'Rarm3_Joint']
        assert len(valid) > 20, (p, len(valid))
        assert all(all(n in r['joints'] and all(math.isfinite(v) for v in r['joints'][n])
                       for n in selected) for r in valid), ('nonfinite selected command', p)
        assert all(all(math.isnan(v) for v in r['joints']['Rarm3_Joint']) for r in valid), 'NaN ownership lost'
        if p != 1:
            assert all(all(math.isnan(v) for v in r['joints']['Head2_Joint']) for r in valid), 'NaN head was restored from history'
        gaps = [b['time']-a['time'] for a, b in zip(valid, valid[1:])]
        summary[p] = {'frames': len(valid), 'max_gap_ms': max(gaps)*1000,
                      'Rarm4_q_range': [min(r['joints']['Rarm4_Joint'][0] for r in valid),
                                       max(r['joints']['Rarm4_Joint'][0] for r in valid)]}
    # Check references too: finite braking/holding commands alone do not prove
    # that either input source was admitted to the shared timeline.
    trace = list(csv.DictReader((out/'reference.csv').open()))
    assert trace and len({r['epoch'] for r in trace}) == 1, 'timeline reset at source switch'
    joint_trace = [r for r in trace if r['joint'] == 'Rarm4_Joint']
    sequences = sorted({int(r['sequence']) for r in joint_trace})
    assert all(b==a+1 for a,b in zip(sequences,sequences[1:])), 'reference gap at switch'
    assert all(r['braking']=='0' for r in joint_trace), 'braking at switch'
    for p in range(3):
        active = [r for r in joint_trace if start+2*p+.3 < int(r['steady_ns'])*1e-9 < start+(6.5 if p==2 else 2*p+2)]
        assert active, ('no internal references',p)
        assert all(int(r['source']) == (1 if p==1 else 2) for r in active), ('wrong source',p)
        assert all(r['braking']=='0' for r in active), ('unexpected brake',p)
        sequences = sorted({int(r['sequence']) for r in active})
        assert len(sequences)>20 and all(b==a+1 for a,b in zip(sequences,sequences[1:])), ('reference gap',p)
        summary[p]['reference_sequences'] = len(sequences)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
finally:
    node.destroy_node()
    rclpy.shutdown()
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)
    log.close()
