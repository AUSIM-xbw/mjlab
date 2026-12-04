#!/usr/bin/python3
"""Only run on a separate test session: sends real InteractiveMarker feedback."""
import argparse
import copy
import json
import os
import time
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import InteractiveMarkerFeedback
from std_msgs.msg import String

parser = argparse.ArgumentParser()
parser.add_argument('--domain', type=int, required=True)
parser.add_argument('--model', choices=['express', 'hotel'], default='express')
args = parser.parse_args()
prefix = '/ik_mz2501' if args.model == 'hotel' else '/ik_mz2603'
os.environ['ROS_DOMAIN_ID'] = str(args.domain)
os.environ['ROS_LOCALHOST_ONLY'] = '1'
rclpy.init(args=[])
node = Node('mz2603_interaction_check')
latest = None

def receive(msg):
    global latest
    latest = json.loads(msg.data)

sub = node.create_subscription(String, prefix + '/status', receive, 10)
pub = node.create_publisher(InteractiveMarkerFeedback, prefix + '/target/feedback', 10)

def wait(predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if latest and predicate(latest):
            return copy.deepcopy(latest)
    raise AssertionError('deadline waiting for status')

initial = wait(lambda s: pub.get_subscription_count() > 0)
assert initial['solver_calls'] == 0, 'use a fresh test session'

def event(side, pose, valid=True, event_type=InteractiveMarkerFeedback.POSE_UPDATE):
    old = latest['sequence']
    msg = InteractiveMarkerFeedback()
    msg.header.frame_id = 'base_link'
    msg.marker_name = ['left_target', 'right_target'][side]
    msg.event_type = event_type
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = pose[:3]
    msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = pose[3:]
    pub.publish(msg)
    if event_type == InteractiveMarkerFeedback.POSE_UPDATE:
        return wait(lambda s: s['sequence'] > old)

report = []
left = copy.deepcopy(initial['targets'][0]); left[0] += .01
result = event(0, left)
assert result['accepted'], result
assert result['targets'][1] == initial['targets'][1]
assert max(e['position_m'] for e in result['errors']) < .0004, result
report.append(result)
right = copy.deepcopy(initial['targets'][1]); right[2] += .01
result = event(1, right)
assert result['accepted'], result
assert max(abs(a-b) for a, b in zip(result['targets'][0], left)) < 1e-12
assert max(e['position_m'] for e in result['errors']) < .0004, result
assert result['q'] != report[-1]['q']
if args.model == 'express':
    assert result['q'][2] == 0, 'disabled roll must remain reset home'
else:
    assert abs(result['q'][0] - .16) < 1e-6, 'active lift must retain configured target'
report.append(result)
invalid = left[:3] + [0., 0., 0., 0.]
before = copy.deepcopy(result)
result = event(0, invalid)
assert result['state'] == 'INVALID_TARGET'
assert result['solver_calls'] == before['solver_calls'] and result['q'] == before['q']
far = copy.deepcopy(left); far[0] = 10.
result = event(0, far)
assert result['accepted'] and result['states'][0] in ('APPROXIMATE', 'FAILURE')
assert result['errors'][0]['position_m'] > 1.0
report.append(result)
result = event(0, left)
assert result['accepted'], result
report.append(result)
if args.model == 'express':
    # Exercise a finite collision/IK failure without changing production constraints.
    failed = False
    for xyz in [[0., 0., .45], [.1, -.2, .3], [-.3, 0., .5], [0., .5, .8], [.1, 0., 0.]]:
        before = copy.deepcopy(result)
        result = event(0, xyz + left[3:])
        if not result.get('sides', [result['accepted']] * 2)[0]:
            assert result['q'][3:10] == before['q'][3:10], 'failed side changed simulated feedback'
            failed = True
            report.append(result)
            break
    assert failed, 'fixture did not produce a failed solve'
    result = event(0, left)
    assert result['accepted'], result
    report.append(result)
calls = result['solver_calls']
event(0, left, event_type=InteractiveMarkerFeedback.KEEP_ALIVE)
deadline = time.monotonic() + 1
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=.1)
assert latest['solver_calls'] == calls, 'idle/KEEP_ALIVE invoked IK'
print(json.dumps({'model': args.model, 'passed': ['left drag', 'right drag', 'preserved other target', 'URDF TCP error <0.4mm', 'configured waist axis retained', 'invalid quaternion no solve', 'far target marked approximate', 'recovery', 'idle no solve'], 'frames': report}, indent=2))
node.destroy_node()
rclpy.shutdown()
