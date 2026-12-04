#!/usr/bin/python3
"""Isolated hotel/express two-hand viewer using the production Preprocess/Solver boundary."""
import argparse
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Point
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray, InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
from interactive_markers.interactive_marker_server import InteractiveMarkerServer

PREFIX = '/ik_mz2603'
NAMES = [f'Waist{i}_Joint' for i in range(1, 4)] + [f'{s}arm{i}_Joint' for s in 'LR' for i in range(1, 8)]


def pose_matrix(pose):
    values = [pose.position.x, pose.position.y, pose.position.z,
              pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    if not np.isfinite(values).all() or np.linalg.norm(values[3:]) < 1e-9:
        raise ValueError('nonfinite pose or zero quaternion')
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    result[:3, 3] = values[:3]
    return result


def as_pose(matrix):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, matrix[:3, 3])
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, Rotation.from_matrix(matrix[:3, :3]).as_quat())
    return pose


def pose_values(pose):
    return [pose.position.x, pose.position.y, pose.position.z,
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]


class Urdf:
    """Independent raw origin/axis FK, also used for actual TCP diagnostics."""
    def __init__(self, path, description_root):
        self.tree = ET.parse(path)
        self.joints = {}
        self.movable = []
        for item in self.tree.getroot().findall('joint'):
            origin = item.find('origin')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            axis = item.find('axis')
            axis = np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1., 0., 0.])
            self.joints[item.find('child').get('link')] = (item.get('name'), item.find('parent').get('link'), transform, axis, item.get('type'))
            if item.get('type') != 'fixed':
                self.movable.append(item.get('name'))
        for mesh in self.tree.getroot().iter('mesh'):
            name = mesh.get('filename')
            candidates = [path.parent / name, description_root / name,
                          description_root / 'meshes' / path.parent.name / Path(name).name]
            if name.startswith('package://'):
                candidates.insert(0, description_root / '/'.join(name.split('/')[3:]))
            found = next((p.resolve() for p in candidates if p.is_file()), None)
            if found is None:
                raise FileNotFoundError(f'mesh not found: {name}')
            mesh.set('filename', found.as_uri())

    def fk(self, values, link):
        result = np.eye(4)
        for _ in range(len(self.joints) + 1):
            if link == 'base_link':
                return result
            name, parent, origin, axis, kind = self.joints[link]
            motion = np.eye(4)
            if kind != 'fixed':
                value = values[name]
                if kind == 'prismatic':
                    motion[:3, 3] = axis * value
                else:
                    motion[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * value).as_matrix()
            result = origin @ motion @ result
            link = parent
        raise ValueError('URDF cycle')


def read_line(process, prefix='', timeout=30):
    # Unbuffered binary pipes avoid select() missing a line in TextIO's buffer.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not select.select([process.stdout], [], [], min(0.2, max(0, deadline-time.monotonic())))[0]:
            if process.poll() is not None:
                raise RuntimeError(f'child exited: {process.returncode}')
            continue
        line = process.stdout.readline().decode().strip()
        if not line:
            raise RuntimeError('child pipe closed')
        if line.startswith(prefix):
            return line[len(prefix):]
    raise TimeoutError(f'waiting for {prefix}')


def send(process, value):
    process.stdin.write((json.dumps(value, allow_nan=False) + '\n').encode())
    process.stdin.flush()


class Viewer(Node):
    def __init__(self, args, children):
        super().__init__(args.model.lower().replace('.', '_') + '_interact')
        self.args, self.children = args, children
        self.session = Path(args.session)
        self.session.mkdir(parents=True, exist_ok=True)
        self.config = yaml.safe_load(Path(args.config).read_text())
        expected_backend = 'hotel' if args.model == 'MZ2501_V1.2' else 'express'
        if self.config['analytic_ik']['implementation'] != expected_backend:
            raise ValueError('selected model and solver backend differ')
        self.tip = '08_link' if expected_backend == 'hotel' else '09_link'
        self.urdf = Urdf(Path(args.urdf), Path(args.description_root))
        general = self.config['general_config']
        self.q = sum((general[f'reset_home_{part}_qpos'] for part in ['waist', 'left', 'right']), [])
        self.values = dict.fromkeys(self.urdf.movable, 0.)
        self.values.update(zip(NAMES, self.q))
        self.targets = [as_pose(self.urdf.fk(self.values, side + 'arm' + self.tip)) for side in 'LR']
        self.sequence, self.calls = 0, 0
        self.last = {'state': 'READY: drag either hand', 'solve_us': 0, 'accepted': True, 'sides': [True, True]}
        self.log_files = []
        self.bridge = self.child([args.binary, args.config], 'solver', pipes=True)
        read_line(self.bridge, '@READY@')
        self.waist = None
        if 'waist_left_crank_joint' in self.urdf.movable:
            if not args.waist_binary:
                raise ValueError('parallel waist requires --waist-binary')
            self.waist = self.child([args.waist_binary, args.urdf], 'waist', pipes=True)
        self.joints = self.create_publisher(JointState, PREFIX + '/joint_states', 10)
        self.status = self.create_publisher(String, PREFIX + '/status', 10)
        self.markers = self.create_publisher(MarkerArray, PREFIX + '/markers', 10)
        description = ET.tostring(self.urdf.tree.getroot(), encoding='unicode')
        params = self.session / 'rsp.yaml'
        params.write_text(yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': description}}}))
        self.child(['/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher', '--ros-args', '--params-file', str(params), '-r', 'joint_states:=' + PREFIX + '/joint_states'], 'rsp')
        self.server = InteractiveMarkerServer(self, PREFIX + '/target')
        for side in range(2):
            marker = InteractiveMarker()
            marker.header.frame_id = 'base_link'
            marker.name = ['left_target', 'right_target'][side]
            marker.description = ['LEFT Larm', 'RIGHT Rarm'][side] + self.tip[:2]
            marker.pose, marker.scale = self.targets[side], 0.23
            center = InteractiveMarkerControl()
            center.always_visible = True
            box = Marker()
            box.type = Marker.CUBE
            box.pose.orientation.w = 1.
            box.scale.x = box.scale.y = box.scale.z = 0.045
            box.color.r, box.color.g, box.color.b, box.color.a = [(1., .45, .1, 1.), (.1, .5, 1., 1.)][side]
            center.markers.append(box)
            marker.controls.append(center)
            for axis, quat in [('x', [1., 0., 0., 1.]), ('y', [0., 0., 1., 1.]), ('z', [0., 1., 0., 1.])]:
                quat = np.array(quat) / np.linalg.norm(quat)
                for mode, label in [(InteractiveMarkerControl.MOVE_AXIS, 'move'), (InteractiveMarkerControl.ROTATE_AXIS, 'rotate')]:
                    control = InteractiveMarkerControl()
                    control.name, control.interaction_mode = label + '_' + axis, mode
                    control.orientation.x, control.orientation.y, control.orientation.z, control.orientation.w = map(float, quat)
                    marker.controls.append(control)
            self.server.insert(marker, feedback_callback=self.feedback)
        self.server.applyChanges()
        self.rviz = None
        self.refresh()
        if not args.no_rviz:
            view = self.session / 'view.rviz'
            view.write_text(Path(__file__).with_name('view.rviz').read_text().replace('/ik_mz2603', PREFIX).replace('MZ2603 V1.1', args.model))
            self.rviz = self.child(['/opt/ros/humble/lib/rviz2/rviz2', '-d', str(view)], 'rviz')
        self.create_timer(.05, self.refresh)
        manifest = vars(args) | {'pid': os.getpid(), 'children': [p.pid for p in children], 'prefix': PREFIX}
        (self.session / 'session.json').write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest), flush=True)

    def child(self, command, name, pipes=False):
        log = open(self.session / (name + '.log'), 'ab', buffering=0)
        self.log_files.append(log)
        process = subprocess.Popen(command, stdin=subprocess.PIPE if pipes else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE if pipes else log, stderr=log, bufsize=0)
        self.children.append(process)
        return process

    def feedback(self, event):
        if event.event_type != InteractiveMarkerFeedback.POSE_UPDATE:
            return
        if event.marker_name not in ('left_target', 'right_target'):
            return
        side = int(event.marker_name == 'right_target')
        self.sequence += 1
        try:
            if event.header.frame_id != 'base_link':
                raise ValueError('frame must be base_link')
            pose = as_pose(pose_matrix(event.pose))
        except ValueError:
            self.last = {'accepted': False, 'state': 'INVALID_TARGET', 'solve_us': 0}
            self.server.setPose(event.marker_name, self.targets[side])
            self.server.applyChanges()
            self.refresh()
            return
        self.targets[side] = pose
        send(self.bridge, {'q': self.q, 'poses': [pose_values(p) for p in self.targets], 'stamp': self.get_clock().now().nanoseconds})
        result = json.loads(read_line(self.bridge, '@RESULT@'))
        self.calls += 1
        previous = self.q
        if result['accepted']:
            self.q = result['q']
        self.last = result | {'state': 'ACCEPTED' if result['accepted'] else 'FAILURE (last pose retained)'}
        try:
            self.refresh()
        except Exception:
            self.q = previous
            send(self.bridge, {'commit': False})
            raise
        send(self.bridge, {'commit': result['accepted']})

    def refresh(self):
        if self.rviz is not None and self.rviz.poll() is not None:
            raise KeyboardInterrupt()
        self.values.update(zip(NAMES, self.q))
        if self.waist is not None:
            send(self.waist, self.values)
            completed = json.loads(read_line(self.waist))
            if completed is None:
                raise RuntimeError('passive waist closure failed; see waist.log')
            self.values.update(completed)
        stamp = self.get_clock().now().to_msg()
        msg = JointState()
        msg.header.stamp = stamp
        msg.name, msg.position = list(self.values), list(map(float, self.values.values()))
        self.joints.publish(msg)
        markers, errors, states = [], [], []
        for side, letter in enumerate('LR'):
            actual = self.urdf.fk(self.values, letter + 'arm' + self.tip)
            target = pose_matrix(self.targets[side])
            pos_error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            rot_error = float(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude())
            errors.append({'position_m': pos_error, 'rotation_rad': rot_error})
            state = 'REACHED' if pos_error <= .001 and rot_error <= .005 else 'APPROXIMATE'
            side_accepted = self.last.get('sides', [self.last['accepted']] * 2)[side]
            if not side_accepted:
                state = 'INVALID_TARGET' if self.last['state'] == 'INVALID_TARGET' else 'FAILURE'
            states.append(state)
            color = (0.1, .9, .3) if state == 'REACHED' else (1., .7, .05) if side_accepted else (1., .15, .1)
            for kind in ('tcp', 'line', 'text'):
                marker = Marker()
                marker.header.frame_id, marker.header.stamp = 'base_link', stamp
                marker.ns, marker.id = kind, side
                marker.pose.orientation.w = 1.
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 1.
                if kind == 'tcp':
                    marker.type, marker.pose = Marker.SPHERE, as_pose(actual)
                    marker.scale.x = marker.scale.y = marker.scale.z = .025
                elif kind == 'line':
                    marker.type, marker.scale.x = Marker.LINE_STRIP, .004
                    marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in [actual[:3, 3], target[:3, 3]]]
                else:
                    marker.type, marker.scale.z = Marker.TEXT_VIEW_FACING, .033
                    marker.pose.position.x = 0.
                    marker.pose.position.y = .7 if side == 0 else -.7
                    marker.pose.position.z = 1.0
                    marker.text = f'{letter}:{state}\n{pos_error*1000:.2f}mm/{np.degrees(rot_error):.2f}deg\nsolve:{self.last["solve_us"]/1000:.2f}ms'
                markers.append(marker)
        self.markers.publish(MarkerArray(markers=markers))
        status = self.last | {'sequence': self.sequence, 'solver_calls': self.calls, 'q': self.q,
                            'errors': errors, 'states': states, 'targets': [pose_values(p) for p in self.targets]}
        self.status.publish(String(data=json.dumps(status)))
        (self.session / 'status.json').write_text(json.dumps(status, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--description-root', required=True)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--waist-binary')
    parser.add_argument('--model', choices=['MZ2603_V1.1', 'MZ2501_V1.2'], default='MZ2603_V1.1')
    parser.add_argument('--domain', type=int, default=193)
    parser.add_argument('--session', default='/tmp/ik-mz2603-rviz')
    parser.add_argument('--no-rviz', action='store_true')
    args = parser.parse_args()
    global PREFIX
    PREFIX = "/ik_mz2501" if args.model == "MZ2501_V1.2" else "/ik_mz2603"
    os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    rclpy.init(args=[])
    probe = Node('mz2603_domain_probe')
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        rclpy.spin_once(probe, timeout_sec=.1)
    others = [name for name, _ in probe.get_node_names_and_namespaces() if name != probe.get_name()]
    probe.destroy_node()
    if others:
        raise RuntimeError(f'domain {args.domain} occupied: {others}; choose another domain')
    children = []
    viewer = None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        viewer = Viewer(args, children)
        rclpy.spin(viewer)
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in reversed(children):
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if viewer is not None:
            viewer.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
