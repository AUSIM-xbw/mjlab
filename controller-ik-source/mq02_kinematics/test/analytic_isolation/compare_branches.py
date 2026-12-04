#!/usr/bin/env python3
"""Build independent original/new numerical cores; compare serialized results.
Run with system Python. Archives are pinned commits, not copies of current code.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tarfile
import yaml

p = argparse.ArgumentParser()
p.add_argument('--work', required=True, type=pathlib.Path)
p.add_argument('--logger', required=True, type=pathlib.Path)
a = p.parse_args()
repo = pathlib.Path(__file__).resolve().parents[2]
a.work.mkdir(parents=True, exist_ok=True)
refs = {'hotel': 'c80ee2c9c34079c34ed31233573544f4982b3863',
        'express': 'db58fd554e5a6343b50ee88fbf15e32221aaa81c'}
for name, ref in refs.items():
    dest = a.work / name
    if not dest.exists():
        archive = a.work / (name + '.tar')
        subprocess.run(['git', 'archive', '-o', str(archive), ref], cwd=repo, check=True)
        dest.mkdir()
        with tarfile.open(archive) as t:
            t.extractall(dest)
core = repo / 'src/solver/analytic_ik/express/core'
express_files = ['kinematic', 'kinematic_waist', 'self_collision_check', 'whole_body_sampling',
                 'whole_body_manipulability', 'waist_heuristic_sample', 'parallel_waist_sampling']
cmake = ['cmake_minimum_required(VERSION 3.16)', 'project(ik_parity LANGUAGES CXX)',
         'set(CMAKE_CXX_STANDARD 17)', 'find_package(Eigen3 REQUIRED)',
         'find_package(yaml-cpp REQUIRED)']
for name in refs:
    for original in (0, 1):
        target = name + ('_original' if original else '_migrated')
        base = a.work / name
        if name == 'express':
            sources = [(base / 'src' if original else core) / (n + '.cpp') for n in express_files]
        else:
            sources = ([base / 'src/kinematic.cpp', base / 'src/self_collision_check.cpp'] if original else
                       [repo / 'src/solver/analytic_ik/hotel/core/kinematic.cpp', repo / 'src/solver/analytic_ik/hotel/core/self_collision_check.cpp'])
        cmake += [f'add_executable({target} "{repo}/test/analytic_isolation/core_replay.cpp" ' +
                  ' '.join('"'+str(s)+'"' for s in sources) + ')',
                  f'target_compile_definitions({target} PRIVATE EXPRESS={int(name == "express")} ORIGINAL={original})',
                  f'target_include_directories({target} PRIVATE "{base}/include" "{repo}/src" "{repo}/include" "{a.logger}/include")',
                  f'target_link_libraries({target} PRIVATE Eigen3::Eigen yaml-cpp "{a.logger}/build/libmorphilog.a" pthread)']
(a.work / 'CMakeLists.txt').write_text('\n'.join(cmake)+'\n')
build = a.work / 'build'
subprocess.run(['cmake', '-S', str(a.work), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release'], check=True)
subprocess.run(['cmake', '--build', str(build), '-j4'], check=True)
report = {'references': refs, 'comparisons': []}
for name in refs:
    models = ['MZ2501_V1.0', 'MZ2501_V1.1', 'MZ2501_V1.2'] if name == 'hotel' else ['MZ2603_V1.0', 'MZ2603_V1.1']
    for model in models:
        original_config = yaml.safe_load((a.work / name / 'config' / model / 'analytic_ik_service_node.yaml').read_text())
        production = yaml.safe_load((repo / 'config' / model / 'analytic_ik_service_node.yaml').read_text())
        keys = ['waist_shoulder', 'left_arm', 'right_arm', 'shoulder_offset'] + (
            ['self_collision_check', 'solver_params', 'links'] if name == 'hotel' else ['wbs_solver'])
        for key in keys:
            if production.get(key) != original_config.get(key):
                raise AssertionError(f'{model}: production numerical section {key} differs from reference')
        for section in ('general_config', 'auto_general_config'):
            for workers in ([None] if name == 'hotel' else [None, 1, 2, 4]):
                files = []
                config = a.work / name / 'config' / model / 'analytic_ik_service_node.yaml'
                variant = 'production' if workers is None else f'workers{workers}'
                if workers is not None:
                    root = yaml.safe_load(config.read_text())
                    root['wbs_solver']['waist_sampling']['parallel_waist_sampling'] = {'enabled': True, 'workers': workers}
                    directory = a.work / 'variants' / model / variant
                    directory.mkdir(parents=True, exist_ok=True)
                    config = directory / 'analytic_ik_service_node.yaml'
                    config.write_text(yaml.safe_dump(root, sort_keys=False))
                for version in ('original', 'migrated'):
                    out = a.work / f'{model}-{section}-{variant}-{version}.txt'
                    subprocess.run([str(build / (name+'_'+version)), str(config), str(out), section], check=True, timeout=300)
                    files.append(out.read_text().splitlines())
                if not files[0] or files[0] != files[1]:
                    raise AssertionError(f'{name}/{model}/{section}/{variant}: numerical outputs differ; see {a.work}')
                report['comparisons'].append({'model': model, 'section': section, 'variant': variant, 'frames': len(files[0]), 'exact_match': True})
report['scope'] = 'Identical complete numerical inputs; synthetic replay, not ROS arrival-sequence or hardware equivalence.'
report['driver_sha256'] = hashlib.sha256((repo / 'test/analytic_isolation/core_replay.cpp').read_bytes()).hexdigest()
report['binary_sha256'] = {name: hashlib.sha256((build / name).read_bytes()).hexdigest()
                           for name in ('hotel_original', 'hotel_migrated', 'express_original', 'express_migrated')}
report['production_numerical_config_equal'] = True
(a.work / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
