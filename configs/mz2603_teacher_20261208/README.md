# MZ2603 Teacher 2026-12-08 (preflight, NOT a validated baseline)

Parent: cce2dc9bb6d1ad94732f50b65002c5765b8eb691. Previous R8 / Stage 3 remain frozen on main.

User-confirmed simulation targets: 200 Hz Target Pose / IK / body_cmd / body_state; Pitch [0, 0.8] rad (upper limit 0.8, lower bound taken from supplied IK YAML); both arms J6/J7 velocity limit 8 rad/s; waist yaw and both parallel motor MIT gains 2000/200. URDF bytes are unchanged. Only the effective pitch limits in scene.xml and geometry.json change. Keep the existing parallel algorithm, gas spring, motor strokes and simulated transport delays until validated.

Candidate teleop timing: input/prediction/control 5 ms, playback 25 ms, horizon 15 ms, splice threshold 10 ms. 25/15 ms and new weights (18000, 30, .0045, .1) come from the attached configuration; 5 ms input/prediction is a proposed consistent 200 Hz setting to verify. The source bag measured previously has 100 Hz target/IK, so it is not direct 200 Hz performance evidence. 50 Hz source records may be resampled offline, preserving validity/gaps and clearly marking synthesized time.

The two YAMLs here are staged separately from the historical native default. Do not point the old target_feedforward-only native library at this full_dynamics config.

Remaining gate: import the actual new source snapshot, preserve ROS-free adaptation, update the native batch-QP and feedback-dependent force-control ABI, and build both new .so files; validate IK/MPC/effort, physical feasibility at pitch 0.8, 8 rad/s limits, and complete closed loop. No policy training before this gate. Do not use existing R8 checkpoints/data under the new contract.

## Prepared resampling

`uv run python scripts/mz2603_resample_200hz.py <input> --out <new-directory>`

Creates synthetic 5 ms input knots with position interpolation, quaternion SLERP, retained raw arrays and a separate provenance record. Does not bridge gaps over 40 ms or missing poses. The new 200 Hz stream is a synthetic source, not a measured live latency trace. Interpolation core was tested separately against integer epoch timestamps, gaps, invalid poses, antipodal quaternions and singleton trajectories. The entire mjlab pipeline requires local validation.
