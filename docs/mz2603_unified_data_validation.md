# MZ2603 Unified Policy 200 Hz data validation

The data contract is `unified_teacher_200hz_v1`. Each data row represents a
completed 5 ms physics step and preserves the exact decision clock. The frozen
Teacher is `55af492238ad869ba2a7c7b573818cea8287bcab`. The collector rebuilds
every new action, reference and receipt by running that Teacher, the native
executor and MJLab physics with the same configuration and assets as acceptance.

## Source provenance and timing

The frozen source list comes from the previous grouped corpus assignment.
It contains 341 Train recordings (6.085 h), 31 Validation recordings (0.567 h)
and 31 Test recordings (0.537 h). These durations describe the original input
recordings. `frozen_sources.json` records the split and corpus-plan hashes,
source recording SHA-256 values and the underlying recording-part hashes.

Offline preparation uses linear XYZ and short-arc quaternion SLERP on the 5 ms
grid. It holds invalidity in interpolation intervals with missing endpoints and
leaves gaps longer than 40 ms empty. The NPZ preserves the original source and
arrival stamps and full raw validity alongside the derived events. Its derived
arrival schedule models the original arrival offsets for synthesis. The host
only consumes each derived event once its recorded availability is reached.
The synthetic schedule provides no measurement of real 200 Hz transport delay.

The normalized 482 inputs use the shared host observation rules and the
preceding actual executor receipt. Startup seeds nominal q from measured q and
nominal v/a with zeros. Measured v remains in the physical history. The causal
pack stores the available event flag, selected source and arrival stamps, raw
hand validity, and host reseed flag.
Teacher-forced IK history only receives an update after the corresponding
native IK event is admitted, matched by decision time, event ID and source
stamp. Roll is fixed at zero and the input uses the native 16-joint name order.
Normalizers use unique Train source recordings only. The accepted acceleration
label requires fresh feedback, tracking, a 5 ms native interval and agreement
between the actual preceding receipt and the Teacher's start q/v and previous a.
The full waveform retains hold, brake, reuse, joint health and contact.

Auxiliary reference nodes use exact per-axis stamps on the four-point grid
starting at decision time minus 25 ms. Missing nodes remain masked in place.
Off-grid and nonfinite nodes are counted and excluded. The replay provenance
includes native/configuration, source URDF, scene and measured-arm helper
hashes. New collectors emit `native_clock.npz` with ABI start, period and
command validity. For the pilot acceptance waveform, the packer derives start
and period only when a full aligned TRACKING grid and its recorded endpoint
prove the interval. Other such legacy-clock rows retain a missing sentinel.

## Pilot evidence

| Split | Frozen source IDs | Complete trajectories | Physics ticks | Unique acceleration-supervised ticks | Declared reference nodes |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 329, 334, 801, 1149, 1197 | 5/5 | 27,893 | 25,983 | 1,731,888 |
| Validation | 365, 467, 1029 | 3/3 | 33,943 | 33,040 | 2,145,664 |

The eight GPU trajectories had zero unmatched reference nodes and zero tracking
axis ticks with conflicting receipt q/v/a. Every control tick has the
corresponding pre- and post-physics state. Train normalization retained SHA-256
`8a5fe6c710e6d3b76c9e72b203ce2f0a10ce3d22f7c69aaed225afcfb676399d` when
Validation was appended.

The original pilot pack was stored for reproducibility. In `packs_exact_start`
the first frame nominal velocity matches the independent runtime reset. Its
manifest SHA-256 is
`2d5f48b09aa638e7404e477b9301ee86aa1918a4751d344cff57ee128cccdbdb`.
All other observation frames, physical joint velocities, and action,
reference and IK labels match the original pilot exactly.

No pilot episode had a measured joint-limit excursion above 1 mrad or a severe
outward detachment under the acceptance collector's detector. Measured roll
stayed below 3e-8 rad in absolute value. Six episodes had some
self-contact penetration above 1 mm. Train 334 peaked at 4.27 mm over nine
ticks above threshold. Validation 467 recorded 62 such ticks, with a 4.04 mm
peak. The collector preserves these trajectories with explicit contact
waveforms and counts. Individual fitted Teacher hand delays ranged from 45 to
50 ms on the pilot. The recorded physical metrics retain the per-hand raw,
fixed-50-ms and fitted-delay errors.

A separate CPU end-to-end run of Train source 664 used the new collector with
original ABI clock recording. It completed all 1,391 physics ticks and packed
1,331 acceleration-supervised ticks. All 84,448 declared reference nodes
matched. The CPU run was a collection smoke test separate from the GPU pilot.

Local evidence is under `artifacts/mz2603_unified_200hz/`.

| Artifact | Path |
| --- | --- |
| Frozen grouped inputs and source hashes | `frozen_sources.json` |
| Pilot source inputs and membership | `pilot/inputs/`, `pilot/selection.json` |
| Native Teacher metrics, IK events and physical waveforms | `pilot/teacher/{train,validation}/` |
| Original and corrected pilot packs, label audit and Train-only normalizers | `pilot/packs/`, `pilot/packs_exact_start/`, `pilot/pack_exact_start_audit.json` |
| Native ABI clock recording and CPU smoke packs | `collect_smoke/` |
| Full prepared source cohort split and hash verification | `formal_inputs/group_audit.json` |

## Wider cohort

All 403 original recordings were independently resampled and their prepared
input hashes were verified. An independent audit of the 341 Train recordings
checked 1,079,415 original targets and 4,316,460 derived targets. Both original
gaps above 40 ms remained empty between source frames, and 3,972 interpolated
hand poses with missing endpoints remained masked. The clock, translation
LERP and quaternion short-arc checks found no violations. See
`formal_inputs/train_prepared_clock_audit.json`.

The first eight of the formal Validation run
completed 96,081 physical ticks. The corresponding data packs contain 95,403
unique acceleration-supervised ticks and use the recorded native ABI clocks.
Every declared reference stamp in this batch matched its exact grid slot.
The three repeated pilot sources had bitwise-equal measured state, commands,
raw and applied acceleration, native reference nodes, status and clock data
in CUDA batches of three and eight. See `formal_validation/batch_replay_audit.json`.

The additional 15-source Train selection is frozen in
`formal_inputs/train_widening_15_workspace.json`. It covers 15 distinct
combinations of duration, recorded arm speed and bilateral target direction
excursion, spanning three recording dates. Recorded arm-speed P95 ranges
from 1.99 to 4.39 rad/s across those sources. Duration ranges from 32.3 to
78.4 s, totaling 845.1 s before collection.

Measured waist excursions in the original 341 Train sources were below
0.00115 rad using the per-axis P95–P05 range. The broader sample therefore
uses the variation in azimuth and elevation from the neutral shoulder
midpoint to the recorded wrist midpoint as a spatial proxy. Selection never
uses model error, native Teacher output or held-out sources. Actual
simulation-induced waist motion requires separate measurement in the new
Teacher waveform.

## Reproduce

Use the validated Teacher build and the measured-arm shared library as
`$UNIFIED_NATIVE` and `$UNIFIED_ARM_ANGLE` below. Use a fresh output directory.
The logged pilot inputs remain immutable. No old action or reference targets
are read by collection.

```bash
out=artifacts/mz2603_unified_200hz/replay_664
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py collect \
  --frozen artifacts/mz2603_unified_200hz/frozen_sources.json \
  --split train --ids 664 --out "$out" --native "$UNIFIED_NATIVE" \
  --device cpu --batch-size 1
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py pack \
  --selection "$out/selection.json" --teacher-dir "$out/teacher" \
  --split train --native "$UNIFIED_NATIVE" --arm-angle "$UNIFIED_ARM_ANGLE" \
  --out "$out/packs"
```

Use `freeze --prior-split ... --prior-plan ...` to reconstruct frozen
membership from the previous cohort metadata. For a larger replay, run
`prepare` with the frozen manifest, split and a separate output directory,
then pass that directory to `collect --prepared`. Without `--ids`, both
commands take the entire split. Validation or Test raw baselines keep the same
acceptance format for independent E3 evaluation. Test labels are excluded from
the default pack command. Keep the Test split out of normalization and
candidate selection.

## Reference-only paired gradient check

`scripts/mz2603_reference_unified.py` runs an equal-budget comparison using
the same Reference labels, sample order, optimizer settings and frozen
Kinematic checkpoint. The control receives Teacher IK inputs. The second
arm builds its own IK history from reset using the same candidate gate as the
Student runtime. The recorded independent admissions select the candidate or
the held node and elbow. Both arms use recorded measured feedback in this
diagnostic, and their Reference labels have identical timing and validity.

The smoke check loaded the corrected five Train and three Validation packs,
used the first 128 decisions from each physical recording to exercise reset
and held events, and took one CPU update per arm on the same 64 Train rows
and 3,408 supervised reference nodes. Gradient norms were 2.2480 with Teacher
history and 2.1283 with Student history. Twelve Reference tensors changed in
each arm. Kinematic, Control and normalization tensors stayed identical.
This is a gradient and integration check. The smoke has no convergence or
physical tracking result.

The input caches, optimization logs, checkpoints and configuration are
available in `artifacts/mz2603_unified_200hz/pilot/reference_gradient_smoke/`.
The shared sample indices and independent parameter comparison are in
`shared_training_indices.npz` and `gradient_audit.json`. The frozen upstream
checkpoint was `pilot/training/kinematic/checkpoint_0000832.pt`.
