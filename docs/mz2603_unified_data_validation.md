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

### Full frozen Validation Teacher baseline

All 31 fixed Validation recordings completed independently, totaling
404,007 physical control ticks. The full raw baseline is in
`artifacts/mz2603_unified_200hz/formal_validation/teacher/validation/`.
Each episode contains the original execution waveform, IK results and ABI
clocks. The Teacher took 40 min 57 s across four CUDA batches, for 164.44
completed control ticks per wall-clock second across lanes.

| Alignment | Left position | Right position | Left orientation | Right orientation |
| --- | ---: | ---: | ---: | ---: |
| Original source clock | 22.615 mm | 22.353 mm | 3.262° | 3.044° |
| Fixed 50 ms | 7.852 mm | 6.813 mm | 1.054° | 1.010° |
| Per-trajectory fitted delay | 7.664 mm | 6.720 mm | 1.056° | 1.004° |

These are sample-weighted mean errors over original valid hand targets on
the recorded score windows. All 31 delays were identifiable. Left median
and range were 47 ms and 44–49 ms. Right median and range were 48 ms and
46–52 ms. There were zero physical position-limit excursions above 1 mrad
and zero severe outward detachment ticks. Self-contact exceeded 1 mm for
337 control ticks, with a 4.04 mm peak. The sample-weighted aggregate and
per-condition counts are in `formal_validation/episode_aggregate.json`.

All 31 Validation packs were accepted and independently hash-checked.
They contain 400,031 distinct acceleration-supervised ticks and 25,333,504
finite declared reference nodes, all matched to the exact control grid.
The files are in
`artifacts/mz2603_unified_200hz/formal_validation/packs/validation/*.npz`.
The manifest SHA-256 is
`6b3b0360165013156cb88b77be028021bf04b5bcf39e4fd9cbfb59729e8484c3`.
See `formal_validation/audit_full.json` for the individually verified raw
waveform, IK, ABI and pack fingerprints.

### Widened Train selection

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

### Completed 15-source Train replay

The finalized training files are in
`artifacts/mz2603_unified_200hz/train_widening_15_v1/packs/train/*.npz`.
Sibling files `packs/manifest.json` and `packs/normalization.json` describe
the accepted files and that cohort's Train-only normalizers. The raw Teacher
waveforms, IK events and ABI clocks remain in `teacher/train/`. Per-source
file hashes, measured q/v coverage and acceleration coverage are preserved
in `audit_full.json`.

All 15 trajectories completed and passed packing. They contain 163,615
physical ticks and 162,299 unique acceleration-supervised ticks. All
10,288,384 declared reference knots were finite and matched exactly.
Physical waist yaw ranged from −0.500 to 0.366 rad and pitch from 0 to
0.587 rad. Peak absolute measured joint speed was 8.227 rad/s. The eligible
pre-executor acceleration reached 80 rad/s². There were no physical
position-limit excursions above 1 mrad or severe-detachment ticks.
Contact exceeded 1 mm on 177 ticks and peaked at 4.43 mm. All such events
remain in the native traces and physical-health report.

The pack manifest SHA-256 is
`472e1d5798852bc72f05a6916e68ced5a1eb4fbd6f8610bb5850b4debc1dcfe9`.
The widened Train replay took 20 min 23 s on the shared RTX, averaging
133.78 finished control ticks per second across lanes. Each lane has a
200 Hz control grid and 1 ms physics steps. Across 80 device-level samples,
median GPU utilization was 98% and peak total residency was 9,971 MiB out
of 49,140 MiB. Sampling includes concurrent Validation replay and training.
The monitor is `artifacts/mz2603_unified_200hz/teacher_replay_gpu_monitor.jsonl`.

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

### Incremental packing of the frozen Train cohort

Use a separate pack directory while the collector is running. Each batch
publishes a cumulative selection and metrics snapshot after writing its raw
physical waveform, native IK events and ABI clocks. Incremental packing joins
only rows present in both publications with the same resampled input hash.

```bash
data=artifacts/mz2603_unified_200hz
out="$data/formal_train_v1"
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py pack \
  --selection "$out/selection.json" --teacher-dir "$out/teacher" --split train \
  --native "$UNIFIED_NATIVE" --arm-angle "$UNIFIED_ARM_ANGLE" \
  --incremental-frozen "$data/frozen_sources.json" --out "$out/packs_incremental"
```

Rerun after new batches publish. Each accepted pack records the raw waveform,
IK and native clock hashes, the input hash and the original collection and
selection identities. To resume an interrupted collector, collect only the
missing frozen IDs in a fresh raw directory and point the same packing command
at that directory's selection and Teacher files. Keep `--out` and
`--incremental-frozen` fixed. The packer checks the frozen membership and
rejects conflicting duplicate IDs.

Add `--finalize` when all frozen IDs have a recorded result or a source-level
collection failure. This gates full-cohort readiness, verifies the accepted
pack, prepared input and raw evidence hashes, and writes Train-only
normalization with its SHA-256. The manifest records both accepted and
rejected episodes and marks the cohort `finalized`. Before that gate, the
incremental packs are useful for audit and pilot diagnostics with explicit
pilot normalization. The existing collector and its final static pack output
can continue separately.

The first actual Train batch passed the incremental audit. All 16 episodes
were accepted with 118,511 physical ticks, 117,271 supervised acceleration
ticks, and 7,416,144 valid reference nodes. Input, pack and raw evidence
hashes were independently verified in
`formal_train_v1/incremental_pack_batch01_audit.json`. An additional replay
using native traces 664 and 1150 tested staggered publication, premature
finalization, an interrupted write conflict, and resumption from a separate
raw directory. The final packs and normalization were byte-identical to
ordinary static packing.

After five formal batches, 79 of 80 published Train recordings passed. The
accepted recordings contain 888,457 physical ticks, 876,442 matched action
ticks, and 55,456,672 valid reference nodes. Source 1203 completed all 12,262
physical ticks in hold and had no matched tracking labels. Its input and raw
traces are retained with the rejection reason. The independent pack, input
and raw hash audit is `formal_study_v1/worker_handoff/packed_boundary_audit.json`.

New collection runs can pass `--teacher-workers 4` to dispatch independent
native Teacher lanes before each shared physics step. Keep each lane's
own Teacher, executor, simulated feedback, and actual execution receipt.
On 16 frozen Train recordings and 96 control ticks, serial and four-worker
collection matched exactly for the physical/control waveform, native IK and
clock arrays, and scores apart from wall-clock timers. At steady state on a
shared RTX 4090, mean batch step time fell from 47.44 to 42.39 ms, and from
45.93 to 41.87 ms in a second run of the checked-in source. The test
covers a short prefix; its output-stage timing and throughput need separate
full-cohort measurement. The local benchmark and reproducer are in
`formal_train_v1/native_worker_parity/`.

The formal collector switched at the completed 80-source publication. The
four-worker process receives the disjoint remaining 261 frozen IDs in their
original duration and ID order. Its raw root is
`formal_train_v1_workers4_after0080/`. The incremental pack manifest retains
per-episode source roots and appends the new records after the first 80. The
workflow fits the Train normalization once after accounting for all 341 IDs.

The first resumed batch published all 16 expected sources. All passed the
pack gate, bringing the cumulative cohort to 95 accepted out of 96
published, with 1,073,722 matched action ticks. The 16 new recordings contain
198,884 physical ticks and 197,280 matched action ticks. All new input, pack,
and raw hashes matched. The action, Reference, and IK masks independently
rebuilt from the raw traces also matched. The new batch ran at 293.58
physical decisions/s versus 258.83 in the immediately preceding serial
batch, with differing source durations accounted for by aggregate decision
counts. The measured improvement covers these two production batches.
Timing, raw hashes, and mask coverage are archived in
`formal_study_v1/worker_handoff/first_parallel_publication/`.

The second resumed batch also passed all 16 pack gates. The incremental Train
manifest accounts for 112 of 341 frozen recordings. The 111 accepted sources
contain 1,287,217 physical ticks, 1,272,171 matched action ticks, and
80,470,272 valid reference node-axis values. The sole rejection remains 1203.
The two four-worker batches averaged 293.44 physical decisions/s, 13.4% above
the preceding serial batch. The second-batch publication confirms the raw
hashes and reconstructed masks for all 32 four-worker recordings. The
evidence is under `formal_study_v1/worker_handoff/second_parallel_publication/`.
The corpus remains incremental until all 341 sources have been accounted for.

The third resumed batch completed at 291.59 physical decisions/s. The raw
and packed records match the next 16 frozen source identities and their
5 ms clocks. All 16 passed. The cumulative cohort is 127 accepted and 1
rejected out of 128, with 1,487,944 accepted physical ticks, 1,471,257 matched
action ticks, and 93,025,648 valid reference node-axis values. Evidence is
under `formal_study_v1/worker_handoff/third_parallel_publication/`.

The fourth resumed batch passed all 16 sources and brought Train to 143
accepted and 1 rejected out of 144. The 143 accepted recordings have
1,689,955 physical ticks, 1,671,913 matched action ticks, and 105,772,272
valid Reference node-axis values. Its frozen-source and mask audit is under
`formal_study_v1/worker_handoff/fourth_parallel_publication/`.

The fifth resumed batch reached 160 published sources with 159 accepted and
the original rejection. The accepted data contain 1,892,168 physical ticks,
1,872,686 matched action ticks, and 118,489,344 valid Reference node-axis
values. The latest source clocks and packed action masks were checked against
their raw recordings. Evidence is under
`formal_study_v1/worker_handoff/fifth_parallel_publication/`.

The sixth resumed batch brought Train to 176 published, 175 accepted and
one rejected. The accepted recordings contain 2,095,645 physical ticks,
2,074,624 matched action ticks, and 131,212,384 valid Reference node-axis
values. All 16 new source identities and 5 ms native clocks matched. The
raw/pack audit and throughput bounds are under
`formal_study_v1/worker_handoff/sixth_parallel_publication/`.

The seventh resumed batch published 192 sources in total with 191 accepted
and the same original rejection. Its new 16 sources matched the frozen
identities, native clocks, and packed action masks. The accepted Train data
contain 2,300,435 physical ticks, 2,277,916 matched action ticks, and
144,076,208 valid Reference node-axis values. The entire seventh batch
overlapped the 31-lane Student Validation run. Its observed throughput was
294.39 physical decisions/s, compared with 283.74 decisions/s in the sixth.
The source lengths and overlap differed between the two batches. Evidence is
under `formal_study_v1/worker_handoff/seventh_parallel_publication/`.

At the 272-source boundary, 271 Train recordings passed and 1203 remained
the only rejected source. All 192 resumed sources had passed. Accepted data
contained 3,345,597 physical ticks, 3,315,011 matched action ticks, and
209,865,760 valid Reference node-axis values. The latest 16 native decision
and measurement clocks remained at 5 ms. The 500 ms target gap in source
727 preserves the original recorded arrival gap. The publication and
ordered source checks are under `formal_study_v1/worker_handoff/`.
The measured arm-angle library also processed all 3,345,597 feedback rows
of the 271 accepted packs without a seed error. The preflight verified every
pack SHA, warmed the shared episode cache, and recorded the four-component
angle hashes per source in `worker_handoff/train-272-arm-seed-and-cache-review.json`.

The 288-source publication resolved 287 accepted recordings and the original
one rejection. All 208 resumed sources had passed. Accepted data contained
3,561,526 physical ticks, 3,529,566 matched action ticks, and 223,489,360
valid Reference node-axis values. Source identities and 5 ms physical/ABI
clocks for positions 209–288 were independently checked. The scope and
action-mask audit are under `formal_study_v1/worker_handoff/publication_0288/`.

At the 320-source publication, 319 recordings had passed, with 1203 still
the sole rejection. All 240 resumed sources passed. The accepted packs
contained 4,007,345 physical ticks, 3,972,489 action-supervised ticks and
251,524,944 valid Reference node-axis values. Independent checks matched
the frozen source identities and exact 5 ms clocks for positions 289–320.
The pack snapshot and source-clock audit are in
`formal_study_v1/worker_handoff/publication_0320/`. Their SHA-256 values are
`d108ab7062bda8f6ed8a342e3c16fe2e2533f5306af95666662897627b0ddc95` and
`ecfc7b30e2eb0ecb6e8be83fc41e74726040b7b0a1a28035150ca35f53eee429`.
This is an incremental publication at 320 of 341 frozen Train sources.

The full cohort was sealed at 16:13:48 China time on 2026-12-09. All 341
raw recordings match their frozen source identities and exact 5 ms physical
and native ABI clocks. Of 4,336,160 recorded physical ticks, 4,323,898
belong to the 340 accepted recordings. Source 1203 has no matched tracking
label for at least one axis. Each of the 16 axes has 4,286,980 action labels,
and there are 271,353,696 valid Reference node-axis values.

The sealed `formal_train_v1/packs_incremental/manifest.json` has SHA-256
`50a4c2b59758fa8b01a7bc29be8ac53a45319195f83f628d5831988c941b7f4d`.
The [independent seal audit](../reports/mz2603_unified_policy/formal_train_seal.json)
binds the exact [Train normalization](../reports/mz2603_unified_policy/formal_train_normalization.json).
Sealing released the formal Kinematic trainer with 340 Train packs and 31
Validation packs and released the Control Response workers for the 213
accepted Train sources outside the already verified cache.

Reproduce the widened Train source choice from the prepared Train index
with the following command. Its priority first prefers unrepresented joint
strata, then balances each feature's three categories and the recording
days. A SHA-256 tie-break with seed `26031208` fixes ordering. The replay
command consumes the already frozen original selection. Use a fresh output
directory to replay it.

```bash
data=artifacts/mz2603_unified_200hz
uv run --with rosbags python scripts/mz2603_select_unified_train_cohort.py \
  --prepared-train "$data/formal_inputs/train" \
  --out "$data/formal_inputs/train_widening_15_reproduced.json"

mapfile -t widening_ids < <(jq -r '.selected[].id' \
  "$data/formal_inputs/train_widening_15_workspace.json")
out="$data/train_widening_15_replay"
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py collect \
  --frozen "$data/frozen_sources.json" --split train --ids "${widening_ids[@]}" \
  --prepared "$data/formal_inputs/train" --out "$out" \
  --native "$UNIFIED_NATIVE" --batch-size 8 --device cuda:0
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py pack \
  --selection "$out/selection.json" --teacher-dir "$out/teacher" --split train \
  --native "$UNIFIED_NATIVE" --arm-angle "$UNIFIED_ARM_ANGLE" --out "$out/packs"
```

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

## Full-corpus training storage and batching

The [formal study commands](mz2603_unified_formal_study.md) start from the
sealed Train cohort and complete Validation teacher baseline.

Pass `--storage-root "$data/training_cache"` to Kinematic, Reference or
Control pretraining and to Joint training to read verified NPY arrays. Cache identities
include the original pack hashes and column order. Samples retain the same
episode and decision offsets, and the run records its storage backend.

On 20 Train and 31 Validation packs (595,515 real ticks), 128 batches per
split of all Control inputs and labels matched bitwise between eager and
disk-backed reads. Anonymous RSS was 5.92 GiB with eager reads and 0.47 GiB
with the mapped path. A separate paired CPU Control smoke used the same
normalization, seed and two optimizer steps. All 45 model state tensors,
validation scores, sample indices and exposure totals matched exactly.
Evidence is in `pilot/training/formal_scale_storage_profile.json` and
`pilot/training/formal-storage-train-ab-smoke/parity.json`.

Kinematic and Student-history Reference replay carry the causal state through
256-tick blocks and retain the 128-column history suffix at each original
decision offset. The default preserves the original episode lane width.
`--replay-block-ticks` changes the block length. `--replay-episode-batch` also
changes the matrix batch shape and is recorded separately because that shape
can change borderline admissions. On five real Train prefixes, blocked replay
preserved all 4,150 admissions, observations and clocks bitwise for each
tested CPU and CUDA precision setting. The paired CPU CLI smoke also preserved
the model state, sample indices and exposure across an optimizer step in
Kinematic Student-history continuation and both Reference history arms.
The reports are `pilot/training/formal_replay_storage_parity.json` and
`pilot/training/formal_replay_cli_smoke.json`.

The first 16 accepted formal Train recordings also supplied a bounded
RTX 4090 Joint BC profile. Each batch started at an episode reset with
Kinematic truncation 4, then carried the state through consecutive
windows. The live collection and evaluation jobs were sharing the GPU.
At BPTT 64, 8 lanes achieved a median 690 decisions/s and 16 lanes achieved
1,388 decisions/s. At 16 lanes, peak allocated CUDA memory was 110 MiB.
These measurements cover forward, backward and clipping on real 512-tick
prefixes. Full-corpus timing additionally includes cold preparation,
optimizer steps and validation. The report is retained at
`formal_train_v1/joint_bc_bptt_profile_batch01.json`.

On the first 31 accepted recordings, a follow-up shared-GPU profile fixed
BPTT at 64 and measured 1,456, 2,193, and 2,815 decisions/s at widths 16,
24, and 31. All 31 lanes were active and supervised in the timed windows.
Peak CUDA allocation for the 31-lane profile was 160 MiB with 256-tick
prefixes. Use the measured wider batch for an initial formal Joint run and
record its throughput over full recordings. The bounded profile is
`formal_train_v1/joint_bc_bptt_profile_batch02.json`.
