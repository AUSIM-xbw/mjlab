# P02 training at A2 / P2

Use this checkout with the frozen P02 data environment (revision
`592b883ec8857993105745a7d35ee6828e9d79b7`), P01-B cache, A2/P2
runtime, and the fixed V1.0.2 development roster. Run on the training
machine in an empty output directory. Model states, proprietary inputs,
raw waves, compiled libraries and plots remain on that machine. The
legacy replay key `P01` identifies the student lane in the benchmark schema.
Read the endpoint ID and checkpoint hash to identify the actual policy.

## Environment

The data environment imports the earlier P01-B, P2 and Benchmark roots
and changes directory. Capture the training checkout before sourcing it.
Set DATA to the frozen data root. Choose a new run root and a separate
fast file system for SSD. Store the exports in the run's env.sh to resume.

```bash
export TW="$PWD"
source "$DATA/env.sh"
cd "$TW"
export XT="$TW/scripts/p02t" TR="$TT/review" VD="$TT/validation"
export PYTHONPATH="$TW/scripts:$W/src:$H/mz2603_distillation/cuda-local"
mkdir -p "$TT"/{logs,checks,build,source} "$TR" "$SSD" "$VD/formal"
for part in dev bank build formal/B0{1,2,3,4}; do
  ln -s "$P02/$part" "$VD/$part"
done
git rev-parse HEAD >"$TT/source/version"
pyt() { uv run --offline --no-sync --with rosbags python -u "$@"; }
```

Only the new holdout uses VD as the P02 root. All other P02 input
paths remain read-only. Only the executor trace check redirects PB into
the new run.

## Preparation and acceptance

```bash
set -eo pipefail
P02="$VD" pyt -m p02.inputs
P02="$VD" pyt -m p02.limits
bash "$XT/build.sh"
bash "$XT/validation.sh"
bash "$XT/index_val.sh"
pyt -m p02t.cache B01 3 base 180
pyt -m p02t.audit sample
bash "$XT/index.sh"
pyt -m p02t.audit train
pyt -m p02t.roster
PB="$TT" pyt -m p01b.contract
pyt -m p02t.trial
pyt -m p02t.limits
pyt -m p02t.accept
pyt -m p02t.sim collect B 1 proof
pyt -m p02t.offline prepare
pyt -m p02t.scores references
bash "$XT/run.sh"
```

Indexing and holdout generation can overlap. To pipeline the audit, start
`pyt -m p02t.audit train --watch` alongside indexing. Wait for the B01 base
shards before the trial and for the V99 shards before offline preparation.
The run script writes its commands, exit codes and per-stage logs to TT.
It builds immutable per-step sample orders, runs disposable fit and
state-recovery probes, and checks the first 8,192 B updates with the quick
roster before continuing. A/B/C share the same N0 starting weights. C/D use
the same offline orders. The two continuations share each group's immutable
BC state and consume matching demonstration slots in the first half-batch.

## Resume and view

Source the saved environment, return to TW and invoke `bash "$XT/run.sh"`
with no other instance active. It continues from the latest intact
4,096-update state, retaining named endpoints, completed collection cases
and replays. Keep the plans, cache, online pools, scale and preflight records
with the checkpoints. Training branches are under the parent hash prefix.
A stored order and cursor represent sampler state. The final BC state stays
available separately. Neither branch adds steps to that file.

Run `pyt -m p02t.viewer 8767` and open
`http://127.0.0.1:8767/?tag=P02-B-BC-262144&id=S03_x_1Hz&k=520`.
The local service reads the original targets, measured joint states and
mesh assets. Choose an endpoint with a replay for the requested ID.

## Reconcile and deliver

These are read-only with respect to the models and simulations. The order
audit can start once preflight is ready. Run the ledger and visit checks
per group as its two continuations and terminal validation finish. After
all fixed evaluations and pair tables are available, run the inventory,
select clips, and build the report.

```bash
pyt -m p02t.ledger orders
pyt -m p02t.ledger B C A D
pyt -m p02t.visits B C A D
pyt -m p02t.evidence
pyt -m p02t.calibration quick
pyt -m p02t.calibration full
pyt -m p02t.inventory
pyt -m p02t.clips
pyt -m p02t.report
```

For the local handoff, keep the run's METHODS.md in TR. Put a screenshot
in TR/figures/viewer.png using viewer_check.cjs with the viewer running.
Pass a replay URL and screenshot path to Node. The delivery script uses
OUTBOX, the run's source/base revision, source/start.log, a list of known
exceptions in source/exceptions.txt, and the saved command and exit logs.
Run `pyt -m p02t.deliver` after recording the source revision. It checks
every member against SHA256SUMS after reopening the zip.
