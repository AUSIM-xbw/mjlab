#!/usr/bin/env python3
"""Capture shared-trajectory solver failure reports and surrounding MPC logs."""

import argparse
import base64
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import sys
import time


LOG = "/data/logs/mpc_controller.log"
REPORTS = {"begin", "reason_changed", "ongoing"}
MIB = 1024 * 1024
STOP = False


def stop(_signal, _frame):
    global STOP
    STOP = True


def as_json(record):
    return json.dumps(record, ensure_ascii=True, separators=(",", ":")).encode() + b"\n"


def fields(line):
    label = "[shared_brake] "
    if label not in line:
        return {}
    return dict(token.split("=", 1) for token in line.split(label, 1)[1].split() if "=" in token)


def is_failure(values):
    return values.get("reason") == "solver_failure" and values.get("event") in REPORTS


class FileTail:
    """Follow a log path through rename, symlink changes and truncation."""

    CHUNK = 256 * 1024

    def __init__(self, path, resume=None):
        self.path = Path(path)
        self.resume = resume
        self.first = True
        self.missing = False
        self.file = None
        self.identity = None
        self.partial = b""
        self.drop_partial = False

    def close(self):
        if self.file:
            self.file.close()
            self.file = None

    def poll(self):
        if self.file:
            stat = os.fstat(self.file.fileno())
            if stat.st_size < self.file.tell():
                self.file.seek(0)
                self.partial = b""
                self.drop_partial = False
                yield {"type": "notice", "detail": "log_truncated"}
            data = self.file.read(self.CHUNK)
            if data:
                offset = self.file.tell() - len(data) - len(self.partial)
                *lines, self.partial = (self.partial + data).split(b"\n")
                for line in lines:
                    offset += len(line) + 1
                    if not self.drop_partial:
                        yield {"type": "line", "line": line.decode(errors="replace").rstrip("\r"),
                               "device": stat.st_dev, "inode": stat.st_ino, "offset": offset}
                    self.drop_partial = False
                if len(self.partial) >= self.CHUNK:
                    self.partial = b""
                    self.drop_partial = True
                    yield {"type": "notice", "detail": "overlong_log_line"}
                return
        try:
            current = self.path.stat()
            if self.identity == (current.st_dev, current.st_ino):
                self.missing = False
                return
            replacement = self.path.open("rb")
        except OSError as error:
            if not self.missing:
                self.missing = True
                yield {"type": "notice", "detail": "log_unavailable", "error": str(error)}
            self.first = False
            return
        old_identity = self.identity
        self.close()
        self.partial = b""
        self.drop_partial = False
        self.file = replacement
        stat = os.fstat(replacement.fileno())
        self.identity = (stat.st_dev, stat.st_ino)
        detail = "log_opened" if old_identity is None else "log_rotated"
        if self.resume:
            saved = self.resume
            if (self.identity == (saved["device"], saved["inode"]) and
                    0 <= saved["offset"] <= stat.st_size):
                replacement.seek(saved["offset"])
                detail = "log_resumed"
            else:
                detail = "log_resume_gap"
        elif self.first:
            replacement.seek(0, os.SEEK_END)
        self.first = self.missing = False
        self.resume = None
        yield {"type": "notice", "detail": detail,
               "device": stat.st_dev, "inode": stat.st_ino, "offset": replacement.tell()}


class OsqpUprobes:
    """Attach this trace instance to the identified controller's OSQP calls."""

    SYMBOLS = ("osqp_update_data_mat", "osqp_update_data_vec", "osqp_setup", "osqp_solve")

    def __init__(self, instance, spec):
        self.group = f"mpcosqp_{os.getpid()}_{time.monotonic_ns()}"
        self.instance = instance
        self.control = instance.parent.parent / "uprobe_events"
        self.names = []
        self.spec = spec

    def _command(self, command):
        fd = os.open(self.control, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, (command + "\n").encode("ascii"))
        finally:
            os.close(fd)

    def start(self):
        spec = self.spec
        pid = spec.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            raise ValueError("MPC process not found")
        process = Path(f"/proc/{pid}")
        library = Path(spec["path"]).resolve(strict=True)
        if not re.fullmatch(r"/[A-Za-z0-9/_.+-]+", str(library)):
            raise ValueError("unsupported OSQP library path")
        stat = library.stat()
        mapping = [line.split(maxsplit=5) for line in (process / "maps").read_text().splitlines()]
        if not any(len(row) == 6 and "x" in row[1] and row[4] == str(stat.st_ino) and
                   row[5] == str(library) for row in mapping):
            raise ValueError(f"PID {pid} is not running this OSQP library")
        if hashlib.sha256(library.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("mapped OSQP library hash differs from the validated ELF")
        offsets = spec["offsets"]
        if not {"osqp_update_data_mat", "osqp_update_data_vec"} <= offsets.keys():
            raise ValueError("both OSQP update functions require verified file offsets")
        tids = sorted(int(task.name) for task in (process / "task").iterdir() if task.name.isdigit())
        if not tids:
            raise ValueError("no controller threads found for OSQP probe filter")
        self.tids = tids
        pid_filter = " || ".join(f"common_pid == {tid}" for tid in tids)
        for symbol in self.SYMBOLS:
            if symbol not in offsets:
                continue
            offset = offsets[symbol]
            if not isinstance(offset, int) or not 0 <= offset < stat.st_size:
                raise ValueError(f"invalid ELF file offset for {symbol}")
            for kind, suffix in (("p", "enter"), ("r", "return")):
                event = f"{symbol}_{suffix}"
                self._command(f"{kind}:{self.group}/{event} {library}:{offset:#x}")
                self.names.append(event)
                filt = self.instance / "events" / self.group / event / "filter"
                filt.write_text(pid_filter + "\n", encoding="ascii")
        (self.instance / "events" / self.group / "enable").write_text("1\n", encoding="ascii")

    def close(self):
        if self.names:
            enable = self.instance / "events" / self.group / "enable"
            enable.write_text("0\n", encoding="ascii")
            for event in reversed(self.names):
                self._command(f"-:{self.group}/{event}")
            self.names.clear()


class SchedulerSnapshot:
    """Capture one snapshot at a time. Calls and cleanup are serialized."""

    _COMPRESSED_LIMIT = 4 * 1024 * 1024
    _RAW_LIMIT = 16 * 1024 * 1024

    def __init__(self, probe_spec=None, mpc_pid=None):
        instances = Path("/sys/kernel/tracing/instances")
        if not instances.is_dir():
            instances = Path("/sys/kernel/debug/tracing/instances")
        instance = instances / f"mpc-monitor-{os.getpid()}-{time.monotonic_ns()}"
        instance.mkdir()
        self._instance = instance
        self.probes = None
        self.mode = "snapshot" if (instance / "snapshot").exists() else "pause_read"
        try:
            self._write("tracing_on", "0")
            self._write("events/enable", "0")
            self._write("trace_clock", "mono")
            self._write("buffer_size_kb", "1024" if probe_spec else "4096")
            if probe_spec:
                self._write("tracing_cpumask", "f0")
            overwrite = instance / "options/overwrite"
            if overwrite.exists():
                self._write("options/overwrite", "1")
            if probe_spec:
                self.probes = OsqpUprobes(instance, probe_spec | {"pid": mpc_pid})
                self.probes.start()
                wake_filter = " || ".join(f"pid == {tid}" for tid in self.probes.tids)
                for event in ("sched_waking", "sched_wakeup", "sched_migrate_task"):
                    self._write(f"events/sched/{event}/filter", wake_filter)
            for event in ("sched_switch", "sched_waking", "sched_wakeup", "sched_migrate_task"):
                self._write(f"events/sched/{event}/enable", "1")
            for event in ("irq_handler_entry", "irq_handler_exit", "softirq_entry", "softirq_exit"):
                path = f"events/irq/{event}/enable"
                if (instance / path).exists():
                    self._write(path, "1")
            if self.mode == "snapshot":
                # Allocate the spare ring before enabling tracing.
                self._write("snapshot", "1")
                self._write("snapshot", "2")
            self._write("tracing_on", "1")
        except BaseException as error:
            try:
                self.close()
            except OSError as cleanup_error:
                raise RuntimeError(
                    f"could not initialize tracefs: {error}; cleanup failed: {cleanup_error}"
                ) from error
            raise

    def _write(self, name, value):
        (self._instance / name).write_text(value + "\n", encoding="ascii")

    def _read_window(self, source_name, begin_ns):
        data = bytearray()
        stamp = re.compile(rb"\s(\d+)\.(\d+):\s")
        first_ns = None
        last_ns = None
        with (self._instance / source_name).open("rb") as source:
            for line in source:
                if line.startswith(b"#"):
                    data.extend(line)
                    continue
                match = stamp.search(line)
                if not match:
                    continue
                mono_ns = int(match[1]) * 10**9 + int(match[2].ljust(9, b"0")[:9])
                if mono_ns < begin_ns:
                    continue
                if first_ns is None:
                    first_ns = mono_ns
                last_ns = mono_ns
                data.extend(line)
                if len(data) > self._RAW_LIMIT:
                    raise ValueError("trace sample exceeds 16 MiB before compression")
        if first_ns is None:
            raise ValueError("trace ring has no events in the requested window")
        return data, first_ns, last_ns

    def capture(self, begin_ns):
        """Save a time slice from this instance's rolling buffer."""
        capture_mono_ns = None
        if self._instance is None:
            return {"capture_mono_ns": None, "error": "tracefs snapshot is closed"}
        reading_from_snapshot = self.mode == "snapshot"
        try:
            if reading_from_snapshot:
                self._write("snapshot", "1")
            else:
                self._write("tracing_on", "0")
            capture_mono_ns = time.monotonic_ns()
            try:
                data, first_ns, last_ns = self._read_window(
                    "snapshot" if reading_from_snapshot else "trace", begin_ns)
            finally:
                if reading_from_snapshot:
                    self._write("snapshot", "2")
                else:
                    self._write("tracing_on", "1")
            restored_ns = time.monotonic_ns()
            compressed = gzip.compress(data, compresslevel=1, mtime=0)
            if len(compressed) > self._COMPRESSED_LIMIT:
                raise ValueError("compressed trace sample exceeds 4 MiB")
        except (OSError, ValueError) as error:
            return {"capture_mono_ns": capture_mono_ns, "error": str(error)}
        return {"capture_mono_ns": capture_mono_ns, "trace_restored_mono_ns": restored_ns,
                "trace_mode": self.mode, "first_mono_ns": first_ns, "last_mono_ns": last_ns,
                "trace_gzip_b64": base64.b64encode(compressed).decode("ascii")}

    def close(self):
        """Stop and remove only this helper's tracefs instance."""
        if self._instance is None:
            return
        try:
            self._write("tracing_on", "0")
        except FileNotFoundError:
            pass
        finally:
            try:
                if self.probes:
                    self.probes.close()
            finally:
                try:
                    self._instance.rmdir()
                except FileNotFoundError:
                    pass
                self._instance = None


def source_metadata():
    result = {}
    boot_id = Path("/proc/sys/kernel/random/boot_id")
    try:
        result["boot_id"] = boot_id.read_text().strip()
    except OSError:
        pass
    for pid in Path("/proc").iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            if (pid / "comm").read_text().strip() != "mpc_controller":
                continue
            result["mpc_pid"] = int(pid.name)
            result["mpc_exe"] = os.readlink(pid / "exe")
            result["mpc_argv"] = (pid / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            break
        except OSError:
            continue
    return result


def read_source(args):
    """Runs on the machine that owns the log, streaming complete lines over SSH."""
    metadata = source_metadata()
    resume = json.loads(args.resume) if args.resume else None
    same_boot = not resume or resume.get("boot_id") == metadata.get("boot_id")
    source = FileTail(args.log, resume if same_boot else None)
    if not same_boot:
        source.first = False
    trace = None
    last_trace = -math.inf
    pending_trace = None

    def emit(record):
        record["source_steady_ns"] = time.monotonic_ns()
        record["source_wall_ns"] = time.time_ns()
        sys.stdout.buffer.write(as_json(record))

    try:
        emit({"type": "source", **metadata})
        if not same_boot:
            emit({"type": "notice", "detail": "source_reboot_gap"})
        if args.sched_trace:
            try:
                trace = SchedulerSnapshot(args.probe_spec, metadata.get("mpc_pid"))
                emit({"type": "notice", "detail": "trace_ready", "trace_mode": trace.mode,
                      "probe_spec": args.probe_spec, "mpc_pid": metadata.get("mpc_pid"),
                      "probe_group": trace.probes.group if trace.probes else None})
            except (OSError, RuntimeError, ValueError) as error:
                emit({"type": "notice", "detail": "trace_unavailable", "error": str(error)})
        next_heartbeat = 0
        while not STOP:
            for record in source.poll():
                emit(record)
                if not trace or pending_trace or record["type"] != "line":
                    continue
                if time.monotonic() - last_trace < args.cooldown:
                    continue
                values = fields(record["line"])
                steady = values.get("frame_steady_ns", "")
                if is_failure(values) and steady.isdigit():
                    if args.probe_spec and time.monotonic_ns() - int(steady) > 500_000_000:
                        emit({"type": "notice", "detail": "trace_trigger_too_late",
                              "frame_steady_ns": steady, "sequence": values.get("sequence")})
                        continue
                    last_trace = time.monotonic()
                    pending_trace = (last_trace + args.post, values)
            now = time.monotonic()
            if pending_trace and now >= pending_trace[0]:
                values = pending_trace[1]
                begin_ns = int(values["frame_steady_ns"]) - int(args.pre * 1e9)
                emit({"type": "trace", "failure": values, **trace.capture(begin_ns)})
                pending_trace = None
            if now >= next_heartbeat:
                pid = metadata.get("mpc_pid")
                if args.probe_spec and pid and not Path(f"/proc/{pid}").exists():
                    emit({"type": "notice", "detail": "trace_source_pid_changed", "mpc_pid": pid})
                    sys.stdout.buffer.flush()
                    break
                emit({"type": "heartbeat"})
                next_heartbeat = now + 2
            sys.stdout.buffer.flush()
            time.sleep(0.1)
    except BrokenPipeError:
        pass
    finally:
        source.close()
        if trace:
            trace.close()


class SourceConnection:
    def __init__(self, args):
        self.args = args
        self.script = Path(__file__).resolve()
        self.cursor = None
        self.boot_id = None
        self.process = None
        self.buffer = bytearray()
        self.retry_at = 0
        self.last_record = 0

    def start(self):
        args = self.args
        remote = ["python3", "-u", "-", "--read-source", "--log", args.log,
                  "--cooldown", str(args.cooldown), "--pre", str(args.pre), "--post", str(args.post)]
        if args.sched_trace:
            remote.append("--sched-trace")
        if args.probe_spec:
            remote.extend(["--osqp-probes", json.dumps(args.probe_spec)])
        if self.cursor:
            remote.extend(["--resume", json.dumps(self.cursor)])
        command = ["ssh", "-T", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=10",
                   "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=yes"]
        if args.known_hosts:
            command.extend(["-o", f"UserKnownHostsFile={args.known_hosts}"])
        if args.password:
            command.extend(["-o", "NumberOfPasswordPrompts=1", "-o", "PubkeyAuthentication=no"])
        else:
            command.extend(["-o", "BatchMode=yes"])
        if args.source_cpus:
            remote = ["taskset", "-c", args.source_cpus, "nice", "-n", "10", *remote]
        command.extend([args.ssh_host, shlex.join(remote)])
        password_fd = None
        if args.password:
            password_fd, writer = os.pipe()
            with os.fdopen(writer, "wb") as password_pipe:
                password_pipe.write(args.password)
            command = ["sshpass", "-d", str(password_fd), *command]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            pass_fds=() if password_fd is None else (password_fd,),
                                            start_new_session=True)
        finally:
            if password_fd is not None:
                os.close(password_fd)
        self.last_record = time.monotonic()
        try:
            with self.process.stdin as stream:
                stream.write(self.script.read_bytes())
        except BrokenPipeError:
            pass

    def disconnect(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
        self.process = None
        self.buffer.clear()
        self.retry_at = time.monotonic() + 2

    def poll(self):
        if not self.process:
            if time.monotonic() < self.retry_at:
                time.sleep(0.2)
                return []
            self.start()
        if not select.select([self.process.stdout], [], [], 0.2)[0]:
            if time.monotonic() - self.last_record < 30:
                return []
            self.disconnect()
            return [{"type": "notice", "detail": "source_heartbeat_timeout"}]
        chunk = os.read(self.process.stdout.fileno(), 65536)
        if not chunk:
            self.disconnect()
            return [{"type": "notice", "detail": "source_disconnected"}]
        self.last_record = time.monotonic()
        self.buffer.extend(chunk)
        if len(self.buffer) > 8 * MIB:
            self.disconnect()
            return [{"type": "notice", "detail": "source_record_too_large"}]
        *lines, self.buffer = self.buffer.split(b"\n")
        records = []
        for line in lines:
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                record = {"type": "notice", "detail": "invalid_source_record"}
            if record["type"] == "source":
                self.boot_id = record.get("boot_id")
            if "offset" in record:
                self.cursor = {k: record[k] for k in ("device", "inode", "offset")}
                self.cursor["boot_id"] = self.boot_id
            records.append(record)
        return records


class Session:
    def __init__(self, args):
        now = datetime.now(timezone.utc)
        self.directory = Path(args.output) / f"{now:%Y%m%dT%H%M%SZ}-{os.getpid()}"
        self.directory.mkdir(parents=True, mode=0o700)
        self.args = args
        self.start_wall_ns = time.time_ns()
        self.start = time.monotonic()
        self.bytes_left = args.max_mib * MIB
        self.history = deque(maxlen=2000)
        self.recent = OrderedDict()
        self.counts = Counter()
        self.failures = Counter()
        self.pending = None
        self.next_capture = self.start
        self.capture_id = 0
        self.source = {}
        self.last_source_wall_ns = None

    def write(self, name, content, append=False):
        if len(content) > self.bytes_left:
            self.counts["records_skipped_disk_limit"] += 1
            return False
        with (self.directory / name).open("ab" if append else "wb") as f:
            f.write(content)
        self.bytes_left -= len(content)
        return True

    def summary(self, state):
        record = {
            "state": state, "pid": os.getpid(), "started_wall_ns": self.start_wall_ns,
            "scheduled_end_wall_ns": self.start_wall_ns + int(self.args.hours * 3600 * 1e9),
            "updated_wall_ns": time.time_ns(), "elapsed_s": round(time.monotonic() - self.start, 1),
            "ssh_host": self.args.ssh_host, "log": self.args.log, "source": self.source,
            "last_source_wall_ns": self.last_source_wall_ns, "sched_trace": self.args.sched_trace,
            "counts": dict(self.counts), "solver_reports_by_status": dict(self.failures),
            "evidence_bytes_left": self.bytes_left,
        }
        temporary = self.directory / "summary.tmp"
        temporary.write_bytes(as_json(record))
        temporary.replace(self.directory / "summary.json")

    def flush_capture(self, complete):
        if not self.pending:
            return
        capture = self.pending
        header = f"# capture={capture['id']} post_window_complete={int(complete)}\n"
        data = "".join(f"{stamp} {line}\n" for stamp, line in capture["lines"])
        if self.write(f"capture-{capture['id']:05}.log", (header + data).encode(errors="replace")):
            self.counts["context_files"] += 1
        self.pending = None

    def process(self, record):
        kind = record["type"]
        self.last_source_wall_ns = record.get("source_wall_ns", self.last_source_wall_ns)
        if kind == "heartbeat":
            return
        if kind == "source":
            self.source = record
            self.counts["source_connections"] += 1
        if kind in {"source", "notice"}:
            if kind == "notice":
                self.counts[record["detail"]] += 1
            self.write("coverage.jsonl", as_json(record | {"observer_wall_ns": time.time_ns()}), append=True)
            return
        if kind == "trace":
            payload = record.pop("trace_gzip_b64", None)
            steady = record["failure"]["frame_steady_ns"]
            if payload and steady.isdigit():
                prefix = f"trace-{steady}"
                trace_name = prefix + ".gz"
                if not (self.directory / trace_name).exists() and self.write(trace_name, base64.b64decode(payload)):
                    self.counts["trace_files"] += 1
                    self.write(prefix + ".json", as_json(record))
            else:
                self.counts["trace_capture_errors"] += 1
                self.write("coverage.jsonl", as_json(record), append=True)
            return
        if kind != "line":
            return
        now = time.monotonic()
        self.counts["lines_seen"] += 1
        line = record["line"]
        stamp = record.get("source_wall_ns", time.time_ns())
        self.history.append((now, stamp, line))
        while self.history and now - self.history[0][0] > self.args.pre:
            self.history.popleft()
        if self.pending:
            self.pending["lines"].append((stamp, line))
        values = fields(line)
        if "[shared_brake_queue]" in line and "dropped_events=" in line:
            count = line.split("dropped_events=", 1)[1].split()
            if count and count[0].isdigit():
                self.counts["brake_queue_dropped_events"] += int(count[0])
            self.write("coverage.jsonl", as_json(record | {"detail": "brake_queue_drop"}), append=True)
        if values.get("reason") == "stream_reference_shortage" and values.get("event") in REPORTS:
            self.counts["reference_shortage_reports"] += 1
        if not is_failure(values):
            return
        key = tuple(values.get(k) for k in ("frame_steady_ns", "epoch", "sequence", "joint", "event"))
        if key in self.recent:
            self.counts["duplicate_failure_reports"] += 1
            return
        self.recent[key] = None
        if len(self.recent) > 4096:
            self.recent.popitem(last=False)
        self.counts["solver_failure_reports"] += 1
        self.failures[values.get("osqp_status_name", "unavailable")] += 1
        if not self.pending and now >= self.next_capture and self.capture_id < self.args.max_captures:
            self.capture_id += 1
            self.next_capture = now + self.args.cooldown
            self.pending = {"id": self.capture_id, "due": now + self.args.post,
                            "lines": deque(((t, text) for _, t, text in self.history), maxlen=4000)}
        capture_id = self.pending["id"] if self.pending else None
        if capture_id is None:
            self.counts["failure_reports_without_context_window"] += 1
        marker = {"capture_id": capture_id, "observer_wall_ns": time.time_ns(),
                  "source_wall_ns": stamp, "source_steady_ns": record.get("source_steady_ns"),
                  "fields": values, "line": line}
        if self.write("failures.jsonl", as_json(marker), append=True):
            self.counts["markers_written"] += 1


def monitor(args):
    session = Session(args)
    source = SourceConnection(args) if args.ssh_host else FileTail(args.log)
    print(f"monitor PID={os.getpid()} output={session.directory}", flush=True)
    end = session.start + args.hours * 3600
    next_summary = 0
    state = "complete"
    try:
        while not STOP and time.monotonic() < end:
            for record in source.poll():
                session.process(record)
            now = time.monotonic()
            if session.pending and now >= session.pending["due"]:
                session.flush_capture(complete=True)
            if now >= next_summary:
                session.summary("running")
                next_summary = now + 5
            if not args.ssh_host:
                time.sleep(0.1)
        if STOP:
            state = "stopped"
    except Exception:
        state = "error"
        raise
    finally:
        if args.ssh_host:
            source.disconnect()
        else:
            source.close()
        session.flush_capture(complete=False)
        session.summary(state)
        print(f"monitor {state} output={session.directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=LOG)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--output", default="./mpc-monitor")
    parser.add_argument("--pre", type=float, default=3, help="Log seconds before the first report")
    parser.add_argument("--post", type=float, default=2, help="Log seconds after the first report")
    parser.add_argument("--cooldown", type=float, default=5, help="Minimum seconds between captures")
    parser.add_argument("--max-captures", type=int, default=500)
    parser.add_argument("--max-mib", type=int, default=512, help="Combined evidence size limit")
    parser.add_argument("--ssh-host", help="SSH source machine, e.g. root@192.168.3.2")
    parser.add_argument("--known-hosts", help="Known hosts file for the source SSH connection")
    parser.add_argument("--password-stdin", action="store_true", help="Read SSH password once from stdin")
    parser.add_argument("--source-cpus", help="Run the SSH log reader on this taskset CPU list")
    parser.add_argument("--sched-trace", action="store_true", help="Save an SSH source tracefs snapshot on failure")
    parser.add_argument("--osqp-probes-file", type=Path, help="JSON file with verified library path, hash and ELF offsets")
    parser.add_argument("--osqp-probes", help=argparse.SUPPRESS)
    parser.add_argument("--read-source", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not math.isfinite(args.hours * 3600) or args.hours <= 0 or
            any(not math.isfinite(x) or x < 0 for x in (args.pre, args.post, args.cooldown)) or
            args.cooldown < args.post or args.max_captures <= 0 or args.max_mib <= 0):
        parser.error("use positive hours and limits, and a cooldown at least as long as the post window")
    if args.sched_trace and not (args.ssh_host or args.read_source):
        parser.error("--sched-trace requires --ssh-host")
    args.probe_spec = None
    if args.osqp_probes_file or args.osqp_probes:
        if not args.sched_trace:
            parser.error("OSQP probes require --sched-trace")
        try:
            args.probe_spec = json.loads(args.osqp_probes_file.read_text() if args.osqp_probes_file else args.osqp_probes)
        except (OSError, ValueError) as error:
            parser.error(f"could not read OSQP probes: {error}")
    args.password = None
    if args.password_stdin:
        args.password = sys.stdin.buffer.readline(4096)
        if not args.ssh_host or not args.password.rstrip(b"\r\n") or not args.password.endswith(b"\n"):
            parser.error("--password-stdin requires --ssh-host and a line of input")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.read_source:
        read_source(args)
    else:
        monitor(args)


if __name__ == "__main__":
    main()
