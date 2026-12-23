"""Wait for the current Meshroom graph, finish ASI, then repair both scans in order."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import time

import cv2

from cameras import fingerprint
from meshroom_repair_input import import_project, mesh_sources
from pipeline import ROOT, atomic_json, run_lock


MESHROOM = Path(r"C:\3d\Meshroom-2023.3.0\meshroom_compute.exe")
BLENDER = Path(r"C:\blender-4.5.9-windows-x64\blender-4.5.9-windows-x64\blender.exe")
BLENDER_ALTERNATE = Path(r"C:\3d\blender-4.5.9-windows-x64\blender.exe")
DEFAULT_VISION = Path(r"C:\room3d\.venv\Scripts\python.exe")
ACTIVE = {"RUNNING", "SUBMITTED"}
FAILURES = {"ERROR", "KILLED", "STOPPED"}
STAGES = (
    "CameraInit", "FeatureExtraction", "ImageMatching", "FeatureMatching", "StructureFromMotion",
    "PrepareDenseScene", "DepthMap", "DepthMapFilter", "Meshing", "MeshFiltering", "Texturing", "Publish",
)


class Project:
    def __init__(self, path):
        self.path = path.resolve(strict=True)
        self.graph = json.loads(self.path.read_text(encoding="utf-8"))["graph"]
        self.cache = self.path.parent / "MeshroomCache"
        self.nodes = {value["nodeType"]: (name, value) for name, value in self.graph.items()}
        self.publish, publication = self.nodes["Publish"]
        self.result = Path(publication["inputs"]["output"]).resolve()
        self.obj = self.result / "texturedMesh.obj"
        self.sfm = self.folder("StructureFromMotion") / "cameras.sfm"

    def folder(self, kind):
        _, data = self.nodes[kind]
        uid = data["uids"]["0"]
        if re.fullmatch(r"[0-9a-f]{40}", uid) is None:
            raise ValueError(f"Unexpected cache identifier in {self.path}: {kind}")
        return self.cache / kind / uid

    @staticmethod
    def read_status(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def snapshot(self):
        states, stopped = {}, []
        last_write = self.path.stat().st_mtime_ns
        for kind in STAGES:
            if kind not in self.nodes:
                continue
            folder = self.folder(kind)
            count = Counter()
            _, node = self.nodes[kind]
            block = node.get("parallelization", {})
            split = max(1, block.get("split", 1))
            names = [f"{i}.status" for i in range(split)] if block.get("blockSize", 0) else ["status"]
            for name in names:
                file = folder / name
                entry = self.read_status(file)
                status = entry.get("status", "NONE")
                count[status] += 1
                if status in FAILURES:
                    log = file.with_suffix(".log") if file.suffix else file.with_name("log")
                    stopped.append((kind, status, log, entry.get("returnCode")))
                if entry and file.exists():
                    last_write = max(last_write, file.stat().st_mtime_ns)
                if status == "RUNNING":
                    log = file.with_suffix(".log") if file.suffix else file.with_name("log")
                    if log.exists():
                        last_write = max(last_write, log.stat().st_mtime_ns)
            states[kind] = count
        return states, stopped, last_write

    def complete(self, states):
        if states.get("Publish", {}).get("SUCCESS", 0) != 1:
            return False
        if not self.obj.is_file() or self.obj.stat().st_size == 0 or not self.sfm.is_file():
            raise ValueError(f"Publish reports success but the OBJ or calibrated cameras are missing: {self.path}")
        mesh_sources(self.obj)
        return True

    @staticmethod
    def describe(states):
        for name, counts in states.items():
            total = sum(counts.values())
            done = counts["SUCCESS"]
            if done != total:
                running = ", active" if counts["RUNNING"] else ""
                return f"{name} {done}/{total}{running}"
        return "all stages complete"


def log_line(log, message):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def native_workers():
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-Process | Where-Object { $_.ProcessName -match '^(aliceVision_|meshroom_(compute|batch|submit))' } "
        "| Select-Object -ExpandProperty ProcessName"],
        check=True, capture_output=True)
    return result.stdout.decode("ascii", errors="replace").splitlines()


def raise_job_failure(project, stopped):
    stage, state, logfile, code = stopped[0]
    detail = ""
    if logfile.is_file():
        detail = "\n" + "\n".join(logfile.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
    raise RuntimeError(f"{project.path.name}: {stage} ended as {state} (code {code}); log {logfile}{detail}")


def wait_for(project, log, poll_seconds, idle_minutes):
    previous, seconds = "", 0.
    no_worker_since = None
    while True:
        states, stopped, last_write = project.snapshot()
        if project.complete(states):
            log_line(log, f"{project.path.name}: OBJ and textures published")
            return
        if stopped:
            raise_job_failure(project, stopped)
        label = project.describe(states)
        now = time.monotonic()
        if label != previous or now - seconds >= 300:
            log_line(log, f"Waiting for {project.path.name}: {label}")
            previous, seconds = label, now
        idle = (time.time_ns() - last_write) / 1e9
        if idle >= idle_minutes * 60:
            if native_workers():
                no_worker_since = None
            elif no_worker_since is None:
                no_worker_since = now
            elif now - no_worker_since >= min(60, poll_seconds):
                raise RuntimeError(f"No computation process and no update for {idle_minutes} minutes: {project.path}")
        else:
            no_worker_since = None
        time.sleep(poll_seconds)


def run_to_log(command, stage_log, cwd):
    with stage_log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] " + subprocess.list2cmdline(command) + "\n")
        stream.flush()
        completed = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        tail = "\n".join(stage_log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(f"{Path(command[0]).name} exited with {completed.returncode}. Log: {stage_log}\n{tail}")


def calculate_asi(project, args, log):
    states, stopped, last = project.snapshot()
    if project.complete(states):
        log_line(log, f"{project.path.name} already published")
        return
    active = any(set(counts) & ACTIVE for counts in states.values())
    if active and native_workers():
        wait_for(project, log, args.poll_seconds, args.idle_minutes)
        return
    if stopped:
        raise_job_failure(project, stopped)
    if not active and native_workers():
        log_line(log, "Waiting for the current AliceVision worker to exit before starting ASI")
        while native_workers():
            time.sleep(args.poll_seconds)
            states, stopped, last = project.snapshot()
            if project.complete(states):
                log_line(log, "ASI reconstruction published")
                return
            if stopped:
                raise_job_failure(project, stopped)
        active = any(set(counts) & ACTIVE for counts in states.values())
    command = [str(args.meshroom), str(project.path), "--toNode", project.publish, "--cache", str(project.cache)]
    if active:
        # A crashed prior queue can leave scheduled statuses. Reuse completed nodes.
        if time.time_ns() - last < 60 * 1e9:
            wait_for(project, log, args.poll_seconds, args.idle_minutes)
            return
        if native_workers():
            raise RuntimeError("A Meshroom worker started while checking ASI's cache")
        command.append("--forceStatus")
    log_line(log, f"Starting {project.path.name}; stage output: {args.output / 'asi-meshroom.log'}")
    run_to_log(command, args.output / "asi-meshroom.log", args.meshroom.parent)
    states, stopped, _ = project.snapshot()
    if stopped:
        raise_job_failure(project, stopped)
    if not project.complete(states):
        raise RuntimeError(f"Meshroom ended before exporting {project.obj}")
    log_line(log, "ASI reconstruction published")


def repair(project, label, method, args, log):
    paths = args.output / label
    paths.mkdir(parents=True, exist_ok=True)
    import_log = paths / "import.log"
    result = paths / "result"
    result.mkdir(exist_ok=True)
    log_line(log, f"{label}: building or verifying GLB, cameras and photo ZIP")
    mesh, archive, manifest, audit = import_project(
        project.obj, project.sfm, paths / "input", args.blender, ROOT / "room.glb",
        ROOT / "room_cameras.json", ROOT / "photos.zip", method,
        args.asi_marker_side_m if method == "floor_markers" else None,
        lambda command: run_to_log(command, import_log, ROOT))
    signature = hashlib.sha256(json.dumps(dict(
        import_hash=audit["manifest_sha256"], model=args.ollama_model, focus=args.focus,
        repair_code={name: fingerprint(ROOT / name) for name in (
            "repair_pipeline.py", "repair_vlm.py", "repair_geometry.py", "structure_vision.py",
            "structure_scene.py", "structure_quality.py", "structure_layout.py", "structured_pipeline.py",
            "gpu.py", "pipeline.py", "mesh.py", "cameras.py")}), sort_keys=True).encode()).hexdigest()
    output = result / "room_repaired.glb"
    report = result / "repair_report.json"
    done = paths / "done.json"
    if done.is_file() and report.is_file() and output.is_file():
        saved = json.loads(done.read_bytes())
        if (saved.get("signature") == signature and saved.get("output_sha256") == fingerprint(output)
                and saved.get("report_sha256") == fingerprint(report)):
            log_line(log, f"{label}: existing repair output verified")
            return output
    command = [sys.executable, "-u", str(ROOT / "repair_pipeline.py"),
               "--mesh", str(mesh), "--photos", str(archive), "--cameras", str(manifest),
               "--meshroom-cache", str(project.cache), "--work", str(paths / "work"), "--output", str(result),
               "--vision-python", str(args.vision_python), "--ollama-model", args.ollama_model]
    if args.focus:
        command.extend(("--focus", *args.focus))
    log_line(log, f"{label}: starting VLM repair; stage output: {paths / 'repair.log'}")
    run_to_log(command, paths / "repair.log", ROOT)
    metadata = json.loads(report.read_bytes())
    if metadata.get("status") != "complete" or not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Repair did not produce a complete report and GLB: {label}")
    atomic_json(done, dict(signature=signature, output_sha256=fingerprint(output),
                           report_sha256=fingerprint(report), output=str(output)))
    log_line(log, f"{label}: finished {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=ROOT / "output/meshroom-312/room-312.mg")
    parser.add_argument("--asi", type=Path, default=ROOT / "output/meshroom-asi/asi-room.mg")
    parser.add_argument("--output", type=Path, default=ROOT / "output/repair-queue")
    parser.add_argument("--meshroom", type=Path, default=MESHROOM)
    parser.add_argument("--blender", type=Path, default=BLENDER if BLENDER.is_file() else BLENDER_ALTERNATE)
    parser.add_argument("--vision-python", type=Path, default=DEFAULT_VISION)
    parser.add_argument("--ollama-model", default="auto")
    parser.add_argument("--focus", nargs="+")
    parser.add_argument("--asi-marker-side-m", type=float, default=None)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--idle-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.poll_seconds < 5 or args.idle_minutes < 2 or (
            args.asi_marker_side_m is not None and not .025 <= args.asi_marker_side_m <= 1):
        parser.error("Check polling interval, inactivity timeout and the printed marker side in metres.")
    for key in ("current", "asi", "output", "meshroom", "blender", "vision_python"):
        setattr(args, key, getattr(args, key).resolve())
    for exe in [args.meshroom, args.blender, args.vision_python]:
        if not exe.is_file():
            parser.error(f"Required executable is missing: {exe}")
    cv2.setNumThreads(4)
    try:
        current, asi = Project(args.current), Project(args.asi)
        if current.path == asi.path or current.result == asi.result:
            raise ValueError("Use two independent Meshroom projects and result directories")
        args.output.mkdir(parents=True, exist_ok=True)
        log = args.output / "queue.log"
        with run_lock(args.output):
            wait_for(current, log, args.poll_seconds, args.idle_minutes)
            calculate_asi(asi, args, log)
            first = repair(current, "room-312", "shared_cameras", args, log)
            second = repair(asi, "asi", "floor_markers", args, log)
            atomic_json(args.output / "queue-result.json", dict(room_312=str(first), asi=str(second)))
            log_line(log, "Queue complete")
    except KeyboardInterrupt:
        parser.exit(130, "Queue stopped. Meshroom caches and completed stage outputs are available for resuming.\n")
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Queue stopped: {error}\n")


if __name__ == "__main__":
    main()
