"""Build a textured Meshroom scan, then align its architectural surfaces."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import subprocess
import sys
import zipfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np

from architecture_repair import rebuild
from cameras import Camera, camera_record, fingerprint
from gpu import Renderer
from mesh import Room
from meshroom_repair_input import load_cameras, mesh_sources
from pipeline import ROOT, analyze, atomic_json, run_lock
from structure_layout import fit_layout
from wall_evidence import photometric_rows, prepare_inputs
from wall_measurements import calibrate, constrain_room, read_measurements


MESHROOM = Path(r"C:\3d\Meshroom-2023.3.0")
BLENDER_CANDIDATES = (Path(r"C:\blender-4.5.9-windows-x64\blender-4.5.9-windows-x64\blender.exe"),
                      Path(r"C:\3d\blender-4.5.9-windows-x64\blender.exe"))
VISION = Path(r"C:\room3d\.venv\Scripts\python.exe")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def files_in(path):
    if path.is_dir():
        return [item.relative_to(path).as_posix() for item in sorted(path.rglob("*"))
                if item.is_file() and item.suffix.lower() in PHOTO_SUFFIXES]
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise ValueError(f"Expected a photo folder or ZIP archive: {path}")
    with zipfile.ZipFile(path) as archive:
        return [item.filename for item in sorted(archive.infolist(), key=lambda entry: entry.filename)
                if not item.is_dir() and PurePosixPath(item.filename).suffix.lower() in PHOTO_SUFFIXES]


def stage_photos(source, names, root):
    if source.is_dir():
        identity = [(name, fingerprint(source / name)) for name in names]
    else:
        identity = fingerprint(source)
    key = hashlib.sha256(json.dumps(identity, ensure_ascii=True).encode()).hexdigest()[:16]
    job = root / "work" / f"photos-{key}"
    job.mkdir(parents=True, exist_ok=True)
    folder = job / "images"
    folder.mkdir(exist_ok=True)
    record = job / "photos.json"
    if record.is_file():
        entries = json.loads(record.read_bytes())
        if all((folder / row["staged"]).is_file() and (folder / row["staged"]).stat().st_size == row["bytes"]
               for row in entries):
            return job, folder, entries
    observed = set()
    entries = []
    with ExitStack() as stack:
        if source.is_dir():
            read = lambda name: (source / name).read_bytes()
        else:
            read = stack.enter_context(zipfile.ZipFile(source)).read
        for name in names:
            data = read(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest in observed:
                continue
            observed.add(digest)
            staged = f"image_{len(entries) + 1:05d}{PurePosixPath(name).suffix.lower()}"
            out = folder / staged
            temporary = out.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(out)
            entries.append(dict(original=name, staged=staged, bytes=len(data)))
    if len(entries) < 12:
        raise ValueError(f"Only {len(entries)} unique photographs are available")
    atomic_json(record, entries)
    return job, folder, entries


def log_command(argv, log, cwd=None):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(subprocess.list2cmdline([str(x) for x in argv]) + "\n")
        stream.flush()
        result = subprocess.run([str(x) for x in argv], stdout=stream, stderr=subprocess.STDOUT, cwd=cwd)
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-9:])
        raise RuntimeError(f"{Path(argv[0]).name} exited with {result.returncode}. Log: {log}\n{tail}")


def meshroom_scan(args, root, photos):
    project = root / "room.mg"
    cache = root / "MeshroomCache"
    published = root / "raw"
    log = root / "meshroom.log"
    batch = args.meshroom / "meshroom_batch.exe"
    compute = args.meshroom / "meshroom_compute.exe"
    if not project.is_file():
        print(f"Preparing the Meshroom graph. Log: {log}", flush=True)
        log_command([batch, "--input", photos, "--pipeline", "photogrammetry", "--output", published,
                     "--cache", cache, "--save", project, "--compute", "no"], log, args.meshroom)
    graph = json.loads(project.read_bytes())["graph"]
    sfm_data = next(row for row in graph.values() if row["nodeType"] == "StructureFromMotion")
    uid = sfm_data["uids"]["0"]
    if not re.fullmatch(r"[0-9a-f]{40}", uid):
        raise ValueError("Unexpected Meshroom cache identifier")
    cameras = cache / "StructureFromMotion" / uid / "cameras.sfm"
    node = next(name for name, row in graph.items() if row["nodeType"] == "Publish")
    exported = published / "texturedMesh.obj"
    marker = root / "meshroom-complete.json"
    if not (marker.is_file() and cameras.is_file() and exported.is_file()):
        print(f"Computing the scan in the separate Meshroom cache. Log: {log}", flush=True)
        log_command([compute, project, "--toNode", node, "--cache", cache, "--forceStatus"], log, args.meshroom)
        if not cameras.is_file() or not exported.is_file():
            raise ValueError(f"Meshroom finished without publishing the OBJ and camera calibration: {log}")
        mesh_sources(exported)
        atomic_json(marker, dict(cameras=str(cameras), mesh=str(exported)))
    else:
        mesh_sources(exported)
        print("Reusing the published scan from this pipeline's own cache", flush=True)
    return exported, cameras, cache


def write_metric_glb(room, destination):
    document = json.dumps(room.document, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    document += b" " * (-len(document) % 4)
    binary_size = room.path.stat().st_size - room.offset
    total = 28 + len(document) + binary_size
    if total >= 2**32:
        raise ValueError("This mesh exceeds the glTF binary file size limit")
    partial = destination.with_suffix(".partial")
    with partial.open("wb") as output, room.path.open("rb") as source:
        output.write(struct.pack("<4sIIII", b"glTF", 2, total, len(document), 0x4E4F534A))
        output.write(document)
        output.write(struct.pack("<II", binary_size, 0x004E4942))
        source.seek(room.offset)
        shutil.copyfileobj(source, output, 8 << 20)
    partial.replace(destination)


def metric_inputs(args, base, work, obj, sfm, measurements):
    result = work / "calibration.json"
    mesh = work / "scan-metric.glb"
    archive = base / "registered-photos.zip"
    manifest = work / "cameras.json"
    if all(path.is_file() for path in (result, mesh, manifest, archive)):
        data = json.loads(manifest.read_bytes())
        if fingerprint(mesh) == data["mesh_sha256"] and fingerprint(archive) == data["archive_sha256"]:
            return mesh, archive, manifest, json.loads(result.read_bytes())
    raw_glb = base / "scan-local.glb"
    if not raw_glb.is_file():
        identity = base / "identity.json"
        atomic_json(identity, dict(obj_to_blender_m=np.eye(4).tolist()))
        export = base / "scan-local.partial.glb"
        log_command([args.blender, "--background", "--factory-startup", "--python-exit-code", "11", "--python",
                     ROOT / "blender_meshroom_export.py", "--", obj, identity, export], base / "blender.log")
        export.replace(raw_glb)
    rows = load_cameras(sfm)
    calibration_room = Room(raw_glb)
    report = calibrate(calibration_room, rows, measurements)
    write_metric_glb(calibration_room, mesh)
    del calibration_room
    if not archive.is_file():
        partial = archive.with_suffix(".partial")
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
            for camera, photo in rows:
                bundle.write(photo, camera.member)
        partial.replace(archive)
    atomic_json(manifest, dict(schema=1, mesh_sha256=fingerprint(mesh), archive_sha256=fingerprint(archive),
                              cameras=[camera_record(camera) for camera, _ in rows]))
    report["supplied_measurements"] = measurements
    atomic_json(result, report)
    return mesh, archive, manifest, report


def prepare_evidence(args, room, cameras, holdout, folder):
    baseline = folder / "baseline"
    baseline.mkdir(exist_ok=True)
    cached = baseline / "analysis.json"
    if cached.is_file() and all((baseline / f"reference-{i:03d}.png").is_file() for i in holdout):
        results = json.loads(cached.read_bytes())
    else:
        renderer = Renderer(room)
        try:
            results = analyze(renderer, cameras, args.photos, baseline, set(holdout))
        finally:
            renderer.close()
    good = photometric_rows(results, set(holdout), cameras)
    selected = [row["index"] for row in good]
    frames = baseline / "observations"
    complete = all((frames / f"view-{i:03d}{suffix}").is_file() for i in selected
                   for suffix in (".png", "-depth.npz", "-meshroom.json", "-masks.npz"))
    if not complete:
        evidence, _ = prepare_inputs(args, room, cameras, selected, set(holdout), frames)
        request = baseline / "vision-request.json"
        atomic_json(request, dict(frames=list(evidence.values())))
        environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
        subprocess.run([str(args.vision_python), "-u", str(ROOT / "structure_vision.py"), str(request)],
                       env=environment, check=True)
    return baseline


def run(args, photo_path, names, measurements):
    base, staged, entries = stage_photos(photo_path, names, ROOT)
    obj, sfm, args.meshroom_cache = meshroom_scan(args, base, staged)
    code = [fingerprint(path) for path in sorted(ROOT.glob("*.py"))]
    settings = (base.name, measurements, args.texture_size, args.photo_width, fingerprint(sfm), code)
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    work = ROOT / "work" / f"walls-{key}"
    work.mkdir(exist_ok=True)
    destination = ROOT / "output" / f"room-{key}"
    mesh, args.photos, manifest, calibration = metric_inputs(args, base, work, obj, sfm, measurements)
    cameras = [Camera.from_json(item) for item in json.loads(manifest.read_bytes())["cameras"]]
    calibration.update(staged_photos=len(entries), reconstructed_cameras=len(cameras),
                       input_photos=str(photo_path), meshroom_project=str(base / "room.mg"))
    room = Room(mesh)
    scan_layout = fit_layout(room, cameras)
    layout = constrain_room(scan_layout, cameras, measurements)
    calibration["applied_room_measurements"] = layout.diagnostics["applied_measurements"]
    holdout = np.linspace(2, len(cameras) - 3, min(16, max(3, len(cameras) // 10)), dtype=int).tolist()
    baseline = prepare_evidence(args, room, cameras, holdout, work)
    print(f"Results folder: {destination}", flush=True)
    output = rebuild(room, cameras, layout, scan_layout, calibration, baseline, holdout, work / "atlases",
                     destination, args)
    print(f"Exported: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="photo folder or ZIP archive")
    parser.add_argument("measurements", type=Path, help="JSON with room or ArUco measurements in metres")
    parser.add_argument("--meshroom", type=Path, default=MESHROOM, help="Meshroom installation directory")
    parser.add_argument("--blender", type=Path, default=next((p for p in BLENDER_CANDIDATES if p.is_file()),
                                                           BLENDER_CANDIDATES[0]))
    parser.add_argument("--vision-python", type=Path, default=VISION)
    parser.add_argument("--texture-size", type=int, choices=(1024, 2048, 4096), default=4096)
    parser.add_argument("--photo-width", type=int, choices=(1280, 2048, 3072, 4032), default=4032)
    parser.add_argument("--check", action="store_true", help="validate inputs without starting Meshroom or CUDA work")
    args = parser.parse_args()
    args.no_depth_prior, args.no_vision = True, False
    args.vision_width, args.strength, args.prefetch = 1024, 1., min(6, os.cpu_count() or 1)
    try:
        photo_path = args.photos.resolve(strict=True)
        names = files_in(photo_path)
        if len(names) < 12:
            raise ValueError("Provide at least 12 photographs covering the room from several viewpoints")
        measurements = read_measurements(args.measurements)
        for p in (args.meshroom / "meshroom_batch.exe", args.meshroom / "meshroom_compute.exe", args.blender,
                  args.vision_python):
            if not p.is_file():
                raise ValueError(f"Executable not found: {p}")
        print(f"Ready: {len(names)} photo files, measurements {', '.join(measurements)}", flush=True)
        if args.check:
            return
        with run_lock(ROOT):
            run(args, photo_path, names, measurements)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(f"Wall pipeline: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
